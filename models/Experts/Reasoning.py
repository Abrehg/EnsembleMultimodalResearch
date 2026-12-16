import os
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


def createReasoningExpert(num_steps=8, d_model=1024):
    return ReasoningExpert(
        d_model=d_model,
        dim_feedforward=d_model * 4,
        max_steps=num_steps,
    )


# ── Shared expert primitives (BAR / ACT / MemoryLookback) ────────────────────

class ACTModule(nn.Module):
    """
    Adaptive Computational Time halting (Graves 2016).
    Predicts per-batch halting probability from mean(h). Accumulation is
    handled by the calling loop. Total ponder cost is the RL loss signal.
    """
    def __init__(self, d_model: int, epsilon: float = 0.01):
        super().__init__()
        self.halt_proj = nn.Linear(d_model, 1)
        self.epsilon = epsilon

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """h: [B, S, D] → halt_prob: [B]"""
        return torch.sigmoid(self.halt_proj(h.mean(dim=1))).squeeze(-1)


class BlockAttentionResidual(nn.Module):
    """
    Block Attention Residuals (inspired by Attention Residuals, arXiv:2603.15031).
    Cross-attends current hidden state to the stack of residuals from prior
    recursive steps. Query: q_k = W_q · mean(h_k), giving hidden-state-dependent
    novel signal at each iteration rather than a fixed positional query.
    """
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1):
        super().__init__()
        self.query_proj = nn.Linear(d_model, d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, h: torch.Tensor, residual_stack: list) -> torch.Tensor:
        """
        h             : [B, S, D]
        residual_stack: list of [B, S, D] residuals from steps 0..k-1
        """
        if not residual_stack:
            return h
        kv = torch.cat(residual_stack, dim=1)
        q  = self.query_proj(h.mean(dim=1, keepdim=True))   # [B, 1, D]
        bar_out, _ = self.cross_attn(q, kv, kv)
        return self.norm(h + bar_out)


class MemoryLookback(nn.Module):
    """Cross-attention over 1–3 recent external memory vectors for past-state context."""
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, h: torch.Tensor, memory_vectors: torch.Tensor) -> torch.Tensor:
        """h: [B, S, D],  memory_vectors: [B, M, D]"""
        mem_out, _ = self.cross_attn(h, memory_vectors, memory_vectors)
        return self.norm(h + mem_out)


# ── VAE reasoning block (post-training attachment) ───────────────────────────

class ReasoningVAE(nn.Module):
    """
    Variational reasoning encoder/decoder, inspired by ReGuLaR
    (arXiv:2601.23184, Latent Reasoning Block concept).

    Encodes the mean-pooled latent state into a low-dimensional continuous
    space z, then decodes to a feature vector that serves as a "visual guide"
    in the TRM cross-attention buffer — a continuous analogue of rendered CoT.

    Designed for post-training attachment via ReasoningExpert.set_vae(). During
    initial training the TRMBlock runs without it. Full deployment would replace
    the decoder with an image renderer (→ [B, C, H, W]) and route through the
    shared VisionEncoder for actual rendered chain-of-thought images.
    """
    def __init__(self, d_model: int, vae_dim: int = 256, guided: bool = False):
        super().__init__()
        # guided=True (CHANGELOG_reasoning_to_text.md Round 10, the ReGuLaR-faithful variant): the PRIOR of step k is N(g(f_k), I), where f_k is a frozen text-encoder feature of the
        # k-th segment of the worked solution and g a trainable adapter; the KL pulls the posterior toward it during training. At inference (no solution) the posterior alone is used,
        # as in ReGuLaR (arXiv 2601.23184: the rendered chain guides training only). guided=False is the original N(0, I) VAE, unchanged.
        self.guided = guided
        if guided:
            self.prior_adapter = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, vae_dim))
        self.encoder     = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU())
        self.mu_proj     = nn.Linear(d_model // 2, vae_dim)
        self.logvar_proj = nn.Linear(d_model // 2, vae_dim)
        self.decoder     = nn.Sequential(
            nn.Linear(vae_dim, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
        )

    def forward(self, h: torch.Tensor, prior_feat: Optional[torch.Tensor] = None, kl_mode: str = "std"):
        """
        h          : [B, K, D]
        prior_feat : [B, D] frozen text-encoder feature of this step's solution segment (guided VAE only)
        kl_mode    : "std" the KL to N(0, I) (the original); "guided" the KL to N(g(prior_feat), I); "none" no KL (a step without a segment)
        Returns    : feature [B, 1, D], kl scalar
        """
        h_pool  = h.mean(dim=1)
        enc     = self.encoder(h_pool)
        mu      = self.mu_proj(enc)
        logvar  = self.logvar_proj(enc).clamp(-10, 10)

        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if self.training else mu

        feature = self.decoder(z).unsqueeze(1)                            # [B, 1, D]
        if kl_mode == "guided" and self.guided and prior_feat is not None:
            zhat = self.prior_adapter(prior_feat)
            kl = 0.5 * (logvar.exp() + (mu - zhat).pow(2) - 1 - logvar).sum(dim=-1).mean()          # KL(N(mu, sigma^2) || N(zhat, I))
        elif kl_mode == "none":
            kl = mu.new_zeros(())
        else:
            kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1).mean()
        return feature, kl


# ── TRM core block ────────────────────────────────────────────────────────────

class TRMBlock(nn.Module):
    """
    Two-layer Transformer decoder — the reusable reasoning core (TRM).

    Both layers cross-attend to the same memory tensor at each recursive step.
    Memory grows across steps as the buffer accumulates, mirroring the
    Latent Reasoning Block from ReGuLaR where prior visual guides inform later steps.
    """
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1):
        super().__init__()

        def _layer():
            return nn.TransformerDecoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
            )

        self.layer1 = _layer()
        self.layer2 = _layer()

    def forward(self, h: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        """
        h      : [B, K, D]  hidden state (queries)
        memory : [B, M, D]  cross-attn target (initial state + buffer + visual guide)
        """
        h = self.layer1(tgt=h, memory=memory)
        h = self.layer2(tgt=h, memory=memory)
        return h


# ── Main expert ───────────────────────────────────────────────────────────────

class ReasoningExpert(nn.Module):
    """
    Compact recursive reasoning expert.

    Core architecture: TRMBlock (2-layer decoder) reused for up to max_steps
    recursive passes with per-step ACT halting. Each step:

        memory = [initial_state | accumulated_buffer | VAE_guide (if set)]
        h      = TRM(h, memory)
        h      = MemoryLookback(h, external_memory_vectors)   # past-state context
        h      = BAR(h, residual_stack)                       # inter-iteration context
        buffer.append(VAE_guide or h_summary)
        ACT → halt or continue

    Three context sources per recursive step:
        initial_state + buffer  →  TRM cross-attention  (immediate + accumulated)
        memory_vectors          →  MemoryLookback        (past-state context)
        residual_stack          →  BAR                   (inter-call context)

    Reasoning trace is carried in the updated state (no text artifact).
    Downstream TextOutputExpert decodes the answer from the refined state.

    VAE attachment (post-training):
        expert.set_vae(ReasoningVAE(d_model))
        # VAE renders each step's latent → visual guide; buffer becomes a
        # sequence of compressed reasoning images rather than plain summaries.
        # Full deployment: replace ReasoningVAE.decoder with an image renderer
        # and route through the shared VisionEncoder.

    Confidence signals stored after each call:
        self.last_ponder_cost          [B]  total recursive steps (RL ponder penalty)
        self.last_geometric_confidence [B]  cosine distance of state change
        self.last_kl_loss              scalar  VAE KL divergence (0 if no VAE)
    """

    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        max_steps: int = 8,
    ):
        super().__init__()
        self.d_model   = d_model
        self.max_steps = max_steps

        self.trm             = TRMBlock(d_model, nhead, dim_feedforward, dropout)
        self.act             = ACTModule(d_model)
        self.bar             = BlockAttentionResidual(d_model, nhead, dropout)
        self.memory_lookback = MemoryLookback(d_model, nhead, dropout)

        # None until set_vae() is called; registered as submodule on assignment
        self.vae: Optional[ReasoningVAE] = None
        self._guide: Optional[torch.Tensor] = None      # [B, K_seg, D]: set by set_guide() for one call (training with a guided VAE), cleared after

        self.last_ponder_cost: Optional[torch.Tensor]          = None
        self.last_geometric_confidence: Optional[torch.Tensor] = None
        self.last_kl_loss: Optional[torch.Tensor]              = None
        # Non-detached siblings of the above, for a training script to use
        # directly in a loss (e.g. ponder_cost.mean() + kl -- see
        # reasoning_to_text.py's compute_task_loss). forward()'s return
        # signature is a fixed contract (OverallModel.forward() unpacks
        # `output, state = expert(state)`), so these can't be returned
        # alongside weighted_h without breaking every existing caller --
        # storing an undetached copy here instead mirrors how
        # TextOutput.py's _recursive_decode already returns its raw,
        # graph-carrying ponder_cost directly to the caller.
        self.last_ponder_cost_raw: Optional[torch.Tensor]      = None
        self.last_kl_loss_raw: Optional[torch.Tensor]          = None

        # Fixed-depth recursion ("recursion v2", CHANGELOG_reasoning_to_text.md Round 12). "act" (the default) is the loop above, unchanged. configure_recursion() switches to a
        # fixed number of recursive steps with no halting: sampled per call in training, a set depth in evaluation. The analysis of the first arm (RUNS_CATALOG.md section 48)
        # found that ACT halted after the first step (mean 1.22 of 4 steps, weight 0.996 on step 1): the recursion was never exercised.
        self.depth_mode: str = "act"
        self.train_depth: Optional[tuple] = None
        self.eval_depth: Optional[int] = None
        self.keep_step_states: bool = False                  # a training loop with deep supervision sets this; the states are then kept in last_step_states
        self.last_step_states: Optional[list] = None
        self.last_depth: Optional[int] = None
        self._act_max_steps: Optional[int] = None

        # Context tokens (Round 15 of CHANGELOG_reasoning_to_text.md): extra tokens the block cross-attends to at every step, next to the pooled state: the question's token-level features
        # for the text arms, the tokens of any other input (a page, an image, a problem statement, a plan so far) when the block is used elsewhere. Off by default; configure_context()
        # registers its three small parameters, so a module without it has exactly the state dict it always had. Fixed-depth mode only.
        self.context_enabled: bool = False
        self.require_context: bool = False

        # Guided thoughts and the step hook (Logs/REASONING_COT_DESIGN.md): a text can steer one step through the cross-attention memory (its token features, projected by parameters of
        # their own), and a hook may read or move the state after any step. Off by default; configure_guidance() registers the three parameters, so other arms' state dicts are unchanged.
        self.guidance_enabled: bool = False
        self._step_guides: Optional[list] = None         # for the NEXT forward call only: entry k = tokens [B, M, D] for step k+1, or None
        self._step_hook = None                           # fn(k, h) -> h, k = 1..K; stays until cleared

    def configure_guidance(self):
        """Switch on the guidance input of the fixed-depth loop (created on the block's own device and dtype, as the context path)."""
        d = self.d_model
        if getattr(self, "guide_proj", None) is None:
            ref = next(self.parameters())
            self.guide_norm = nn.LayerNorm(d).to(device=ref.device, dtype=ref.dtype)
            self.guide_proj = nn.Linear(d, d).to(device=ref.device, dtype=ref.dtype)
            self.guide_type = nn.Parameter(torch.randn(1, 1, d, device=ref.device, dtype=ref.dtype) * 0.02)
        self.guidance_enabled = True

    def disable_guidance(self):
        for name in ("guide_norm", "guide_proj", "guide_type"):
            if hasattr(self, name):
                delattr(self, name)
        self.guidance_enabled = False
        self._step_guides = None

    def set_step_guides(self, guides: Optional[list]):
        """Guides for the next forward call only: a list whose entry k (0-based) steers step k+1 with the token features [B, M, D] of a text, or None for no guide at that step."""
        if guides is not None and not self.guidance_enabled:
            raise RuntimeError("step guides need configure_guidance() first")
        self._step_guides = guides

    def set_step_hook(self, hook):
        """hook(k, h) -> h runs after step k = 1..K of the fixed-depth loop, before the state is used by anything later; None removes it."""
        self._step_hook = hook

    def configure_recursion(self, train_depth, eval_depth):
        """Fixed-depth recursion: every call runs `K` steps of the same block (TRM block, then external-memory look-back if any, then BAR), no halting, and returns the state after the
        last step. K is drawn uniformly from the integers lo..hi (`train_depth` = (lo, hi)) on every call while the module is in training mode, and is `eval_depth` otherwise (it may
        exceed hi: that is how a depth sweep goes beyond the trained depths). `max_steps` becomes hi (the normaliser of the ponder term, which has no gradient in this mode either)."""
        lo, hi = int(train_depth[0]), int(train_depth[1])
        if not (1 <= lo <= hi):
            raise ValueError(f"train_depth {train_depth!r}: expected 1 <= lo <= hi")
        if int(eval_depth) < 1:
            raise ValueError(f"eval_depth {eval_depth!r}: expected at least 1")
        if self._act_max_steps is None:
            self._act_max_steps = self.max_steps
        self.depth_mode, self.train_depth, self.eval_depth, self.max_steps = "fixed", (lo, hi), int(eval_depth), hi

    def disable_recursion(self):
        """Back to the original ACT loop (and its step budget)."""
        if self._act_max_steps is not None:
            self.max_steps = self._act_max_steps
        self.depth_mode, self.train_depth, self.eval_depth = "act", None, None
        self.keep_step_states, self.last_step_states, self.last_depth = False, None, None

    def configure_context(self, require=False):
        """Switch on the context input: LayerNorm and a linear map of the context tokens plus a learned type vector (so the block can tell them from the pooled state) are appended to the
        cross-attention memory of every step. `require`: a call without context raises (a training run must never silently run without it); otherwise a call without context runs on the
        state alone."""
        d = self.d_model
        if getattr(self, "ctx_proj", None) is None:
            # created on the device and with the dtype of the block's own parameters: a block that has already been moved to a GPU (the pipeline calls this after `model.to(device)`) must not
            # grow CPU parameters (job 4938228 died in broadcast_parameters with "Tensors must be CUDA and dense" on all six ranks, 2026-11-28; CPU tests cannot see this)
            ref = next(self.parameters())
            self.ctx_norm = nn.LayerNorm(d).to(device=ref.device, dtype=ref.dtype)
            self.ctx_proj = nn.Linear(d, d).to(device=ref.device, dtype=ref.dtype)
            self.ctx_type = nn.Parameter(torch.randn(1, 1, d, device=ref.device, dtype=ref.dtype) * 0.02)
        self.context_enabled, self.require_context = True, bool(require)

    def disable_context(self):
        """Back to the block without a context path; its parameters are removed, so the state dict is the original one again."""
        for name in ("ctx_norm", "ctx_proj", "ctx_type"):
            if hasattr(self, name):
                delattr(self, name)
        self.context_enabled = self.require_context = False

    def context_memory(self, state: torch.Tensor, context: Optional[torch.Tensor] = None):
        """The context as cross-attention memory [B, M, D], or None when there is none. `context` (an argument of forward) wins over `state.context_tokens` (what a pipeline attaches to the
        routed state); the tokens are [B, M, D] in any space (the block normalises and projects them)."""
        if not self.context_enabled:
            return None
        ctx = context if context is not None else getattr(state, "context_tokens", None)
        if ctx is None:
            if self.require_context:
                raise RuntimeError("this reasoning block was configured to require context tokens (configure_context(require=True)) and was called without them")
            return None
        return self.ctx_proj(self.ctx_norm(ctx)) + self.ctx_type

    def _forward_fixed(self, state: torch.Tensor, memory_vectors: Optional[torch.Tensor] = None, context: Optional[torch.Tensor] = None):
        """The fixed-depth loop: the same step as the ACT loop (TRM block over [initial state | buffer], look-back, BAR over the residuals so far, buffer entry = mean of the new
        state), run K times; the output is the last state, there is no weighted average and no halting head in the path."""
        if self.vae is not None:
            raise NotImplementedError("fixed-depth recursion is the plain TRM block; the VAE variants keep the ACT loop")
        guides, self._step_guides = self._step_guides, None          # one call only, also when the call fails
        B = state.size(0)
        K = random.randint(*self.train_depth) if self.training else int(self.eval_depth)
        ctx = self.context_memory(state, context)
        h = state
        buffer: list = []
        residual_stack: list = []
        steps: list = []
        for k in range(K):
            h_prev = h
            guide = guides[k] if guides is not None and k < len(guides) else None
            extra = [self.guide_proj(self.guide_norm(guide)) + self.guide_type] if guide is not None else []
            memory = torch.cat([state] + ([ctx] if ctx is not None else []) + extra + ([torch.cat(buffer, dim=1)] if buffer else []), dim=1)
            h = self.trm(h, memory)
            if memory_vectors is not None:
                h = self.memory_lookback(h, memory_vectors)
            residual = h - h_prev
            h = self.bar(h, residual_stack)
            residual_stack.append(residual)
            if self._step_hook is not None:
                h = self._step_hook(k + 1, h)
            buffer.append(h.mean(dim=1, keepdim=True))
            if self.keep_step_states:
                steps.append(h)
        cost = torch.full((B,), float(K), device=state.device)
        self.last_depth = K
        self.last_step_states = steps if self.keep_step_states else None
        self.last_ponder_cost = cost
        self.last_ponder_cost_raw = cost
        self.last_geometric_confidence = (1.0 - F.cosine_similarity(state.detach().mean(dim=1), h.detach().mean(dim=1), dim=-1))
        self.last_kl_loss = torch.zeros((), device=state.device)
        self.last_kl_loss_raw = self.last_kl_loss
        return None, h

    def set_guide(self, feats: Optional[torch.Tensor]):
        """Frozen text-encoder features of the segments of the worked solution for the NEXT forward call only ([B, K_seg, D]; None = no guide, which is also the inference case)."""
        self._guide = feats

    def set_vae(self, vae: ReasoningVAE):
        """Attach the VAE reasoning block (post-training). Registered as a submodule."""
        self.vae = vae

    def forward(
        self,
        state: torch.Tensor,
        memory_vectors: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            state          : [B, K, D]  latent state matrix from router
            memory_vectors : [B, M, D]  1–3 recent memory entries (optional)

        Returns:
            output : None      — no text artifact; reasoning is encoded in the state
            state  : [B, K, D] — updated latent state carrying the reasoning result
        """
        if self.depth_mode == "fixed":
            return self._forward_fixed(state, memory_vectors, context)
        if self._step_guides is not None or self._step_hook is not None:
            self._step_guides = None
            raise NotImplementedError("step guides and the step hook are part of the fixed-depth recursion; configure_recursion() first")
        if self.context_enabled:
            raise NotImplementedError("the context input is part of the fixed-depth recursion; configure_recursion() first")

        B = state.size(0)
        device = state.device
        state_init = state.detach().clone()

        h = state
        buffer: list         = []
        residual_stack: list = []

        accumulated = torch.zeros(B, device=device)
        remainder   = torch.ones(B, device=device)
        weighted_h  = torch.zeros_like(h)
        halted      = torch.zeros(B, dtype=torch.bool, device=device)
        ponder_cost = torch.zeros(B, device=device)
        total_kl    = torch.tensor(0.0, device=device)

        for step in range(self.max_steps):
            h_prev = h

            # Render current hidden state to a visual guide via VAE (if attached)
            if self.vae is not None:
                if getattr(self.vae, "guided", False) and self._guide is not None:
                    # a step with a segment is pulled toward that segment's prior; a step beyond the last segment has no prior and no KL
                    if step < self._guide.size(1):
                        v_feat, kl = self.vae(h, prior_feat=self._guide[:, step], kl_mode="guided")
                    else:
                        v_feat, kl = self.vae(h, kl_mode="none")
                else:
                    v_feat, kl = self.vae(h)          # [B, 1, D], scalar
                total_kl = total_kl + kl
            else:
                v_feat = None

            # Build TRM cross-attention memory: initial state + buffer + visual guide
            memory_parts = [state]
            if buffer:
                memory_parts.append(torch.cat(buffer, dim=1))
            if v_feat is not None:
                memory_parts.append(v_feat)
            memory = torch.cat(memory_parts, dim=1)   # [B, state_K + buf + vis, D]

            # TRM: 2-layer decoder refines h using growing memory
            h = self.trm(h, memory)

            # Past-state context: cross-attend to external memory module vectors
            if memory_vectors is not None:
                h = self.memory_lookback(h, memory_vectors)

            # Inter-iteration context: BAR over accumulated prior residuals
            residual = h - h_prev
            h = self.bar(h, residual_stack)
            residual_stack.append(residual)

            # Buffer entry: visual guide (VAE) if available, else mean-pooled summary
            buffer_entry = v_feat if v_feat is not None else h.mean(dim=1, keepdim=True)
            buffer.append(buffer_entry)               # [B, 1, D]

            # ACT halting with Graves weighted-average output
            halt_prob = self.act(h)                   # [B]
            active    = (~halted).float()
            new_accum = accumulated + halt_prob * active
            is_last   = (step == self.max_steps - 1)

            halts_here = (new_accum >= 1.0 - self.act.epsilon) & ~halted
            weight = torch.where(
                halts_here | (is_last & ~halted),
                remainder,
                halt_prob * active,
            )

            weighted_h  = weighted_h + weight.view(B, 1, 1) * h
            ponder_cost = ponder_cost + active
            accumulated = torch.where(halts_here, torch.ones_like(accumulated), new_accum)
            remainder   = 1.0 - accumulated
            halted      = halted | halts_here

            if halted.all():
                break

        # Geometric confidence: how much did the state change?
        geometric_conf = 1.0 - F.cosine_similarity(
            state_init.mean(dim=1), weighted_h.mean(dim=1), dim=-1
        )  # [B]

        self.last_ponder_cost          = ponder_cost.detach()
        self.last_geometric_confidence = geometric_conf.detach()
        self.last_kl_loss              = total_kl.detach()
        self.last_ponder_cost_raw      = ponder_cost
        self.last_kl_loss_raw          = total_kl

        return None, weighted_h

    def store_weights(self, path, filename="reasoning_expert"):
        from weight_io import atomic_torch_save

        os.makedirs(path, exist_ok=True)
        atomic_torch_save(self.state_dict(), os.path.join(path, filename))

    def load_weights(self, filepath, map_location="cpu", strict=True):
        state_dict = torch.load(filepath, map_location=map_location)
        self.load_state_dict(state_dict, strict=strict)
