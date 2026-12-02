import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import os
from typing import Optional
from Encoders.TextEncoder import createTokenizer

PAD_ID = 0
BOS_ID = 2
EOS_ID = 3

# T2T_DECODER_KV_CACHE=auto switches the generation cache on above this many requested tokens.
KV_CACHE_AUTO_ABOVE = 48


def createTextOutputExpert(max_seq_len=10000, vocab_size=32000, d_model=1024, max_recursive_steps=6):
    # Decoder variants for the offline collapse tests. Both are OFF unless their
    # environment flag is set, so the default architecture (and every existing
    # checkpoint) is unchanged:
    #   T2T_DECODER_FFN_GATE=1      zero-init ReZero gate on the decoder FFN output
    #   T2T_DECODER_LOGIT_CAP=<c>   soft cap on output logits: c * tanh(logits / c)
    ffn_gate = os.environ.get("T2T_DECODER_FFN_GATE", "0") == "1"
    logit_cap_env = os.environ.get("T2T_DECODER_LOGIT_CAP", "")
    logit_cap = float(logit_cap_env) if logit_cap_env else None
    #   T2T_DECODER_EMB_INIT=scaled  token embedding init N(0, d_model^-0.5) instead of N(0, 1)
    emb_init_scaled = os.environ.get("T2T_DECODER_EMB_INIT", "default") == "scaled"
    #   T2T_DECODER_XATTN_SCALE=<x>  multiply the cross-attention output by x (tests whether the state is
    #                                drowned in the post-norm residual sum)
    xs_env = os.environ.get("T2T_DECODER_XATTN_SCALE", "")
    xattn_scale = float(xs_env) if xs_env else None
    #   T2T_DECODER_CAUSAL=0         restore the old non-causal ACT/BAR (a target leak; comparison only). Default 1.
    #   T2T_DECODER_DROPOUT=<p>      decoder dropout (default 0.1)
    #   T2T_DECODER_ACT_EPS=<e>      ACT halting epsilon (default 0.01)
    #   T2T_DECODER_RECURSIVE_STEPS=<n>  recursion depth per token (default: the max_recursive_steps argument)
    causal = os.environ.get("T2T_DECODER_CAUSAL", "1") != "0"
    dropout = float(os.environ.get("T2T_DECODER_DROPOUT", "0.1"))
    act_epsilon = float(os.environ.get("T2T_DECODER_ACT_EPS", "0.01"))
    max_recursive_steps = int(os.environ.get("T2T_DECODER_RECURSIVE_STEPS", max_recursive_steps))
    #   T2T_DECODER_LAYERS=<n>       decoder layers per recursion step (default 1 = the current decoder). Layers 2..n are bolted on:
    #                                each is a standard decoder layer behind a ReZero scale that starts at 0, so the stack is exactly
    #                                the 1-layer decoder at initialization and an existing checkpoint loads into it unchanged.
    #   T2T_DECODER_TOKEN_MEMORY=1   gated cross-attention to the encoder's token-level output (default 0). The state is read from
    #                                `state.token_memory`, which text_to_text.encode_to_state sets when the same flag is on.
    #   T2T_TOKEN_MEMORY_GATE_INIT=<g>  starting value of the token-memory gate (default 0 = the block is the identity at initialization, as
    #                                before). With a gate of exactly 0 the block's attention weights receive no gradient until the gate has
    #                                moved, and a gate fed only noise did not move (-0.0005 after 4 epochs, CHANGELOG_text_to_text.md Round 33);
    #                                a small positive start (0.1) lets the attention learn from the first step. A checkpoint that already has
    #                                the block keeps its own gate; the value only matters for a block created fresh.
    #   T2T_DECODER_KV_CACHE=auto|1|0  cache keys/values during generation. auto (default): on when more than KV_CACHE_AUTO_ABOVE (48)
    #                                tokens are requested, so the 32-token stage-1 evals keep the full recomputation they always had
    #                                and the long stage-2 outputs get the cache. Same outputs either way; the cache needs far less
    #                                compute and (for the REINFORCE term) saves tensors for backward in O(T) instead of O(T^2).
    num_layers = int(os.environ.get("T2T_DECODER_LAYERS", "1"))
    token_memory = os.environ.get("T2T_DECODER_TOKEN_MEMORY", "0") == "1"
    gate_raw = os.environ.get("T2T_TOKEN_MEMORY_GATE_INIT", "").strip()
    try:
        token_memory_gate_init = float(gate_raw) if gate_raw else 0.0
    except ValueError:
        raise ValueError(f"T2T_TOKEN_MEMORY_GATE_INIT must be a number, got {gate_raw!r}")
    kv_env = os.environ.get("T2T_DECODER_KV_CACHE", "auto").strip().lower()
    kv_cache = None if kv_env == "auto" else kv_env in ("1", "true", "yes", "on")
    return TextOutputExpert(
        vocab_size=vocab_size,
        d_model=d_model,
        dim_feedforward=d_model * 4,
        dropout=dropout,
        causal=causal,
        act_epsilon=act_epsilon,
        max_seq_len=max_seq_len,
        max_recursive_steps=max_recursive_steps,
        ffn_gate=ffn_gate,
        logit_cap=logit_cap,
        emb_init_scaled=emb_init_scaled,
        xattn_scale=xattn_scale,
        num_layers=num_layers,
        token_memory=token_memory,
        token_memory_gate_init=token_memory_gate_init,
        kv_cache=kv_cache,
    )


class ACTModule(nn.Module):
    """
    Adaptive Computational Time halting module (Graves 2016).

    Predicts per-batch halting probability from the mean of the current hidden
    state. Accumulation logic is handled by the calling loop. The accumulated
    ponder cost (total steps taken across all token positions) is the loss-based
    confidence signal used by RL methods to incentivize concise computation.
    """
    def __init__(self, d_model: int, epsilon: float = 0.01):
        super().__init__()
        self.halt_proj = nn.Linear(d_model, 1)
        self.epsilon = epsilon  # halt when accumulated >= 1 - epsilon

    def forward(self, h: torch.Tensor, per_position: bool = False) -> torch.Tensor:
        """h: [B, S, D] → halt_prob: [B] (mean over positions), or [B, S] with per_position=True.

        The pooled [B] form mixes every position into one number, so a position's output depends on
        LATER positions. Under teacher forcing that includes the gold target tokens (a target leak,
        see CHANGELOG_TextOutput.md Round 4). per_position=True is the causal form."""
        if per_position:
            return torch.sigmoid(self.halt_proj(h)).squeeze(-1)
        return torch.sigmoid(self.halt_proj(h.mean(dim=1))).squeeze(-1)


class BlockAttentionResidual(nn.Module):
    """
    Block Attention Residuals (inspired by Attention Residuals, arXiv:2603.15031).

    Transfers information across recursive iterations by cross-attending the
    current hidden state to the stack of residuals from prior steps. Departure
    from the paper: uses input-dependent query vectors

        q_k = W_q · mean(h_k)

    so each iteration's query reflects the current hidden state rather than a
    fixed positional query, giving novel signal at every step.
    """
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1):
        super().__init__()
        self.query_proj = nn.Linear(d_model, d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, h: torch.Tensor, residual_stack: list, causal: bool = False) -> torch.Tensor:
        """
        h             : [B, S, D]
        residual_stack: list of [B, S, D] residuals from steps 0..k-1

        causal=True: each position attends only to ITS OWN residuals from earlier steps (query from
        that position's h, keys/values stacked over steps), so no information crosses positions.
        The default (mean-pooled query over keys/values from every position) lets earlier positions
        see later ones, which under teacher forcing includes the gold answer.
        """
        if not residual_stack:
            return h
        if causal:
            B, S, D = h.shape
            q = self.query_proj(h).reshape(B * S, 1, D)
            kv = torch.stack(residual_stack, dim=2).reshape(B * S, len(residual_stack), D)
            bar_out, _ = self.cross_attn(q, kv, kv)
            return self.norm(h + bar_out.reshape(B, S, D))
        kv = torch.cat(residual_stack, dim=1)               # [B, K·S, D]
        q = self.query_proj(h.mean(dim=1, keepdim=True))     # [B, 1, D]
        bar_out, _ = self.cross_attn(q, kv, kv)             # [B, 1, D]
        return self.norm(h + bar_out)                        # [B, S, D]


class MemoryLookback(nn.Module):
    """
    Cross-attention over 1-3 recent memory vectors for past-state context.

    Allows the expert to retrieve state context from earlier processing steps
    without re-encoding, complementing the current latent state (immediate
    context) and the BAR residuals (inter-iteration context).
    """
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, h: torch.Tensor, memory_vectors: torch.Tensor) -> torch.Tensor:
        """
        h              : [B, S, D]
        memory_vectors : [B, M, D]  M ≤ 3
        """
        mem_out, _ = self.cross_attn(h, memory_vectors, memory_vectors)
        return self.norm(h + mem_out)


class GatedTokenMemory(nn.Module):
    """
    Cross-attention from the decoder to the encoder's token-level output (the pre-pooling memory of
    EncodingCombination), behind a ReZero gate that starts at 0.

    The decoder normally sees only the pooled latent state (at most 128 cells). This gives it a second
    route to the exact input tokens (numbers, names, long passages). The gate makes the module the identity
    at initialization, so enabling it on a trained checkpoint changes nothing until the gate is learned
    (CHANGELOG_TextOutput.md, Round 5).
    """
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1, gate_init: float = 0.0):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        self.gate = nn.Parameter(torch.full((1,), float(gate_init)))

    def forward(self, h: torch.Tensor, token_memory: torch.Tensor) -> torch.Tensor:
        """h: [B, S, D]; token_memory: [B, T, D]. Each position attends the whole memory (no cross-position leak: the
        memory is the input text, never the target)."""
        mem_out, _ = self.cross_attn(h, token_memory, token_memory, need_weights=False)
        return h + self.gate * (self.norm(h + mem_out) - h)


def cached_decoder_layer_step(layer: nn.TransformerDecoderLayer, x: torch.Tensor, memory: torch.Tensor, kv: Optional[dict]):
    """One NEW position through a post-norm nn.TransformerDecoderLayer, reusing the keys/values of the earlier positions.

    x: [B, 1, D] this position's layer input; memory: [B, K, D] latent state; kv: {"k", "v"} of shape [B, H, t, dh] for the
    positions before this one (None for the first). Returns (y [B, 1, D], new kv). Mathematically the last row of
    layer(tgt=all positions, memory, causal mask), but the earlier positions are not recomputed. The cross-attention, the
    feed-forward and the norms are called as modules, so the forward hooks that implement the FFN gate and the cross-attention
    gain apply exactly as in the full pass."""
    sa = layer.self_attn
    B, _, D = x.shape
    H = sa.num_heads
    dh = D // H
    q, k, v = F.linear(x, sa.in_proj_weight, sa.in_proj_bias).chunk(3, dim=-1)
    q, k, v = (t.reshape(B, 1, H, dh).transpose(1, 2) for t in (q, k, v))
    if kv is not None:
        k = torch.cat([kv["k"], k], dim=2)
        v = torch.cat([kv["v"], v], dim=2)
    att = F.scaled_dot_product_attention(q, k, v, dropout_p=sa.dropout if layer.training else 0.0)
    att = sa.out_proj(att.transpose(1, 2).reshape(B, 1, D))
    x = layer.norm1(x + layer.dropout1(att))
    x = layer.norm2(x + layer.dropout2(layer.multihead_attn(x, memory, memory, need_weights=False)[0]))
    x = layer.norm3(x + layer.dropout3(layer.linear2(layer.dropout(layer.activation(layer.linear1(x))))))
    return x, {"k": k, "v": v}


class ExtraDecoderLayer(nn.Module):
    """
    Layers 2..N of the decoder stack (T2T_DECODER_LAYERS): a standard post-norm decoder layer behind a ReZero scale.

        y = x + scale * (layer(x) - x),   scale = 0 at initialization

    so at initialization the layer is exactly the identity: stacking it on a trained 1-layer decoder leaves the
    function unchanged, the existing weights keep working, and the new layer is learned from there (at scale=1 it is an
    ordinary decoder layer). The same collapse-fix switches as layer 0 are attached to its inner layer: the FFN gate
    (own zero-initialised parameter, when T2T_DECODER_FFN_GATE=1) and the cross-attention gain (T2T_DECODER_XATTN_SCALE).
    Hooks are bound methods, not lambdas, so a deep copy of the model rebinds them to the copy.
    """
    def __init__(self, d_model, nhead, dim_feedforward, dropout, ffn_gate=False, xattn_scale=None):
        super().__init__()
        self.layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout,
            activation="gelu", batch_first=True,
        )
        self.scale = nn.Parameter(torch.zeros(1))
        self.xattn_gain = None if xattn_scale is None else float(xattn_scale)
        if ffn_gate:
            self.ffn_gate = nn.Parameter(torch.zeros(1))
            self.layer.linear2.register_forward_hook(self._ffn_hook)
        if self.xattn_gain is not None:
            self.layer.multihead_attn.register_forward_hook(self._xattn_hook)

    def _ffn_hook(self, module, inputs, output):
        return output * self.ffn_gate

    def _xattn_hook(self, module, inputs, output):
        return (output[0] * self.xattn_gain,) + tuple(output[1:])

    def forward(self, x, memory, tgt_mask):
        out = self.layer(tgt=x, memory=memory, tgt_mask=tgt_mask)
        return x + self.scale * (out - x)

    def forward_cached(self, x, memory, kv):
        out, kv = cached_decoder_layer_step(self.layer, x, memory, kv)
        return x + self.scale * (out - x), kv


class TextOutputExpert(nn.Module):
    """
    Autoregressive text generation expert.

    Architecture: Universal Transformer-style recursive decoder — a single
    TransformerDecoderLayer is reused across up to max_recursive_steps steps per
    token position. Each recursive step is enhanced with:
        - Block Attention Residuals (BAR): inter-iteration information flow
        - Memory lookback: cross-attention over 1-3 recent memory vectors
        - ACT halting: per-token adaptive step count

    Three context sources per recursive step:
        latent state matrix  →  decoder cross-attention (immediate state context)
        memory_vectors       →  MemoryLookback          (past state context)
        residual_stack       →  BAR                     (inter-call context)

    Confidence signals are stored as attributes after each forward() call so
    training code can apply RL ponder penalties without changing the return type:
        self.last_ponder_cost          [B]  total recursive steps (RL signal)
        self.last_geometric_confidence [B]  cosine distance of state change
    """

    def __init__(
        self,
        vocab_size: int = 32000,
        d_model: int = 512,
        nhead: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        max_seq_len: int = 2048,
        max_recursive_steps: int = 6,
        ffn_gate: bool = False,
        logit_cap: Optional[float] = None,
        emb_init_scaled: bool = False,
        xattn_scale: Optional[float] = None,
        causal: bool = True,
        act_epsilon: float = 0.01,
        num_layers: int = 1,
        token_memory: bool = False,
        kv_cache: Optional[bool] = False,
        token_memory_gate_init: float = 0.0,
    ):
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be at least 1, got {num_layers}")
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.max_recursive_steps = max_recursive_steps
        self.ffn_gate_enabled = ffn_gate
        self.logit_cap = logit_cap

        self.token_embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
            padding_idx=PAD_ID,
        )

        # Single decoder layer — reused at every recursive step (Universal Transformer)
        self.decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )

        self.causal          = causal
        self.act             = ACTModule(d_model, epsilon=act_epsilon)
        self.bar             = BlockAttentionResidual(d_model, nhead, dropout)
        self.memory_lookback = MemoryLookback(d_model, nhead, dropout)

        # Layers 2..N, bolted on behind ReZero scales (identity at init). Empty for num_layers=1, which adds no state_dict keys,
        # so every existing checkpoint loads exactly as before. decoder_layer stays layer 0 (diagnostics and hooks name it).
        self.num_layers = num_layers
        self.extra_decoder_layers = nn.ModuleList([
            ExtraDecoderLayer(d_model, nhead, dim_feedforward, dropout, ffn_gate=ffn_gate, xattn_scale=xattn_scale)
            for _ in range(num_layers - 1)
        ])
        self.token_memory_attn = GatedTokenMemory(d_model, nhead, dropout, gate_init=token_memory_gate_init) if token_memory else None
        self.use_kv_cache = kv_cache

        self.output_proj = nn.Linear(d_model, vocab_size, bias=False)
        self.output_proj.weight = self.token_embedding.weight  # weight tying
        if emb_init_scaled:
            # nn.Embedding starts at N(0, 1). Tied to the output layer and fed LayerNorm-ed states
            # of norm ~sqrt(d), that gives initial logits with std ~24 and a CE near 465 at d=1024
            # (uniform: 10.4). N(0, d^-0.5) gives logit std ~1. Applied before the tying hooks.
            with torch.no_grad():
                self.token_embedding.weight.normal_(0.0, d_model ** -0.5)
                self.token_embedding.weight[PAD_ID].zero_()

        # Both variants attach as forward hooks, not as wrapper modules, so the
        # state_dict keys of every existing checkpoint still match.
        if self.ffn_gate_enabled:
            # ReZero gate on the decoder FFN: the FFN branch contributes nothing at
            # init and the network learns how much to let through. Zero-init means
            # gradients still reach it (they flow through the FFN output, which is
            # nonzero). Attached to decoder_layer.linear2, the FFN's output projection.
            self.ffn_gate = nn.Parameter(torch.zeros(1))
            self.decoder_layer.linear2.register_forward_hook(
                lambda module, inputs, output: output * self.ffn_gate)
        if xattn_scale is not None:
            xs = float(xattn_scale)
            # Constant gain on the decoder's cross-attention output (hook, so no new parameters).
            self.decoder_layer.multihead_attn.register_forward_hook(
                lambda module, inputs, output: (output[0] * xs,) + tuple(output[1:]))
        if self.logit_cap is not None:
            cap = float(self.logit_cap)
            # Soft cap c*tanh(z/c): bounded in (-c, c), linear near 0, so ordinary
            # logits are unchanged and only the runaway tail is compressed.
            self.output_proj.register_forward_hook(
                lambda module, inputs, output: cap * torch.tanh(output / cap))

        self.state_update_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead,
            dropout=dropout, batch_first=True,
        )
        self.state_update_norm = nn.LayerNorm(d_model)

        self.tokenizer = createTokenizer()

        self.last_ponder_cost: Optional[torch.Tensor] = None
        self.last_geometric_confidence: Optional[torch.Tensor] = None

    def _sincos_pos_embed(self, seq_len: int, device) -> torch.Tensor:
        pos   = torch.arange(seq_len, dtype=torch.float32, device=device)
        omega = torch.exp(
            -torch.arange(0, self.d_model, 2, dtype=torch.float32, device=device)
            * (math.log(10000.0) / self.d_model)
        )
        out = pos[:, None] * omega[None, :]
        emb = torch.stack([torch.sin(out), torch.cos(out)], dim=2).flatten(1)
        return emb.unsqueeze(0)

    @staticmethod
    def _causal_mask(seq_len: int, device) -> torch.Tensor:
        return nn.Transformer.generate_square_subsequent_mask(seq_len, device=device)

    def _layer_stack(self, h, state, tgt_mask):
        """Layer 0, then any bolted-on layers. One recursion step's worth of decoder layers."""
        h = self.decoder_layer(tgt=h, memory=state, tgt_mask=tgt_mask)
        for layer in self.extra_decoder_layers:
            h = layer(h, state, tgt_mask)
        return h

    def _context_blocks(self, h, memory_vectors, token_memory):
        """The optional context readers that follow the layers in a recursion step: encoder token memory, then the
        recent-memory lookback. Neither is applied when its input is absent."""
        if token_memory is not None and self.token_memory_attn is not None:
            h = self.token_memory_attn(h, token_memory)
        if memory_vectors is not None:
            h = self.memory_lookback(h, memory_vectors)
        return h

    def _recursive_decode(
        self,
        tgt: torch.Tensor,
        state: torch.Tensor,
        memory_vectors: Optional[torch.Tensor],
        tgt_mask: torch.Tensor,
    ):
        """
        ACT-controlled recursive decoder iterations for one token step.

        Returns:
            weighted_h  : [B, T, D]  ACT-weighted sum of hidden states
            ponder_cost : [B]        number of recursive steps taken per item
        """
        if self.causal:
            return self._recursive_decode_causal(tgt, state, memory_vectors, tgt_mask)

        B = tgt.size(0)
        device = tgt.device

        h = tgt
        residual_stack = []

        accumulated  = torch.zeros(B, device=device)
        remainder    = torch.ones(B, device=device)
        weighted_h   = torch.zeros_like(h)
        halted       = torch.zeros(B, dtype=torch.bool, device=device)
        ponder_cost  = torch.zeros(B, device=device)

        for step in range(self.max_recursive_steps):
            h_prev = h

            # Immediate state context: causal self-attn + cross-attn over latent state
            h = self._layer_stack(h, state, tgt_mask)

            # Past state context: cross-attend to recent memory vectors (and the encoder token memory, when enabled)
            h = self._context_blocks(h, memory_vectors, getattr(state, "token_memory", None))

            # Inter-iteration context: BAR cross-attention over prior residuals
            residual = h - h_prev
            h = self.bar(h, residual_stack)
            residual_stack.append(residual)

            # ACT halting probability for non-halted batch items
            halt_prob = self.act(h)                           # [B]
            active    = (~halted).float()
            new_accum = accumulated + halt_prob * active
            is_last   = (step == self.max_recursive_steps - 1)

            halts_here = (new_accum >= 1.0 - self.act.epsilon) & ~halted

            # Halting or forced-last items get the remaining probability mass;
            # still-running items accumulate their halt_prob weight
            weight = torch.where(
                halts_here | (is_last & ~halted),
                remainder,
                halt_prob * active,
            )

            weighted_h   = weighted_h + weight.view(B, 1, 1) * h
            ponder_cost  = ponder_cost + active
            accumulated  = torch.where(halts_here, torch.ones_like(accumulated), new_accum)
            remainder    = 1.0 - accumulated
            halted       = halted | halts_here

            if halted.all():
                break

        return weighted_h, ponder_cost

    def _recursive_decode_causal(self, tgt, state, memory_vectors, tgt_mask):
        """Causal version of _recursive_decode: nothing computed at position t depends on a token after t.

        The original pools over positions in two places (BAR's query/keys and ACT's halting probability), so
        under teacher forcing the first-token logits depended on the gold answer. Here halting state is
        per position ([B, S]) and BAR attends only to the same position's earlier residuals. Output
        at position t equals what generation computes when only tokens 0..t exist (prefix consistency).

        Returns weighted_h [B, S, D] and ponder_cost [B] (mean over positions of steps taken)."""
        B, S = tgt.size(0), tgt.size(1)
        device = tgt.device
        token_memory = getattr(state, "token_memory", None)

        h = tgt
        residual_stack = []

        accumulated = torch.zeros(B, S, device=device)
        remainder   = torch.ones(B, S, device=device)
        weighted_h  = torch.zeros_like(h)
        halted      = torch.zeros(B, S, dtype=torch.bool, device=device)
        ponder_cost = torch.zeros(B, S, device=device)

        for step in range(self.max_recursive_steps):
            h_prev = h
            h = self._layer_stack(h, state, tgt_mask)
            h = self._context_blocks(h, memory_vectors, token_memory)

            residual = h - h_prev
            h = self.bar(h, residual_stack, causal=True)
            residual_stack.append(residual)

            halt_prob = self.act(h, per_position=True)         # [B, S]
            active    = (~halted).float()
            new_accum = accumulated + halt_prob * active
            is_last   = (step == self.max_recursive_steps - 1)

            halts_here = (new_accum >= 1.0 - self.act.epsilon) & ~halted
            weight = torch.where(
                halts_here | (is_last & ~halted),
                remainder,
                halt_prob * active,
            )

            weighted_h  = weighted_h + weight.unsqueeze(-1) * h
            ponder_cost = ponder_cost + active
            accumulated = torch.where(halts_here, torch.ones_like(accumulated), new_accum)
            remainder   = 1.0 - accumulated
            halted      = halted | halts_here

            if halted.all():
                break

        return weighted_h, ponder_cost.mean(dim=1)

    def _layer_stack_cached(self, h, state, kvs):
        """_layer_stack for one new position; kvs is this recursion step's list of per-layer K/V caches, updated in place."""
        h, kvs[0] = cached_decoder_layer_step(self.decoder_layer, h, state, kvs[0])
        for i, layer in enumerate(self.extra_decoder_layers, start=1):
            h, kvs[i] = layer.forward_cached(h, state, kvs[i])
        return h

    def _decode_position_cached(self, x, state, memory_vectors, caches):
        """_recursive_decode_causal for ONE new position, extending the K/V caches (one per recursion step and layer).

        x: [B, 1, D] embedded token plus position. Returns weighted_h [B, 1, D] and ponder_cost [B]. Equal to the last row of
        the full pass over the prefix. Every one of the max_recursive_steps steps is run for every position (no early exit):
        a later position attends this position's hidden state at EVERY step, so those states must exist even when this
        position's own ACT has already halted. The halting weights are applied exactly as in the full pass, so outputs match;
        only the compute saved by an early exit is given up (none, for max_recursive_steps=1)."""
        B = x.size(0)
        device = x.device
        token_memory = getattr(state, "token_memory", None)

        h = x
        residual_stack = []
        accumulated = torch.zeros(B, 1, device=device)
        remainder   = torch.ones(B, 1, device=device)
        weighted_h  = torch.zeros_like(h)
        halted      = torch.zeros(B, 1, dtype=torch.bool, device=device)
        ponder_cost = torch.zeros(B, 1, device=device)

        for step in range(self.max_recursive_steps):
            h_prev = h
            h = self._layer_stack_cached(h, state, caches[step])
            h = self._context_blocks(h, memory_vectors, token_memory)

            residual = h - h_prev
            h = self.bar(h, residual_stack, causal=True)
            residual_stack.append(residual)

            halt_prob = self.act(h, per_position=True)         # [B, 1]
            active    = (~halted).float()
            new_accum = accumulated + halt_prob * active
            is_last   = (step == self.max_recursive_steps - 1)

            halts_here = (new_accum >= 1.0 - self.act.epsilon) & ~halted
            weight = torch.where(
                halts_here | (is_last & ~halted),
                remainder,
                halt_prob * active,
            )

            weighted_h  = weighted_h + weight.unsqueeze(-1) * h
            ponder_cost = ponder_cost + active
            accumulated = torch.where(halts_here, torch.ones_like(accumulated), new_accum)
            remainder   = 1.0 - accumulated
            halted      = halted | halts_here

        return weighted_h, ponder_cost.squeeze(1)

    def forward(
        self,
        state: torch.Tensor,
        memory_vectors: Optional[torch.Tensor] = None,
        max_length: Optional[int] = None,
        temperature: float = 1.0,
        top_k: int = 50,
        return_logprob: bool = False,
        return_entropy: bool = False,
    ):
        """
        Args:
            state          : [B, K, D]  latent state matrix from router
            memory_vectors : [B, M, D]  1–3 recent memory entries (optional)
            max_length     : token generation budget (defaults to max_seq_len)
            temperature    : sampling temperature
            top_k          : top-k filtering; 0 disables
            return_logprob : if True, also return each sequence's summed
                             log-prob (graph-carrying, for a REINFORCE-style
                             policy-gradient loss -- see reasoning_to_text.py's
                             RL stage). False by default so every existing
                             caller (evaluate_rewards, self_correct_step,
                             OverallModel.forward()) keeps getting the same
                             2-tuple it always has.
            return_entropy : if True (requires return_logprob=True), also
                             return each sequence's summed per-step sampling
                             entropy (graph-carrying) -- see text_to_text.py's
                             t2t_rl_term, which uses this as an anti-collapse
                             bonus. False by default so every existing
                             return_logprob=True caller (reasoning_to_text.py's
                             reasoning_rl_term and its reasoning_rl stage)
                             keeps getting the same 3-tuple it always has.

        Returns:
            text  : list[str]  decoded output sequences
            state : [B, K, D]  updated latent state
            logprob : [B]  (only when return_logprob=True) summed log-prob of
                      the sampled tokens, masked past each sequence's EOS
            entropy : [B]  (only when return_logprob=True and
                      return_entropy=True) summed per-step sampling entropy,
                      masked past each sequence's EOS
        """
        if return_entropy and not return_logprob:
            raise ValueError("return_entropy requires return_logprob=True "
                             "(entropy is only meaningful alongside a logprob-based RL loss)")
        if max_length is None:
            max_length = self.max_seq_len

        B = state.size(0)
        device = state.device
        state_init = state.detach().clone()

        generated         = torch.full((B, 1), BOS_ID, dtype=torch.long, device=device)
        finished          = torch.zeros(B, dtype=torch.bool, device=device)
        total_ponder_cost = torch.zeros(B, device=device)
        total_logprob     = torch.zeros(B, device=device)
        total_entropy     = torch.zeros(B, device=device)
        last_decoded      = state  # fallback for zero-length generation

        # T2T_DECODER_KV_CACHE: feed only the newest token and reuse the earlier positions' keys/values (causal decoder only;
        # the old non-causal ACT/BAR pools over positions, so it cannot be cached and keeps the full recomputation).
        want_cache = self.use_kv_cache if self.use_kv_cache is not None else max_length > KV_CACHE_AUTO_ABOVE
        use_cache = want_cache and self.causal
        if use_cache:
            caches = [[None] * self.num_layers for _ in range(self.max_recursive_steps)]
            pos_table = self._sincos_pos_embed(max_length + 1, device)
            weighted_list, ponder_list = [], []

        for _ in range(max_length):
            T = generated.size(1)
            if use_cache:
                x = self.token_embedding(generated[:, -1:]) * math.sqrt(self.d_model) + pos_table[:, T - 1:T, :]
                w_t, p_t = self._decode_position_cached(x, state, memory_vectors, caches)
                weighted_list.append(w_t)
                ponder_list.append(p_t)
                ponder_cost = torch.stack(ponder_list, dim=1).mean(dim=1)      # mean over the positions so far, as the full pass
                last_h = w_t[:, -1, :]
            else:
                tgt      = self.token_embedding(generated) * math.sqrt(self.d_model)
                tgt      = tgt + self._sincos_pos_embed(T, device)
                tgt_mask = self._causal_mask(T, device)

                weighted_h, ponder_cost = self._recursive_decode(
                    tgt, state, memory_vectors, tgt_mask
                )
                last_decoded = weighted_h
                last_h = weighted_h[:, -1, :]

            # Don't accumulate ponder cost for sequences that have already finished
            total_ponder_cost = total_ponder_cost + ponder_cost * (~finished).float()

            logits = self.output_proj(last_h)
            logits = logits / max(temperature, 1e-8)

            if top_k > 0:
                topk_vals, _ = logits.topk(top_k, dim=-1)
                logits = logits.masked_fill(logits < topk_vals[:, -1:], float("-inf"))

            probs      = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            if return_logprob:
                token_logprob = torch.log(probs.gather(1, next_token).squeeze(-1) + 1e-8)
                total_logprob = total_logprob + token_logprob * (~finished).float()
            if return_entropy:
                token_entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=-1)
                total_entropy = total_entropy + token_entropy * (~finished).float()
            next_token = next_token.masked_fill(finished.unsqueeze(-1), PAD_ID)
            generated  = torch.cat([generated, next_token], dim=1)

            finished = finished | (next_token.squeeze(-1) == EOS_ID)
            if finished.all():
                break

        if use_cache and weighted_list:
            last_decoded = torch.cat(weighted_list, dim=1)

        # Update latent state via cross-attention with the final decoder output
        update_out, _ = self.state_update_attn(
            query=state, key=last_decoded, value=last_decoded
        )
        state = self.state_update_norm(state + update_out)

        # Geometric confidence: cosine distance measures how much the state changed.
        # Larger distance → the expert did more meaningful work on the state.
        geometric_conf = 1.0 - F.cosine_similarity(
            state_init.mean(dim=1), state.mean(dim=1), dim=-1
        )  # [B]

        self.last_ponder_cost          = total_ponder_cost.detach()
        self.last_geometric_confidence = geometric_conf.detach()

        text = self.tokenizer.detokenize(generated, strip_special=False)
        if return_logprob and return_entropy:
            return text, state, total_logprob, total_entropy
        if return_logprob:
            return text, state, total_logprob
        return text, state

    def store_weights(self, path, filename="text_output_expert"):
        from weight_io import atomic_torch_save

        os.makedirs(path, exist_ok=True)
        atomic_torch_save(self.state_dict(), os.path.join(path, filename))

    def load_weights(self, filepath, map_location="cpu", strict=True):
        state_dict = torch.load(filepath, map_location=map_location)
        self.load_state_dict(state_dict, strict=strict)
