import os

import torch
import torch.nn as nn
import torch.nn.functional as F

def createRouter(dim=512):
    return RoutingLogic(d_model=dim, dim_feedforward=dim * 4, route_dim=dim // 4)

class RoutingLogic(nn.Module):
    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 2,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        route_dim: int = 256,
    ):
        super().__init__()
        self.d_model = d_model
        self.route_dim = route_dim

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.state_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        # ReZero-style residual scale (Bachlechner et al. 2020, init 0) --
        # see EncCombine.py's LinearAttentionBlock/HybridLinearEncoderLayer
        # for the fuller rationale and how this class of fix was diagnosed
        # (diagnose_state_collapse.py). Once HybridLinearEncoder was fully
        # neutralized (confirmed an exact identity function at init across
        # all 10 layers) and AdaptiveAttentionPooling's genuinely-diverse
        # pooled output was traced through THIS module specifically,
        # state_encoder's own output collapsed the within/across-source gap
        # from a still-meaningful 0.0516 down to 0.0003 -- by far the
        # largest single remaining drop anywhere in the pipeline. Not
        # surprising in hindsight: state_encoder is the same kind of
        # standard pre-LN transformer stack (self-attention + FFN, residual
        # connections) that the encoder's own linear- and full-attention
        # layers turned out to collapse under, once isolated, despite
        # looking architecturally unremarkable. nn.TransformerEncoder is a
        # built-in, opaque multi-layer module (no per-sublayer hook to add
        # an internal gate the way LinearAttentionBlock has), so this gates
        # its OUTPUT AS A WHOLE relative to its own input (state stays
        # exactly its input value at init) rather than each of its 2
        # internal layers separately.
        self.state_rezero = nn.Parameter(torch.zeros(1))

        self.route_query = nn.Parameter(
            torch.randn(1, 1, d_model) * 0.02
        )
        self.route_cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.route_norm = nn.LayerNorm(d_model)

        self.route_proj = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, route_dim),
        )

        self.normalize = True

    def refine_state(self, state):
        """The state half of the router: the latents through the 2-layer transformer, gated by the ReZero scalar."""
        return state + self.state_rezero * (self.state_encoder(state) - state)

    def forward(self, state):
        B = state.size(0)

        state = self.refine_state(state)

        query = self.route_query.expand(B, -1, -1)

        attn_out, _ = self.route_cross_attn(
            query=query,
            key=state,
            value=state,
        )
        route_token = self.route_norm(query + attn_out)
        route_token = route_token.squeeze(1)

        route_vec = self.route_proj(route_token)

        if self.normalize:
            route_vec = F.normalize(route_vec, dim=-1)

        return route_vec, state

    def store_weights(self, path, filename="router"):
        from weight_io import atomic_torch_save

        os.makedirs(path, exist_ok=True)
        atomic_torch_save(self.state_dict(), os.path.join(path, filename))

    def load_weights(self, filepath, map_location="cpu", strict=True):
        state_dict = torch.load(filepath, map_location=map_location)
        self.load_state_dict(state_dict, strict=strict)

# --------------------------------------------------------------------------- #
# Fixed-sequence router (the educational agent; CHANGELOG_Logic.md, Round 2)
# --------------------------------------------------------------------------- #
# The research model chooses an expert with a learned routing vector. The educational agent always reasons first and then answers, so
# it uses the same model (OverallModel.MultimodalModel, same registry, experts and loop) with only this router swapped in:
#
#   the expert at position k of the sequence has the constant embedding  k * ones(route_dim)   (reasoning zeros, text_output ones,
#                                                                         eos twos)
#   the router's output vector at step Ctr (0, 1, 2, ... within one response) is  Ctr * ones(route_dim)
#   the registry takes the nearest embedding by Euclidean distance (cosine is undefined for the zeros vector)
#
# so step 0 selects reasoning, step 1 text_output and step 2 eos, which ends the response through the loop that already exists.
DEFAULT_SEQUENCE = ("reasoning", "text_output", "eos")
FAR_EMBEDDING = 1.0e6      # experts outside the sequence (local_mem, ...) sit this far away and are never selected


def euclidean_score(route_vec, expert_embeddings):
    """[B, route_dim] x [N, route_dim] -> [B, N]; higher is nearer (negative Euclidean distance)."""
    return -torch.cdist(route_vec.float(), expert_embeddings.float())


def createFixedSequenceRouter(dim=512, order=DEFAULT_SEQUENCE):
    return FixedSequenceRouter(d_model=dim, dim_feedforward=dim * 4, route_dim=dim // 4, order=order)


class FixedSequenceRouter(RoutingLogic):
    """RoutingLogic with the selection fixed. Same modules and weight names as RoutingLogic (a learned router's checkpoint loads into
    it), the same state computation; only the routing vector differs, and the model passes the step index and the previous expert's
    output state (see OverallModel.MultimodalModel.forward, which reads takes_turn and carries_state).

    forward(x, turn=0): at turn 0, x is the combined latents and the state is computed as RoutingLogic does; at later turns x is the
    state the previous expert returned and is passed through unchanged (so the reasoning expert's work reaches the text expert).
    Called with only x (as the training scripts do) it behaves as turn 0. The routing vector is Ctr * ones; the learned routing head
    (route_query, route_cross_attn, route_norm, route_proj) is not used.
    """
    takes_turn = True
    carries_state = True

    def __init__(self, *args, order=DEFAULT_SEQUENCE, **kwargs):
        super().__init__(*args, **kwargs)
        order = tuple(order)
        if not order or len(set(order)) != len(order):
            raise ValueError(f"order must be a non-empty sequence of distinct expert names, got {order!r}")
        self.order = order

    def forward(self, x, turn=0):
        state = self.refine_state(x) if turn == 0 else x
        return self.turn_vector(turn, state.size(0), state.device), state

    # ---- the constants ------------------------------------------------------------------------------------------------ #
    def turn_vector(self, turn, batch=1, device=None):
        """The routing vector of step `turn`: every element equals the step index, i.e. Ctr * ones(route_dim)."""
        return torch.full((batch, self.route_dim), float(turn), device=device)

    def embedding_for(self, name):
        """The constant embedding of an expert: position * ones, or FAR_EMBEDDING * ones for an expert outside the sequence."""
        k = self.order.index(name) if name in self.order else None
        return torch.full((1, self.route_dim), FAR_EMBEDDING if k is None else float(k))

    def expert_for_turn(self, turn):
        """The expert the rule selects at step `turn` (the last one for any later step)."""
        return self.order[min(int(turn), len(self.order) - 1)]

    # ---- the registry it works with ----------------------------------------------------------------------------------- #
    def configure_registry(self, registry):
        """Make `registry` (an ExpRegistry.ExpertRegistry) follow this router: nearness instead of cosine, constant non-trainable
        embeddings, and the embeddings put back after every load_weights (a learned registry's checkpoint would overwrite them).
        Call again after adding or removing experts (OverallModel does)."""
        registry.compare_fn = euclidean_score
        with torch.no_grad():
            for name, idx in registry._name_to_idx.items():
                emb = registry._embeddings[idx]
                emb.copy_(self.embedding_for(name).to(emb.device))
                emb.requires_grad_(False)
        object.__setattr__(self, "_registry_ref", registry)     # not a submodule: its parameters must not appear twice
        registry.after_load = self.reapply

    def reapply(self):
        registry = getattr(self, "_registry_ref", None)
        if registry is not None:
            self.configure_registry(registry)


# from Encoders.TextEncoder import createTextEnc, createTokenizer
# from Encoders.VisionEncoder import createVisionEncoder
# from Encoders.EncCombine import createEncCombine

# # Initialize encoders
# imgEncoder = createVisionEncoder()
# tokenizer = createTokenizer()
# textEncoder = createTextEnc()
# combine = createEncCombine()

# dummy_image = torch.randn(2, 3, 250, 300) 
# img_embeddings = imgEncoder(dummy_image)
# print(f"Image output shape: {img_embeddings.shape}")

# dummy_video = torch.randn(4, 10, 3, 100, 100) 
# vid_embeddings = imgEncoder(dummy_video)
# print(f"Video output shape: {vid_embeddings.shape}")

# tweet = "Just set up my new multimodal PyTorch model! 🚀"
# tweet_ids, _ = tokenizer.tokenize_single(tweet)
# tweet_embeds = textEncoder(tweet_ids)
# print(f"Tweet output shape: {tweet_embeds.shape}")

# article = "PyTorch is an open source machine learning library... " * 100 
# article_ids, _ = tokenizer.tokenize_single(article)
# article_embeds = textEncoder(article_ids)
# print(f"Article output shape: {article_embeds.shape}")

# inputs = [img_embeddings[0], img_embeddings[1], vid_embeddings[0], vid_embeddings[1], vid_embeddings[2], vid_embeddings[3], tweet_embeds[0], article_embeds[0]]
# modalities = ['vision', 'vision', 'vision', 'vision', 'vision', 'vision','text', 'text']
# combinedEnc, num_active = combine(inputs, modalities)
# print(f"Combined shape: {combinedEnc.size()}")

# router = createRouter()
# routing_vec, state = router(combinedEnc)
# print(f"New state shape: {state.size()}")
# print(f"Routing vector shape: {routing_vec.size()}")