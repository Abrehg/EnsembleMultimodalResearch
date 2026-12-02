import os
import torch
from torch import nn
from Encoders.TextEncoder import createTextEnc
from Encoders.VisionEncoder import createVisionEncoder
from Encoders.LatentState import createLatentStateEncoder
from Encoders.ShortMemory import createShortMemory
from Encoders.EncRegistry import createEncRegistry
from Encoders.EncCombine import createEncCombine
from Logic import createRouter, createFixedSequenceRouter
from Experts.ExpRegistry import create_registry
from Experts.TextOutput import createTextOutputExpert
from Experts.Reasoning import createReasoningExpert
from Experts.LocalMem import createLocalMemExpert
from Experts.InternetSearch import createInternetSearchExpert
from Experts.EOS import createEOSExpert

# T2T_DECODER_TOKEN_MEMORY=1: the state carries the encoder's token-level output as `state.token_memory` for the text decoder's gated
# token-memory attention (TextOutput.GatedTokenMemory). Off by default.
TOKEN_MEMORY = os.environ.get("T2T_DECODER_TOKEN_MEMORY", "0") == "1"

# Potentially build another encoder that uses previous state in order to build next step in the required task (Ex. for continuing a task)
# Also build a memory system that can be pulled from for input and added to for output. Will require an overall memory module, an encoder that takes in memory module on initialization, and an expert that also takes in memory on initialization
"""
Modality keys
    Encoders:
    - Text input: "text"
    - Vision input: "vision"
    - Latent state matrix: "latent_state"
    - Memory block input: "memory"
    
    Experts:
    - End of Sequence: "eos"
    - Plain text output: "text_output"
    - Reasoning module: "reasoning"
"""
class MultimodalModel(nn.Module):
    def __init__(self, dim=1024, max_steps=10, max_memory_entries=16,
                 text_only=False, max_output_len=256, router_type="learned", *args, **kwargs):
        super().__init__(*args, **kwargs)
        # router_type: "learned" (default, the research model) or "fixed_sequence" (the educational agent: Logic.FixedSequenceRouter,
        # reasoning -> text_output -> eos). Nothing else differs between the two.
        if router_type not in ("learned", "fixed_sequence"):
            raise ValueError(f"router_type must be 'learned' or 'fixed_sequence', got {router_type!r}")
        self.router_type = router_type

        self.dim = dim
        self.text_only = text_only
        # Token budget of one text_output call when the caller gives none. It was a hard-coded 20, which cut every answer of the
        # assembled model at 20 tokens; the stage-2 targets run to 256 (asqa). Generation still stops at EOS, and the decoder's KV
        # cache switches on by itself above 48 tokens. Training never uses this: it passes max_length explicitly.
        self.max_output_len = max_output_len

        self.encoder_registry = createEncRegistry(dim=dim)
        self.encoder_registry.add_encoder("text", createTextEnc(dim=dim))
        # In text_only mode (e.g. dimension tuning) only the text encoder and the
        # text-output expert are active; the registries, combination and router
        # stages are kept intact. The non-text encoders/experts below are skipped.
        if not text_only:
            self.encoder_registry.add_encoder("vision", createVisionEncoder(dim=dim))
            self.encoder_registry.add_encoder("latent_state", createLatentStateEncoder(dim=dim))
            self.memory = createShortMemory(dim=dim, max_entries=max_memory_entries)
            self.encoder_registry.add_encoder("memory", self.memory)

        self.combine = createEncCombine(dim=dim)
        self.router = createRouter(dim=dim) if router_type == "learned" else createFixedSequenceRouter(dim=dim)

        self.expert_registry = create_registry(dim=dim)
        self.expert_registry.set_pipeline(
            text_encoder=self.encoder_registry.get_encoder("text"),
            combiner=self.combine,
            router=self.router,
        )
        self.expert_registry.add_expert("eos", createEOSExpert())
        self.expert_registry.add_expert("text_output", createTextOutputExpert(max_seq_len=max_output_len, d_model=dim))

        if not text_only:
            self.expert_registry.add_expert("reasoning", createReasoningExpert(num_steps=4, d_model=dim))

            self.local_mem_expert = createLocalMemExpert(d_model=dim)
            self.expert_registry.add_expert("local_mem", self.local_mem_expert)
            self.local_mem_expert.set_encoders(
                text_encoder=self.encoder_registry.get_encoder("text"),
                vision_encoder=self.encoder_registry.get_encoder("vision"),
            )

            self.internet_search_expert = createInternetSearchExpert(d_model=dim)
            self.expert_registry.add_expert("internet_search", self.internet_search_expert)
            self.internet_search_expert.set_encoders(
                text_encoder=self.encoder_registry.get_encoder("text"),
            )

        self.max_steps = max_steps
        self._configure_router()

    def _configure_router(self):
        """A router that owns the selection rule (Logic.FixedSequenceRouter) sets up the registry: nearness scoring and constant
        embeddings. Called after the experts are registered and again whenever one is added or removed. No-op for the learned router."""
        if hasattr(self.router, "configure_registry"):
            self.router.configure_registry(self.expert_registry)

    def encode(self, input, modality: str, encodings: list = None):
        return self.encoder_registry.encode(input, modality, encodings)
    
    def forward(self, encodings):
        # EncCombine now returns (latents, num_active, active_mask); the mask is
        # available here if the router should later attend over it.
        if TOKEN_MEMORY:
            combinedEnc, _, _, token_memory = self.combine(encodings, return_memory=True)
        else:
            combinedEnc, _, _ = self.combine(encodings)
            token_memory = None
        print(f"Combined shape: {combinedEnc.size()}")

        # A router with takes_turn (Logic.FixedSequenceRouter) is given the step index and, from the second step on, the state the
        # previous expert returned (so reasoning -> text_output works on the refined state). The learned router keeps the original
        # call: it re-reads the unchanged latents at every step, which discards a previous expert's refined state.
        takes_turn = getattr(self.router, "takes_turn", False)
        carries_state = getattr(self.router, "carries_state", False)
        state = None

        artifacts = []
        experts_used = []
        for step in range(self.max_steps):
            if takes_turn:
                routing_vec, state = self.router(state if (carries_state and state is not None) else combinedEnc, turn=step)
            else:
                routing_vec, state = self.router(combinedEnc)
            chosen_expert, _ = self.expert_registry(routing_vec)
            print(f"Expert chosen: {chosen_expert}")

            if chosen_expert == "eos":
                experts_used.append(chosen_expert)
                return artifacts, state, experts_used
            else:
                experts_used.append(chosen_expert)
                expert = self.expert_registry.get_expert(chosen_expert)
                if token_memory is not None:
                    state.token_memory = token_memory
                output, state = expert(state)
                print(f"New state shape: {state.size()}")
                if output is not None:
                    artifacts.append(output)

        return artifacts, state, experts_used

    def respond(self, text, ocr_image=None, vision_image=None):
        """One answer string for a question, optionally about a document page (`ocr_image`, [1, 3, H, W] in [0, 1]) or a picture."""
        encodings = []
        if ocr_image is not None:
            encodings = self.encode(ocr_image, "ocr", encodings)
        if vision_image is not None:
            encodings = self.encode(vision_image, "vision", encodings)
        encodings = self.encode(text, "text", encodings)
        artifacts, _, _ = self(encodings)
        texts = [a for a in artifacts if isinstance(a, list) and a and isinstance(a[0], str)]
        return texts[-1][0] if texts else ""

    def add_encoder(self, name: str, module: nn.Module,
                    modalities: list[str]):
        self.encoder_registry.add_encoder(name, module, modalities)

    def remove_encoder(self, name: str):
        self.encoder_registry.remove_encoder(name)

    def add_expert(self, name, expert):
        self.expert_registry.add_expert(name, expert)
        self._configure_router()

    def remove_expert(self, name):
        self.expert_registry.remove_expert(name)
        self._configure_router()

    # Component name -> filename mapping
    _COMPONENT_FILES = {
        "encoder_registry": "encoder_registry",
        "combine":          "combiner",
        "router":           "router",
        "expert_registry":  "expert_registry",
    }

    def _get_components(self):
        return {
            "encoder_registry": self.encoder_registry,
            "combine":          self.combine,
            "router":           self.router,
            "expert_registry":  self.expert_registry,
        }

    def store_weights(self, directory):
        os.makedirs(directory, exist_ok=True)

        for name, module in self._get_components().items():
            filename = self._COMPONENT_FILES[name]
            module.store_weights(directory, filename)
            print(f"  Saved {name} → {filename}")

        print(f"All components saved to {directory}/")

    def load_weights(self, directory, strict=True):
        if not os.path.isdir(directory):
            print(f"Directory '{directory}' not found. "
                  f"Starting from scratch.")
            return

        for name, module in self._get_components().items():
            filename = self._COMPONENT_FILES[name]
            filepath = os.path.join(directory, filename)

            if not os.path.isfile(filepath):
                print(f"  {name}: {filename} not found, skipping")
                continue

            try:
                module.load_weights(filepath, strict=True)
                print(f"  {name}: loaded from {filename}")
            except Exception as e:
                print(f"  {name}: failed to load — {e}")

        print(f"Weight loading complete from {directory}/")

def createEducationalAgent(dim=1024, with_ocr=True, max_reasoning_steps=4, with_vae=False, **kwargs):
    """The educational agent (Text + OCR in, Text + Reasoning out; CHANGELOG_Logic.md Round 2): this same MultimodalModel with the router
    swapped for Logic.FixedSequenceRouter, built lean (text encoder, eos, text_output, plus the reasoning expert and optionally the OCR
    encoder; no vision, memory, local_mem or internet_search). Its registry is [eos, text_output, reasoning], the same names and order as a
    reasoning_to_text.py run with R2T_SELECTOR=fixed, so those checkpoints load into it. The VAE is attached after training (phases
    vae_text, vae_image and rl of reasoning_to_text.py), so a checkpoint from one of those needs with_vae=True; the earlier phases
    (trm_text, trm_ocr) are loaded with with_vae=False."""
    agent = MultimodalModel(dim=dim, text_only=True, router_type="fixed_sequence", **kwargs)
    reasoning = createReasoningExpert(num_steps=max_reasoning_steps, d_model=dim)
    if with_vae:
        from Experts.Reasoning import ReasoningVAE
        reasoning.set_vae(ReasoningVAE(dim))
    agent.add_expert("reasoning", reasoning)
    if with_ocr:
        from Encoders.OCREncoder import createOCREncoder
        agent.encoder_registry.add_encoder("ocr", createOCREncoder(dim=dim))
    return agent

# model = MultimodalModel()

# dummy_image = torch.randn(2, 3, 250, 300)
# encodings = model.encode(dummy_image, 'vision')

# dummy_video = torch.randn(4, 10, 3, 100, 100) 
# encodings = model.encode(dummy_video, 'vision', encodings)

# tweet = ["Just set up my new multimodal PyTorch model! 🚀"]
# encodings = model.encode(tweet, 'text', encodings)

# article = ["PyTorch is an open source machine learning library... " * 100]
# encodings = model.encode(article, 'text', encodings)

# artifacts, state, experts_used = model.forward(encodings)
# print(f"Number of artifacts created: {len(artifacts)}")
# print(f"All created artifacts: {artifacts}")
# print(f"Sequence of used experts: {experts_used}")