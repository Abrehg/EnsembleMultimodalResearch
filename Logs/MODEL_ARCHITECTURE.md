# Model architecture and construction (context file)

Written 2026-10-17 from the code in `models/` (all 16 source files read), measured parameter counts (built locally on CPU), the training scripts' module docstrings, and the design document "Architecture Credits" (Google Doc `11-H1IxZ9Z4NDbFuhk6G4fdaZQM1UD0RuW11cIhVdqvw`).
Purpose: a stable description of how the model is put together, so work on it can resume without re-reading the code. Where a statement comes only from the design document or a docstring and was not re-checked in code, it is marked **(design)** or **(docstring)**.
Companion files (all in `Logs/`, moved there by the user on 2026-10-17; code refers to them by bare name): `AUDIT_text_to_text_architecture.md` (hyperparameter inventory of the text path), `RUNS_CATALOG.md` (what every run showed), `CHANGELOG_*.md` (per-module history), `CLEANUP_LOG.md`.

## 1. The model in one page

```
 raw input                                     per-modality encoders                       registry
 ---------                                     --------------------                        --------
 text  (str) ------> SentencePiece (32k BPE) -> TextEncoder  [1, T, 1024]  --+
 image/video [B,3,H,W] or [B,T,3,H,W] ------> VisionEncoder [B, N, 1024]    --+--> EncoderRegistry.encode():
 document page image (separate, frozen) ----> OCREncoder    [B, 256, 1024]  --+     each item is encoded alone and
 previous latent state [1, K, 1024] ---------> LatentStateEncoder           --+     gets + modality_embedding [1,1,1024]
 recent turns -------------------------------> ShortMemory (read) [1,N,1024] -+     -> a list of [1, T_i, 1024] tensors

 list of encodings --> EncodingCombination ("combine"):
        concat along tokens -> HybridLinearEncoder (10 layers: 2 x [4 linear-attention + 1 full-attention], ReZero-gated)
                            -> AdaptiveAttentionPooling (<=128 learned queries cross-attend; salience gate; keeps 4..128 cells)
        -> latents [B, K, 1024]  (K between 4 and 128), num_active, active_mask
 latents --> RoutingLogic ("router"):  2-layer transformer (ReZero-gated residual) -> state [B, K, 1024]
                                       + one learned query cross-attends the state -> route vector [B, 256] (L2-normalized)
 route vector --> ExpertRegistry: cosine similarity to one learned [1,256] embedding per expert, hard argmax -> chosen expert
 chosen expert(state) --> (output or None, updated state [B, K, 1024])
        experts: eos | text_output | reasoning | local_mem | internet_search
 loop up to max_steps (10) until the "eos" expert is chosen; artifacts (text etc.) are collected
```

- **Hidden size D = 1024** everywhere on the latent path (chosen by the dimension-tuning stage over {768, 1024}: validation loss 3.91 and 8.5 GFLOPs per example at 768, 2.98 and 15.1 GFLOPs at 1024; 1536 and 2048 were never run; that run used the pre-fix decoder and the unfiltered split, so treat it as weak evidence).
- **Width rules** (design and code agree): every module touching the latent state uses D; feed-forward width is 4 x D; token pre-stages of the text and vision encoders use D/2 = 512 and are projected back to D; the routing vector and expert embeddings use D/4 = 256.
- **Tokenizer**: SentencePiece BPE, 32,000 tokens, `models/Encoders/multimodal_bpe.model`; ids PAD 0, UNK 1, BOS 2, EOS 3; a text is encoded as `[BOS] + ids + [EOS]`.
- **Two build modes** (`models/OverallModel.py`, `MultimodalModel(dim=1024, text_only=...)`): `text_only=True` builds the text encoder, `combine`, `router`, and the `eos` and `text_output` experts (267.2 M parameters); `text_only=False` adds vision, latent-state and short-memory encoders and the `reasoning`, `local_mem`, `internet_search` experts (489.4 M). The OCR encoder is not part of `MultimodalModel`; `ocr_to_text.py` pairs it separately.

## 2. Parameter budget (measured, D = 1024)

| component | class | parameters | trained in text_to_text? |
|---|---|---|---|
| text encoder | `TextEncoder` | 26.4 M | no (frozen, loaded from `weights/text_encoder_best_*`) |
| combine | `EncodingCombination` | 147.6 M (hybrid encoder 134.3 M, pooling 13.3 M) | yes |
| router | `RoutingLogic` | 30.1 M | yes |
| `text_output` | `TextOutputExpert` | 63.2 M (tied vocabulary embedding 32.8 M, the one decoder layer 16.8 M, BAR 5.3 M, memory lookback 4.2 M, state-update attention 4.2 M) | yes |
| `eos` | `EOSExpert` | 0 | n/a |
| vision encoder | `VisionEncoder` | 22.5 M | no (own pretraining, `enc_pre.py`) |
| latent-state encoder | `LatentStateEncoder` | 25.2 M | not used so far |
| short memory | `ShortMemory` | 29.4 M | not used so far |
| `reasoning` | `ReasoningExpert` | 43.0 M (two decoder layers 33.6 M, BAR 5.3 M, lookback 4.2 M; optional VAE on top) | `reasoning_to_text.py` |
| `local_mem` | `LocalMemExpert` | 13.7 M | no (data stores hold no parameters) |
| `internet_search` | `InternetSearchExpert` | 88.4 M (query decoder about 70 M) | no |
| OCR encoder (separate) | `OCREncoder` | 145.1 M (local 76.4, global 37.8, bridge 5.5, refiner 25.2, handwriting head 0.3) | no (own pretraining) |

Optional parts of the text decoder (all off by default, `CHANGELOG_TextOutput.md` Round 5): each bolted-on decoder layer adds 16.8 M (plus one scale scalar, and one more gate scalar with the FFN gate), token-memory attention adds 4.2 M. Measured through `build_model`: 3 layers + token memory = 101.0 M for the decoder (63.2 + 2 x 16.8 + 4.2); 4 layers + token memory would be about 117.8 M.

In the text-only pipeline the trainable part is about 241 M parameters, of which the decoder's transformer layer is only 16.8 M: the decoder is the smallest of the three trained blocks (combine 147.6 M, router 30.1 M, decoder 63.2 M).

## 3. Encoders (`models/Encoders/`)

**TextEncoder** (`TextEncoder.py`, `createTextEnc(dim)`): token embedding (32,000 x 512, `padding_idx` 0, scaled by sqrt(512)) + fixed sine/cosine positions, 3 x `nn.TransformerEncoderLayer` (d 512, 8 heads, FFN 2048, GELU, post-norm), `Linear(512 -> 1024)`. Input one string, output `[1, T, 1024]` (token level). `forward_tokens(ids, mask)` takes a pre-tokenized batch. Pretrained in `enc_pre.py` on token, span and sentence tasks (design: NER, POS, dependency, coreference, SQuAD, NLI, SWAG, MLM); in the text-to-text stages it is wrapped by `FrozenTextEncoderWrapper` (fp16 autocast on CUDA, always `eval()`).

**VisionEncoder** (`VisionEncoder.py`, DINOv3-style): deep CNN stem (four stride-2 3x3 convs with BatchNorm, ResBlocks; 16x downsample, so patch 16) to 512 channels, then tokens `[CLS, 4 registers, patches]`; 3 pre-norm transformer layers with **axial RoPE** attention (d 512, 16 heads, FFN 2048; coordinates in [-1, 1], CLS and registers at (0, 0); random box jitter in [0.5, 2] while training); separate final LayerNorms for local and global crops; `Linear(512 -> 1024)`. Returns the patch tokens `[B, N, 1024]` by default (`return_all_tokens=True` also returns CLS and registers); a 5-D input is treated as video: the same per-frame pass plus a fixed time sinusoid, flattened over frames. `mask_patches` implements the iBOT-style student masking. `ENC_PRE_CONTEXT_RESID_SCALE` (default 1.0) scales the block residuals (an unneeded experiment).

**OCREncoder** (`OCREncoder.py`, not in `MultimodalModel`): four stages: (1) patch 16 conv + 2-D sine/cosine positions + 6 window-attention layers (7x7 windows, gradient checkpointing in training), (2) 3 global transformer layers, (3) `CompressionBridge`: 256 learned queries cross-attend to any number of tokens, so output is always `[B, 256, 1024]`, (4) 2 refiner layers; plus a small typed-versus-handwritten classifier head.

**LatentStateEncoder** (`LatentState.py`): 2-layer transformer over the previous latent state `[1, K, 1024]`, so a later step can condition on the earlier one. **ShortMemory** (`ShortMemory.py`): up to 16 stored latent states; cell 0 (the first prompt state) is never compressed; when full, consecutive pairs of the remaining cells are merged by cross-attention + LayerNorm (the "Out of sight but not out of mind" scheme); `forward(state=None)` optionally writes, then returns a 2-layer read transformer over all cells; `get_last_3()` gives experts their bounded memory vectors; runtime cells are not saved. Both are built only when `text_only=False` and have not been used in any training run so far.

**EncoderRegistry** (`EncRegistry.py`): a `ModuleDict` of encoders plus one learned `[1,1,1024]` modality embedding per modality (init N(0, 0.02)), added to every output of that encoder. `encode(raw_input, modality, encodings)` encodes each item separately and appends to the list. Saved with its modality list; a strict load refuses a modality mismatch.

**EncodingCombination** (`EncCombine.py`, `createEncCombine`): `HybridLinearEncoder` = 2 groups x (4 `LinearAttentionBlock` layers + 1 full `nn.MultiheadAttention` layer) = 10 pre-norm layers, d 1024, 8 heads, FFN 4096. The linear attention uses an ELU+1 feature map, a per-head learned decay and a sigmoid output gate, closed-form `O = Q(K^T V) / (Q sum K)`. **Every sublayer output is multiplied by a ReZero scalar initialised to 0** (`residual_scale`, `attn_residual_scale`, `ffn_residual_scale`), so the whole stack starts as the identity; this was added to stop the encoder from collapsing all inputs to one vector (see section 8).
`AdaptiveAttentionPooling`: 128 learned query tokens cross-attend to the concatenated encodings, FFN with a ReZero gate, a salience head (`sigmoid` floored at 0.1, bias initialised to open) scales each query, and the number of kept cells is the count above a 0.5 threshold, clamped to [4, 128] (and to the input length). Returns `(latents [B, K, 1024], num_active, active_mask)` and optionally the gate statistics or the pre-pooling memory.

## 4. Router and expert registry

**RoutingLogic** (`Logic.py`, `createRouter`): `state = state + state_rezero * (TransformerEncoder(state) - state)` with a ReZero scalar (init 0) around a 2-layer, 8-head, FFN 4096, GELU encoder; then one learned query cross-attends the state, LayerNorm, `Linear(1024->512) -> GELU -> Linear(512->256)`, L2-normalized. Returns `(route_vec [B, 256], state [B, K, 1024])`.
**ExpertRegistry** (`ExpRegistry.py`): one learned `[1, 256]` embedding per expert (random-normalised, or warm-started from an `experts.md` description pushed through text encoder, combine and router); score = `route_vec @ normalize(embeddings).T`; selection is a hard argmax (not differentiable; training uses the score vector with a cross-entropy loss against the correct expert). `store_weights(..., extra=...)` can carry a training-state payload (optimizer, counters): the stage checkpoints use this for resume.

## 5. Experts (`models/Experts/`)

All experts share the interface `expert(state, memory_vectors=None) -> (output, state)` with `state [B, K, 1024]`, and store `last_ponder_cost` and `last_geometric_confidence` after a call. All use ACT halting, Block Attention Residuals (BAR) and an optional `MemoryLookback`.

**TextOutputExpert** (`TextOutput.py`, `createTextOutputExpert`): a Universal-Transformer-style decoder: **one `nn.TransformerDecoderLayer`** (d 1024, 8 heads, FFN 4096, GELU, post-norm; causal self-attention over the generated tokens, cross-attention over the latent state) is reused up to `max_recursive_steps` times per sequence. Tied token embedding / output projection (32,000 x 1024); sine/cosine positions; token embeddings scaled by sqrt(1024).
Per recursive step: decoder layer -> optional `MemoryLookback` -> BAR (cross-attention to this position's earlier-step residuals; query `W_q h`) -> ACT halting probability; the output is the ACT-weighted sum over steps. After generation, `state_update_attn` + LayerNorm refresh the latent state from the decoder output.
- **Causal by construction since Round 4** (`T2T_DECODER_CAUSAL`, default 1): ACT and BAR are per position. The older pooled version let position t see later (gold) tokens under teacher forcing; it is kept only for comparison (`=0`). Reasoning, LocalMem and InternetSearch still contain the pooled versions; they never consume target tokens.
- Generation (`forward`) samples with `top_k=50` and a temperature and stops at EOS. Up to 48 requested tokens it re-runs the whole decoder on the growing prefix at each step (the original path); above that it uses a key/value cache (`T2T_DECODER_KV_CACHE=auto`, see below). `OverallModel` now takes `max_output_len` (default 256; it was a hard-coded 20) as the default budget; the training scripts pass `max_length` themselves and teacher-force up to `global.max_target_len` (32; asqa 256).
- Environment switches read at construction: `T2T_DECODER_RECURSIVE_STEPS` (default 6), `_FFN_GATE` (ReZero gate on the FFN output; adds the `ffn_gate` parameter, the only flag that changes the saved tensors), `_LOGIT_CAP`, `_EMB_INIT=scaled` (N(0, d^-0.5) instead of N(0,1); initial cross-entropy 23 instead of 465), `_XATTN_SCALE`, `_DROPOUT`, `_ACT_EPS`, `_CAUSAL`.
- **Optional growth (Round 5 of `CHANGELOG_TextOutput.md`, all default off, all identity or output-preserving at initialization):**
  - `T2T_DECODER_LAYERS=n`: layers 2..n are `ExtraDecoderLayer`s in `extra_decoder_layers`, each a standard post-norm decoder layer behind a ReZero scale that starts at 0 (`y = x + scale * (layer(x) - x)`). They are applied after layer 0 inside every recursion step, so ACT, BAR and the lookback act on the whole stack. A trained checkpoint of the 1-layer decoder loads into an n-layer one (missing keys only) and gives the same outputs; the new layers are learned on top. The collapse fixes carry over: the causal masks and per-position ACT/BAR by construction, the FFN gate and the cross-attention gain by hooks on each added layer (each with its own parameter), the learning-rate scale and clip through the parameter group; embedding init and logit cap act on embedding and output only.
  - `T2T_DECODER_TOKEN_MEMORY=1`: `GatedTokenMemory` after the layers in every recursion step, cross-attending the encoder's token-level output (read from `state.token_memory`, attached by `text_to_text.encode_to_state`), behind a gate that starts at 0. A second route to exact tokens besides the pooled state.
  - `T2T_DECODER_KV_CACHE=auto|1|0`: the generation cache; same outputs as the full recomputation, activations saved for backward grow linearly instead of quadratically (one 256-token REINFORCE rollout: about 0.5 GB instead of about 4.8 GB for one layer, about 1.8 instead of about 18 GB for four). Not available for the old non-causal ACT/BAR.
- **Current configuration** (stage-0 winner, `stage0_winner.json`): recursion 1 (so one pass through one layer), FFN gate on, logit cap 30, scaled init, dropout 0.1, decoder learning rate x0.3, no gradient clipping, batch 32 rows per step.

**ReasoningExpert** (`Reasoning.py`): `TRMBlock` = 2 `TransformerDecoderLayer`s (d 1024, FFN 4096) reused up to `max_steps` (4 in `OverallModel`) with ACT; each step cross-attends `[initial state | accumulated buffer | VAE guide]`, then lookback, then BAR; returns `(None, refined state)` (the answer is decoded by `text_output` afterwards). `set_vae(ReasoningVAE)` attaches a post-training VAE (mean-pooled state to a 256-d latent to a guide vector, with a KL term). Trained only by `reasoning_to_text.py`.
- **Training curriculum (`reasoning_to_text.py`, `CHANGELOG_reasoning_to_text.md` Round 1)**, chosen per run with `R2T_PHASE`: `trm_text` (TRM only, text rows) -> `trm_ocr` (TRM only, OCR page + text rows, frozen OCR encoder) -> `vae_text` (the VAE bolted on, base TRM near-frozen at `vae_lr_scale` 0.01, text rows) -> `vae_image` (VAE, image + text rows, frozen vision encoder) -> `rl` (small REINFORCE stage). Each phase has its own data, progress file (`reasoning_to_text_progress_<phase>.json`) and weights (`reasoning_<phase>_*`) and continues from the previous phase's finished checkpoint; the first starts from a text_to_text run (`R2T_INIT_PREFIX`). Targets are final answers (NuminaMath's `\boxed{}`), the dataset's own solution is the trajectory, Qwen trajectories only where there is none. Dataset options: `Logs/REASONING_DATASET_CANDIDATES.md`.
- **Educational agent** (`OverallModel.createEducationalAgent`, `Logic.FixedSequenceRouter`; `CHANGELOG_Logic.md` Round 2, `CHANGELOG_OverallModel.md`): not a separate model but the research `MultimodalModel` (same encoders, combine, registry, experts and loop) with only the router swapped: `MultimodalModel(router_type="fixed_sequence")`. The fixed router keeps the learned router's modules and weight names (a learned router's checkpoint loads into it) and replaces its output: the vector at step Ctr is `Ctr * ones(route_dim)`, the expert at position k of `("reasoning", "text_output", "eos")` has the constant embedding `k * ones` (zeros, ones, twos), the registry picks the nearest by Euclidean distance (cosine is undefined for zeros), so step 0 selects reasoning, step 1 text_output, step 2 eos, which ends the response through the existing loop. A router that sets `takes_turn` is given the step index and, with `carries_state`, the previous expert's output state, so the reasoning expert's refined state reaches the text expert. (The learned router's loop re-reads the unchanged latents every step, which discards a previous expert's refined state; unchanged.) `reasoning_to_text.py` with `R2T_SELECTOR=fixed` trains with this router and registry `[eos, text_output, reasoning]`, whose checkpoints load into the agent.
**LocalMemExpert** (`LocalMem.py`): offline retrieval over three stores that hold no parameters (world-knowledge `.md` files, MemCells / MemScenes, indexed local files), top-k active cells by L2 norm as the query, graph search then ColBERT max-sim rerank, state injection by cross-attention + norm, ACT / BAR / lookback; stages enabled with `set_training_stage(1|2|3)`; all off by default. **InternetSearchExpert** (`InternetSearch.py`): state -> `QueryDecoder` (2-layer decoder, at most 30 tokens) -> a swappable `SearchConnector` (Wikipedia by default) -> ColBERT rerank -> `AdaptiveContextCompressor` (16 slots) -> state injection. Neither retrieval expert has been trained or run in this repository's experiments so far **(design / docstring)**.
**EOSExpert**: no parameters; choosing it ends the action loop.

## 6. Data path of the text-to-text pipeline (what the decoder really sees)

`train_stage` in `text_to_text.py` processes one row at a time and accumulates `batch_size` rows per optimizer step (each rank takes a shard; `sync_gradients` averages, so the learning rate is not scaled with the number of ranks):
1. `model.encode(text, "text")` -> frozen text encoder, `[1, T, 1024]` plus the text modality embedding.
2. `model.combine(encodings)` -> latents `[1, K, 1024]` (K between 4 and 128).
3. `model.router(latents)` -> `(route_vec, state)`; only `state` is used here (the expert is called directly; routing is not exercised in this stage).
4. The decoder is teacher-forced on `[BOS] + target`, cross-attending **only the state**: by default it never sees the encoder's token-level memory (`memory_vectors` is not passed in training); with `T2T_DECODER_TOKEN_MEMORY=1` the state carries that memory and the gated token-memory attention reads it.
Rows come from `train.csv` / `val.csv` (compiled from the six sources, stratified per-source split, 5% validation). Stage 1 trains on logi_glue, trivia_qa, nq_open; stage 2 on asqa, deepmind_math, minerva_math. Limits: `max_input_len` 96 **words** (applied when the CSV is written; this cuts the statement, question and options off most logi_glue prompts, whose lengths run to 375 words, so `T2T_INPUT_LEN_OVERRIDES='{"logi_glue": 384}'` exists, default off), `max_target_len` 32 (asqa 256 since Round 23; 128 cut 20.1% of asqa targets), seed 42. Rows of deepmind_math that hold the text of a bytes literal (all of them, before Round 23) are decoded when the CSV is loaded. `T2T_STAGE2_TAG=<name>` branches stage 2 only (own weights and progress, shared stage 1), for decoder variants (`submit_stage2_variants.sh`, `compare_stage2_variants.py`). `T2T_STAGE1_TAG` / `T2T_STAGE1_INIT_PREFIX` branch stage 1 from finished weights, and `T2T_VAL_MODE=clean` / `T2T_EARLY_STOP_PATIENCE` choose checkpoints on validation questions that never occur in training and stop early (`CHANGELOG_text_to_text.md` Round 24). `mock_runs.py` runs the real stages on a handful of rows in a temporary folder to find bugs before a submission. `T2T_RUN_TAG=<name>` gives a run its own CSVs, progress file and `t2t_stage1_<name>` / `t2t_stage2_<name>` weights (`CHANGELOG_text_to_text.md` Round 22). The text encoder itself has no length cap.

## 7. Weights, files and the scripts that make them

- **Checkpoint files** are named `<prefix>_<component>_<tag>_epoch_<NNNN>[_complete]_batch_<NNNNNNN>[_valLoss<x.xxxx>].pt` with tag `best` or `latest`; only one file per (component, tag) is kept (`_prune_other_tagged_files`); writes go through `weight_io.atomic_torch_save` (temp file, then rename, three retries). `latest` of `expert_registry` also carries the optimizer state and counters for resume (about 2 GB).
- **Components saved by `text_to_text.py`**: `<prefix>_combine`, `_router`, `_expert_registry` (this file contains the experts, including `text_output`), and a standalone `_text_output`. `build_model(checkpoint_prefix, fallback_prefix)` loads `combine`, `router`, `expert_registry` (best first, then latest, corrupt files are deleted) and tolerates schema mismatches (`strict=False`).
- **Prefixes**: `text_encoder_*`, `ocr_encoder_*` and `vision_ssl_pretrain_*` / `vision_gram_anchor_*` / `vision_hires_adapt_*` (from `enc_pre.py`); `t2t_stage0_*` (screening winner, the stage-1 warm start), `t2t_s0init_*` (round-1 winner kept as a backup), `t2t_stage1_*`, `t2t_stage2_*`. `weights/` is `WEIGHTS_DIR` of the project folder; the encoder arms use `runs/<arm>/weights` (`ENC_PRE_RUN_DIR`). Datasets and caches live on scratch (`.../scratch/text_to_text_data`, `enc_pre_data`).
- **Scripts**: `enc_pre.py` (encoder pretraining, stages `text_tune/text_train/ocr_tune/ocr_train/vision_ssl_pretrain/vision_gram_anchor/vision_hires_adapt/image_tune/image_train`, one stage per submission where marked), `training_scripts/text_to_text.py` (in `training_scripts/` with its launcher since 2026-11-03; `tune`, `screen`, `train_stage1`, `train_stage2`; progress in `text_to_text_progress.json`), `image_to_text.py`, `ocr_to_text.py` (DocVQA, text + OCR encoders), `reasoning_to_text.py` (traj_gen, tune, TRM, VAE, RL phases) **(docstrings; the last three were not re-read or run this session)**, `training_scripts/dim_tune.py` (dimension tuning), `screen_stage0.py` + `collapse_fix_harness.py` (parallel screening of decoder configurations on a small logi_glue pool), `eval_clean_val.py`, probes (`probe_linear.py`, `probe_cls_retrieval.py`, `probe_state_signal.py`), launchers `*.sh`.
- Loss terms of the text-to-text stage (design and `HYPERPARAMS["reward"]`): cross-entropy (dominant), length, ponder-cost, Brier calibration, blank-answer and repetition penalties, KoLeo, length- and content-closeness bonuses, a scheduled REINFORCE blend capped at 35%, and a self-correction (verify a corrupted answer) task.

## 8. Lessons that shaped the structure (details in the changelogs)

1. **Target leak in the decoder** (found 2026-10-13): pooled ACT and BAR let early positions see the gold answer under teacher forcing with 2 or more recursive steps; every earlier decoder result is void. Fixed by per-position ACT / BAR.
2. **Vision teacher BatchNorm**: the EMA teacher never copied BatchNorm buffers, so teacher and student computed different functions; every earlier encoder arm is void. Fixed in `EMATeacher` (`ENC_PRE_TEACHER_BN_SYNC`).
3. **Representation collapse in `combine` / router**: a stack of freshly initialised sublayers homogenised all inputs, so every residual branch in the encoder and router is gated by a zero-initialised ReZero scalar.
4. **Initial logits**: the tied N(0,1) embedding gave an initial cross-entropy near 465; `T2T_DECODER_EMB_INIT=scaled` fixes it.
5. **Disk quota** broke checkpoint saves in October; stage-0 candidates now save only the best set to scratch.
6. **Data issues found 2026-10-17** (`RUNS_CATALOG.md` section 7, `CHANGELOG_text_to_text.md` Round 21 and 22): the 96-word input cap cuts the claim off about two thirds of the logi_glue prompts (the answer cannot be derived from what the model sees); TriviaQA validation questions repeat in training (84.5%); a partial logi_glue download silently shrank the screening pool for some candidates.
7. Launchers that did not exit with the training status made crashed jobs look successful; fixed for the encoder and text launchers.
8. **More data issues, 2026-10-17** (`CHANGELOG_text_to_text.md` Round 23): deepmind_math rows were stored as the text of bytes literals (`b'...\n'`); 20.1% of asqa targets were cut at 128 tokens and taught a false early stop; the assembled model capped output at 20 tokens. All fixed (the first two on read / by default for stage 2; the cap by a constructor argument).
9. **A test once deleted the real progress file** (`text_to_text_progress.json`, restored): tests must point path constants at temporary directories.
10. **`reasoning_to_text.py` (never run) deleted weight files on any load error and warmed up from stale names**; its NuminaMath target was the whole chain of thought cut to 32 tokens. Fixed in Round 1 of `CHANGELOG_reasoning_to_text.md`. `ocr_to_text.py` and `image_to_text.py` still have the delete-on-any-error loading and stale warm-start names: fix before running them.

## 9. Design document versus code (what exists)

| design element | status in code |
|---|---|
| text, vision, OCR, latent-state, short-memory encoders; encoder registry with modality embeddings | implemented; text, vision, OCR pretrained; latent-state and short memory untrained |
| hybrid linear-attention combiner + salience-gated adaptive pooling (4 to 128 cells) | implemented, trained inside text-to-text |
| state processor / router with expert embeddings and cosine selection | implemented; routing not exercised in text-to-text; `reasoning_to_text.py` trains the selection loss (`R2T_SELECTOR=learned`) or uses the fixed reasoning-then-text rule (`fixed`, the educational agent) |
| text output expert (recursive decoder, BAR, memory lookback, ACT, EOS) | implemented and trained; deployed config uses one recursion step |
| reasoning expert (TRM, 2 layers; VAE post-training) | implemented; `reasoning_to_text.py` now runs it as a four-phase curriculum (text, OCR+text, VAE text, VAE image+text) plus RL; tested end to end on CPU with fake data, never run on the cluster |
| "Fine-tune for education" (separate implementation, Text + OCR in, Text + Reasoning out) | `OverallModel.createEducationalAgent` (the research model with only the router swapped for `Logic.FixedSequenceRouter`: reasoning, then text, then eos) exists and is tested; nothing trained for it yet |
| local file / world / MemCell retrieval expert, internet search expert with swappable connectors | implemented as modules; untrained and unexercised |
| dimension tuning over 512 to 2048 | run over {768, 1024} only; 1024 chosen |
| encoder pretraining tasks (design list) | text and OCR encoders pretrained; vision uses DINO/iBOT self-distillation with Gram anchoring and high-resolution phases (the design lists supervised tasks such as depth and segmentation under `image_tune`/`image_train`) |
| image-, OCR-, reasoning-to-text stages; RAG, multi-turn, education fine-tune, audio, other experts | scripts exist for image, OCR and reasoning; the rest is design only |
| truthfulness measures (Brier, self-audit, anti-sycophancy) | Brier and self-correction implemented in the text-to-text loss; the rest is design only |

## 10. Not verified

`image_to_text.py` and `ocr_to_text.py` bodies were not read in full for this file (`reasoning_to_text.py` was read and changed on 2026-10-18); the vision encoder's Gram-anchoring and high-resolution phases have never run on the cluster; the retrieval experts were only read, not executed; parameter counts are for `dim=1024` with `T2T_DECODER_RECURSIVE_STEPS=1` and the FFN gate on (neither changes the counts except the single gate scalar). The optional decoder growth (layers, token memory, cache) is tested on CPU only and has not been trained or run on the cluster; whether it helps is a stage-2 experiment. The BPE tokenizer splits numbers into inconsistent chunks, which hampers arithmetic; changing it means retraining the text encoder.
