# Audit: text_to_text architecture, hyperparameters, and sources of degeneration

Scope: the modules that run in `MultimodalModel(text_only=True)` (`models/OverallModel.py`), which is what text_to_text.py trains:
the frozen text encoder, `EncodingCombination` (combine), `RoutingLogic` (router), the expert registry with `EOSExpert`, and `TextOutputExpert`.
Written 2026-10-14 during the target-leak investigation. "Read" means I read that code during this work; anything else is marked **not audited**.

## 1. Summary

| # | Finding | Status |
|---|---|---|
| 1 | **Target leak in the decoder**: BAR and ACT pool over all positions, so position t depends on later tokens. With 2+ recursion steps (production: 6), changing only the second target token moved the first-token logits by 13.7. Training and `validate()` loss were computed with the answer visible. | **Fixed** (causal ACT/BAR, default on). Prefix consistency 1e-5 at 1, 2, 6 steps. |
| 2 | Tied embedding initialised N(0,1): initial logits std 24, CE about 465 at d=1024. | Flag `T2T_DECODER_EMB_INIT=scaled` (std 1). Launcher default; searched in stage 0. |
| 3 | No gradient clipping anywhere; gradient norms 10 to 120 with spikes past 2000. | Flag `T2T_GRAD_CLIP`. Launcher default 1.0; searched. |
| 4 | Decoder lr / dropout / ACT epsilon / recursion depth not reachable without editing code. | Exposed (section 3). |
| 5 | Every reward / loss coefficient and tuned hp unreachable without editing code. | `T2T_OVERRIDES` (dotted keys), validated. |
| 6 | Diversity losses (`decoder_diversity_loss`, contrastive) have zero gradient when rows coincide. | **Open** (loss side). Not an architecture fix; the leak was the bigger cause. |
| 7 | Combine ReZero gates stay near zero for 600 steps (about 0.002 to 0.02). | **Open**: not shown to matter; the combine path passes the frozen encoder's pooled state nearly unchanged. |
| 8 | Post-norm residual dilution after cross-attention. | Tested with cross-attention gain x4 / x16 on the leaky decoder: no effect. That test was confounded by finding 1; not repeated. |
| 9 | Same decoder used by `image_to_text.py`, `ocr_to_text.py`, `reasoning_to_text.py` (they call `expert._recursive_decode`). | Fixed for all by the default. Their earlier results are invalid for the same reason. |

## 2. Degeneration sources checked, with evidence

| Source | How checked | Result |
|---|---|---|
| Future-token leak | Perturb later tokens, compare earlier logits; prefix consistency (full forward vs prefix-only forward) | Old: 13.7 and 16 to 18 logit differences. New: below 1e-4 for 1, 2, 6 steps. Covered by `test_decoder_variants.py::TestCausalDecoder`. |
| Logit scale at init | Logit std and CE on random targets at d=1024 | N(0,1): std 24, CE 465. N(0,d^-0.5): std 1.0, CE 23. |
| Gradient spikes | `gnorm_win50` / `gnorm_max50` in harness logs | Typical 10 to 120, max 2464; unclipped lr x0.1 arm hit 24,200 and lost all accuracy. |
| Encoder / state collapse | `koleo`, `encoder_koleo_win50`, `cm_state`, cross-source state similarity | Healthy in most arms; late positive `encoder_koleo` in the mode-mass and logit-cap arms; cross-source similarity rose from -0.03 to 0.6 once the decoder stopped using the state. |
| Input signal available | `probe_state_signal.py` | logi_glue first token 0.467 vs 0.380 majority; QA sources none. |
| State used by the decoder | `state_use_gap`, `first_token_accuracy` | Gap now stays positive in logi-only arms (before the causal fix; re-measure after it). |

## 3. Hyperparameters in the text path

"Reach" = how a value can be changed without editing code. `T2T_OVERRIDES` accepts dotted keys for `HYPERPARAMS` (e.g. `reward.ponder_cost_coef`,
`global.max_target_len`, `epochs_stage1`) and `hp.<name>` for the tuned training values.

### TextOutputExpert (`models/Experts/TextOutput.py`: factory, constructor, ACT, BAR, memory lookback, recursive decode and the start of `forward` read; the rest of the generation loop only skimmed)
| Name | Default | Reach | In stage-0 search |
|---|---|---|---|
| vocab_size | 32000 | code | no (tokenizer-bound) |
| d_model | 1024 | `global.d_model` (rebuilds everything; not searched) | no |
| nhead | 8 | code | no |
| dim_feedforward | 4 x d_model | code (factory) | no |
| dropout | 0.1 | `T2T_DECODER_DROPOUT` | yes |
| max_seq_len | 20 (OverallModel) | code | no |
| max_recursive_steps | 6 | `T2T_DECODER_RECURSIVE_STEPS` | yes (1, 2, 4, 6) |
| act epsilon | 0.01 | `T2T_DECODER_ACT_EPS` | yes |
| causal | on | `T2T_DECODER_CAUSAL=0` | no (always on) |
| tied-embedding init | N(0,1) | `T2T_DECODER_EMB_INIT=scaled` | yes |
| FFN gate | off | `T2T_DECODER_FFN_GATE=1` | yes |
| cross-attention gain | off | `T2T_DECODER_XATTN_SCALE` | yes |
| logit soft cap | off | `T2T_DECODER_LOGIT_CAP` | yes |
| generation temperature, top_k | 1.0, 50 | call arguments | no (free-run eval is greedy) |
| memory lookback | unused in training (`memory_vectors=None`) | n/a | no. Memory is independent of the target, so it cannot leak; its causality is not tested. |

### Router (`models/Logic.py`, read in full)
d_model, nhead 8, num_layers 2, dim_feedforward 4 x d_model, dropout 0.1, route_dim d_model/4, `state_rezero` init 0 (learned gate on the transformer branch).
Reach: code only (not searched). The router's routing vector is not used by text_to_text (the expert is called directly), only its state output.

### Combine (`models/Encoders/EncCombine.py`: the linear-attention block, encoder layer, pooling and the constructor signatures read; not every line)
d_model, nhead 8, dropout 0.1, dim_feedforward 4 x d_model, min_latent_tokens 4, max_latent_tokens 128, num_groups 2, linear_per_group 4, plus the ReZero scalars
(`residual_scale`, `ffn_residual_scale`, `attn_residual_scale`, init 0). Reach: code only. Not searched (architecture-defining, and the encoder side was fixed earlier).

### Training (`HYPERPARAMS`, all reachable by `T2T_OVERRIDES`)
| Group | Names | In search |
|---|---|---|
| tuned hp (`hp.*`) | learning_rate, weight_decay, warmup_steps, batch_size, label_smoothing, lr_min_scale | learning_rate, weight_decay, warmup_steps, batch_size, label_smoothing |
| decoder / clipping (env) | `T2T_DECODER_LR_SCALE`, `T2T_GRAD_CLIP` | yes |
| reward | ponder_cost_coef, decoder_diversity_coef, decoder_diversity_contrastive_coef, blank_answer_penalty_coef_{start,end}, scheduled_sampling_prob, entropy_coef | these seven |
| reward, not searched | task_loss_coef, length_penalty_coef, brier / repetition / content_closeness ramps, rl_* , koleo_* , salience_*, self_correct_*, mode_mass_coef (harmful, kept 0) | no |
| global | max_input_len, max_target_len, eval_every_batches, checkpoint_every_batches | no |

## 4. Not audited
- `models/Experts/ExpRegistry.py` (336 lines): wiring only is exercised (`set_pipeline`, `add_expert`, `get_expert`, `store_weights`); internals not read.
- `models/Encoders/TextEncoder.py`: frozen in text_to_text; no training here.
- `models/Experts/Reasoning.py` has its own `ACTModule` and `BlockAttentionResidual`. It refines a latent state and does not consume target tokens, so it is not a target-leak path, but it was not audited for other pooling issues.
- `LocalMem.py`, `InternetSearch.py`, `ShortMemory.py`, `LatentState.py`, `EncRegistry.py`, `OCREncoder.py`, `VisionEncoder.py` (vision was audited separately, see CHANGELOG_enc_pre.md): not part of the text-only path.

## 5. Residual risks after the fix
- All earlier decoder experiments, the old stage-1 checkpoints in `bench/`, and any `val_loss` series from before this change were produced with the leak and are not comparable.
- The per-position BAR costs more memory and compute; measure before scaling.
- `ponder_cost` is now the mean over positions of steps taken (it was a per-item count); its coefficient (0.01, divided by max steps) was not retuned.
- Whether the decoder now learns to use the state, and whether logi_glue accuracy reaches the 0.47 ceiling, is not yet shown on any run. Stage 0 measures it.
