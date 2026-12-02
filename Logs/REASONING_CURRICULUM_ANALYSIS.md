# Does the OCR / reasoning curriculum have enough data? (2026-10-30)

Request: "analyze the curriculum for the reasoning stages to anticipate if the process needs more data to prevent overfitting. I'm not too worried about the OCR to text stage since ... both modules are pretrained and just need to be roughly fine-tuned to work with each other."

Method: arithmetic on the configuration of `reasoning_to_text.py` and `ocr_to_text.py` (`python analyze_reasoning_curriculum.py` reproduces every number; read-only), with row counts and answer lengths measured on 2026-10-30 by the scripts' own loaders and the SentencePiece codec used for training; the image sources come from their dataset cards (marked "card"). **Nothing here is a trained result**: it says where overfitting is likely, not how much. The confirming experiments are listed at the end. The mock fit runs (`mock_runs.py fit`, section 6) check that the stages can fit data at all.

## 1. What is trained, and on what

Every reasoning phase updates the same parts together (`_build_optimizer`: all parameters with `requires_grad`; the encoders are frozen): combine 147.6M, router 30.1M, decoder (`text_output`) 63.2M, reasoning core 43.0M (+ VAE 1.4M from `vae_text`), about 440M trainable parameters in all, 284M of them in those four. In the VAE phases only the reasoning core is slowed (0.01 x the learning rate); combine, router, decoder and the VAE run at the full rate.

| phase | own rows (95% train) | replay | epochs / optimizer steps (batch 8) | answer tokens per epoch | decoder-facing signal |
|---|---|---|---|---|---|
| trm_text | 114,625: NuminaMath 95,000 (83%), CommonsenseQA 10,413, GSM8K 7,099, LogiGlue 1,337, TruthfulQA 776 | none | 5 / 71.6k | 0.75M, of which 96% from NuminaMath | 1.1 to 10.8 tokens per answer |
| trm_ocr | 10,837: DocVQA 4,750, rendered GSM8K 4,750, rendered logic 1,337 | 2,709 text rows | 5 / 8.5k | 0.04M | 1 to 4 tokens |
| vae_text | the trm_text rows again | all 10,837 OCR rows | 5 / 78.4k | 0.78M | as trm_text |
| vae_image | 37,512: ChartQA 26,884 (72%), ScienceQA 5,700, AI2D 2,933, Geometry3K 1,995 | 9,378 | 5 / 29.3k | 0.13M | 1 to 3 tokens |
| rl | no new data | | 1,500 iterations x 8 = 12,000 sampled rows, lr 5e-6 | | |

Answer lengths (measured): LogiGlue 1.2 tokens (3 labels), GSM8K 1.1 (866 distinct numbers), CommonsenseQA 1.0 (5 letters), TruthfulQA 10.8, NuminaMath 7.6 (median 3, 54% distinct). The trajectories (the worked solutions) are 69 tokens for GSM8K and 448 for NuminaMath (cut to 256 for the imitation loss, which trains the reasoning core in the frozen encoder's space, not the decoder).

## 2. Findings

1. **trm_text and vae_text are one source with four rounding errors.** NuminaMath is 83% of the rows and 96% of the answer tokens. LogiGlue is 1.2% of the rows, TruthfulQA 0.7%. For the optimizer the logic and truthfulness sources hardly exist, and what little they contribute is repeated.
2. **Three sources are memorised within one or two epochs.** LogiGlue: 1,337 training rows, three possible answers. TruthfulQA: 776 rows. CommonsenseQA: 10,413 rows, five possible answers. With 284M co-trained parameters and five passes, these are fitted, not learned; their validation numbers are tiny samples (5% of 1,408 = 70 logic rows, 41 TruthfulQA rows) with errors of 5 to 12 percentage points.
3. **The same problems come back about twenty times.** The 1,408 logic and 7,473 GSM8K problems are trained as text in trm_text (5 passes) and in vae_text (5 passes), as rendered pages in trm_ocr (5 passes; `rendered_logic` is all of LogiGlue, `rendered_math` 5,000 of GSM8K) and through the replay of later phases: 22 passes over the same problems in three modalities. The rendered pages are useful as a test of the OCR path, but they add no new problems: 56% of the rows of trm_ocr are copies of problems already seen as text.
4. **Cross-phase validation leak (found by reading the code, not measured).** Every phase splits its own data folder independently (`split_dataset`), and the rendered sources are built from all of LogiGlue / GSM8K, not from the training side of the text split. A problem in the validation side of trm_text (shared by vae_text) is therefore, with about 95% probability for logic and about 64% for GSM8K (95% x the 67% of GSM8K that is rendered), a training page in trm_ocr. The validation of vae_text (and of rl) for logic and GSM8K rewards remembering, as the group-aware split of Round 3 fixed inside one phase.
5. **vae_text trains the base a second time.** It re-uses the trm_text rows for another five epochs with combine, router and decoder at the full learning rate (only the reasoning core is slowed), plus the whole OCR pool each epoch. That is the phase most likely to overfit the shared parameters, for the least new information.
6. **The decoder is starved of text, which is a forgetting risk more than an overfitting one.** In trm_text it gets 0.75M answer tokens per epoch, 1 to 8 tokens per target, against roughly 20M per epoch (estimate: 136k Orca-Math solutions of about 150 tokens) in the wide-full stage that made it fluent, about 27 times less and no long target at all. Nothing in the reasoning phases replays the text_to_text rows (the replay is of earlier reasoning phases; the OCR stage replays only the six old sources, none of the wide-full ones). After tens of thousands of steps on one-token answers the worked-solution writing is the first thing to go, and that writing is what the "reasoning module calls the decoder to transcribe its train of thought" requirement needs.
7. **The image phase is ChartQA plus three small multiple-choice sets.** Geometry3K (about 2k) and AI2D (2.9k) have four options each and are memorised in one or two epochs; ChartQA is 72% of the rows. AI2D comes from the test split only, so there is nothing left to evaluate on.
8. **OCR stage (not a worry, but the premise is wrong).** `lmms-lab/DocVQA` has only validation (5,349 questions, about 1,286 pages) and test (no answers) splits; the script's `train` attempt fails and is skipped with a `[data] SKIP` line, so the stage trains on the 5,349 validation questions (split by document, 95/5), about 1,900 optimizer steps. The candidates file says "about 39k train" for this repository; that is not what the card lists. For a light alignment of two pretrained modules this may be enough; the evidence will be the fit test and the validation by document.

## 3. Does it need more data?

For **the decoder and the shared base (combine, router): yes, and of a particular kind.** Not more final-answer rows, but long-form text: the worked solutions already in hand as trajectories (NuminaMath 95k x up to 448 tokens, GSM8K 7k x 69 tokens) used as decoder targets ("write the chain, then the answer"), and a replay of the wide-full worked-solution rows. That adds tens of millions of text tokens per epoch, makes the "transcribe the train of thought" ability something the phases train instead of erase, and costs no download.
For **the reasoning core (43M): probably not for trm_text** (about 25M trajectory tokens per epoch, 108k rows with a real worked solution), but it only ever sees math solutions; logic rows have no trajectory unless Qwen generates one (capped at 20,000 per run).
For **the small classification sources: more diverse data, or fewer passes.** LogiGlue's other configs (ProofWriter, LogiQA, LogicNLI, bAbI task 16) are loaded by text_to_text already and are one change away; StrategyQA, AQuA-RAT, FinQA, TAT-QA and MetaMathQA are the candidates of `REASONING_DATASET_CANDIDATES.md`.

## 4. Changes that need no new data (listed by expected value for the effort)

1. A **keyed split across phases**: decide validation membership by a hash of the problem text, so that a problem is validation in every modality and phase.
2. **Fewer passes for tiny sources** (an epoch window per source, as `T2T_EPOCH_WINDOWS` does in text_to_text) or a down-weight, and early stopping per source on the validation metric.
3. **Freeze combine, router and decoder in the VAE phases**, or give the VAE its own small slice of data, so that the second five epochs cannot overfit the shared base.
4. **Replay of wide-full rows** into the OCR stage and the reasoning phases (a `T2T`-style replay like `OCR2T_REPLAY`, but over the wide sources).
5. **Trajectory as the decoder target** where a worked solution exists (see section 3).

## 5. Experiments that would confirm these readings (none has been run)

- The `fit` mock on the cluster with the real stage-1 weights and real rows (`sbatch mock_runs.sh fit --from-csv <data dir> --prefix t2t_stage1_long --device auto`): fit of each stage, and the cross-entropy of the starting decoder on real long-target text rows before and after each stage (forgetting).
- A **learning curve** per phase: train trm_text on 10%, 30% and 100% of the rows with the real data and compare the validation gap per source; the point where the gap stops closing is the data a source needs.
- Count the cross-phase overlap of validation problems directly on the compiled data (finding 4).

## 6. Mock fit runs (this session)

Run locally on a CPU with synthesized stage-1-shaped weights and random frozen encoders (`RUNS_CATALOG.md` section 27); the cluster run with the real stage-1 weights and encoders is the real test.
- **The reasoning phases fit.** trm_text, trm_ocr and vae_text each drive the loss on their (validation = training) rows down to 21 to 48% of the first epoch's and raise the reward (0.00 to 0.53, 0.17 to 0.39, 0.20 to 0.47), refuse to start before their predecessor and load it, and stay finite: 29 of 29 checks.
- **The OCR stage did not fit in the mock, and the reason is informative.** The loss falls to the entropy of the answers' marginal distribution (1.35) and the predictions are all the same: the pooled states of the twelve rows have mean pairwise cosine 1.000 before and after training, because the (random) page features swamp the question. With the real OCR encoder this may not happen, but nothing in `ocr_to_text.py` (no KoLeo, no state-diversity term, unlike `text_to_text.py` and `reasoning_to_text.py`) would stop it if it did. The cluster run measures it; the hard check is cosine below 0.9.
- **Forgetting is visible even at mock scale.** The text rows' loss doubles (0.69 to 1.46) across trm_ocr and the first epoch of vae_text and needs ten epochs to come back.
- **A fault outside the data question:** the three later stage scripts still swallow a failed checkpoint save and train on (the f1 incident); the guards exist only in `text_to_text.py`.

## 7. What I would do, in order
1. Before any of these stages is submitted: port the checkpoint guards (stop after n failed saves, preflight write, no completion on stale weights) to `ocr_to_text.py`, `reasoning_to_text.py` and `image_to_text.py`.
2. Run the cluster fit test (command in section 5 above / RUNS_CATALOG 27) and read the state-distinctness line and the forgetting numbers; if the OCR state is collapsed with the real encoder, add the state-diversity (KoLeo) term to `ocr_to_text.py` as in the text stage.
3. Change the reasoning phases' data before they run: trajectories as decoder targets plus a replay of wide-full rows (findings 5 and 6), a keyed validation split across phases (4), fewer passes for the tiny sources (2) and a frozen base in the VAE phases (5); then add the extra text sources (LogiGlue's other configs first, they need no new loader).
4. Only then spend cluster time on the phases themselves.

## 8. Cluster fit mock (job 4892873, 2026-10-30): what it adds
Run with the real stage-1 weights, real frozen encoders and real text rows (`RUNS_CATALOG.md` section 27a). (1) The three stages fit: OCR reward 0.08 to 1.00, trm_text 0.20 to 0.43; trm_ocr and vae_text fit more slowly (loss ratios 0.63 and 0.62 over 10 epochs, rewards double). (2) **Finding 6 is now measured, in an exaggerated regime:** the decoder's cross-entropy on real long text rows rises from 11 nats (stage 1) to 22 (after trm_text), 27 (after trm_ocr and vae_text), and the short-answer source trivia_qa from 1.6 to 19.5; no stage replays text rows of the wide-full kind. (3) **The OCR state check failed** (cosine 0.995; the question-alone states drift from 0.31 to 0.999) at a rate above the real search range and with replay off; `ocr_to_text.py` has no state-diversity term. By the rule written in section 7 (step 2) this triggers the KoLeo term for the OCR stage, but the regime confound has to be removed first (`--fit-lr 1e-4`). Consequence for section 7: step 3 (text replay and trajectory targets) moves from "before the phases run" to "required before the phases run".

## 9. What was built from this analysis (2026-10-30, evening) and what was not
Request: "implement all of the blockers from decisions 1-3". Built, all opt-in, defaults unchanged (details and tests in `CHANGELOG_reasoning_to_text.md` Round 5, `CHANGELOG_ocr_to_text.md` Round 4, `CHANGELOG_t2t_replay.md`, `CHANGELOG_text_escape.md` Round 3, `CHANGELOG_text_to_text.md` Round 38):
- finding 6 (the decoder is starved of text): **text replay of the wide-full rows** in the OCR stage (`OCR2T_REPLAY_TAG`, `OCR2T_REPLAY_SOURCES=old,wide`) and in every reasoning phase but `rl` (`R2T_TEXT_REPLAY`), with the rows' own token caps; and **worked solutions as decoder targets** (`reward.trajectory_decoder_coef`), which turns the 95k NuminaMath and 7k GSM8K solutions the phases already hold into long-form decoder training with no download;
- the decoder's rate: **`decoder_lr_scale`** for the reasoning phases (the stage-0 winner's 0.3 was applied in text_to_text and not here);
- finding "OCR state collapse" (section 8): the **KoLeo term** for the OCR stage (`reward.koleo_coef`), off until the cluster `stage-options` mock or a run shows it is needed;
- the escape layer: both stages **follow the marker** beside the weights they start from, which they did not read before (cf cannot be their start without it).
Not built: the keyed validation split across phases (section 4, item 1), fewer passes for the tiny sources (item 2), a frozen base in the VAE phases (item 3), and any new data source (`REASONING_DATASET_CANDIDATES.md`, with the paper rule of its section 11). Finding 4 (the cross-phase validation leak) is therefore still open: with text replay on, validation also mixes in clean text rows, which does not touch it.
What would show whether the options work: `mock_runs.py stage-options` runs the OCR stage and three reasoning phases twice from the same weights, once with the options and once without, and compares the decoder's cross-entropy on real long text after each stage (section 8's measurement) and the OCR pooled-state cosine; the command is in `mock_runs.sh`.
