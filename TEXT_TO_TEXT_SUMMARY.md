# The text-to-text sequence: what was changed, what worked, and where the decoder ended up

Status as of 2026-11-24. This document is self-contained: it explains the project, the model, every run name and every metric it uses, so it can be read without any other file. The detailed logs it was compiled from are listed in the appendix for anyone who wants to check a number; no number here is new, and where a later reading corrected an earlier one, the correction is stated next to the claim and collected in section 8.

---

## 1. The result in one screen

**The final text decoder is called `cb`.** It is the base that every later stage of the project (reading document pages, reasoning, images) starts from.

| | |
|---|---|
| What it is | the trained text path of a multimodal model: a small decoder that writes text from a latent "state", plus the two modules that build that state from the input text (details in section 2) |
| Weights | `t2t_stage2_wide-bal_cb_*_best_epoch_0016_complete_valLoss3.7737.pt`, with the character-space marker `t2t_stage2_wide-bal_cb_text_escape.json` (section 4F) |
| How it was made | three stages: a hyperparameter search (stage 0), training on logic and question answering (stage 1), then training on long-form text, worked solutions and instructions (stage 2, mix `wide-bal`, 24-epoch schedule, early stop after epoch 18, best epoch 16, about 4.4 hours) |
| Size | the text-only model has 267.2 M parameters, about 241 M of them trained; the decoder is **one** transformer layer (63.2 M parameters) |
| Stage-2 data | 21 sources in six groups, about 126,900 rows per epoch, math 14.4% (the smallest group); all fifteen licences of the sources added in stage 2 pass an automatic gate with no exception |
| What it does well | writes answers of the right type and form; keeps the question-answering levels reached in stage 1; remembers the logic dataset `logi_glue` (cross-entropy 2.36 to **1.18**, accuracy 0.470 to 0.510); learned the new short-answer and logic sources (`ruletaker` free-run reward 0.839, `strategyqa` 0.550); writes text as long as the targets |
| What it does not do | it is **not a standalone answerer**: free-running text on long targets loops (0.56 of the diagnosis rows loop from the start of generation), final-answer accuracy on worked math solutions is about 0 (`gsm8k` and `math_l1_3` 0.0, `orca_math` 3.3%), extracting an answer from a passage is at chance (`squad_v2` accuracy 0.075 against a 0.070 baseline), and the state loses the digits of the input (a linear readout of the input's digits gives 0.478 at the frozen encoder and 0.325 after the pooling) |
| Status | chosen as the project's decoder, to be treated as ground truth for later stages, on 2026-11-03. Changing the stage-2 data mix now would mean redoing every later stage |

In one sentence: the sequence produced a text head that is fluent on topic and form and stable under training, and it settled, with measurements, that the remaining limits (loops, lost digits, extraction) are not problems of decoder depth, of text volume, of the loss recipe or of the data mix.

---

## 2. Background

### 2.1 The project and why there is a text-to-text sequence

The project builds a multimodal model (text, document pages read by an OCR encoder, images) for a research paper and for a smaller student model. All modalities are turned into one **latent state**, and experts write the output from it. Training happens in a fixed order of **stages**, each starting from the weights of the one before. The first sequence, **text-to-text**, trains the text path alone (text in, text out). Its final decoder is then reused by every later stage: OCR-to-text (a page image in), reasoning, and image-to-text. This is why the decoder had to be good at writing its own long text before anything else was trained on top of it. All training runs on a university cluster with 6-GPU nodes (up to 5 nodes per job).

### 2.2 The model, as far as this document needs it

```
input text -> frozen text encoder -> "combine" -> "router" -> state -> text decoder -> output text
```

* **Text encoder** (26 M parameters, 32,000-piece byte-pair tokenizer): pre-trained separately and **frozen** in this sequence.
* **combine** (147.6 M): a 10-layer encoder that mixes the token encodings, followed by an attention pooling that keeps between 4 and 128 learned **cells**. The cells are the state.
* **router** (30.1 M): a 2-layer transformer over the cells; it also produces a vector that picks which expert acts.
* **text decoder** (63.2 M): one transformer decoder layer, applied recursively a few times per token with an adaptive halting rule, that cross-attends to the state and writes text token by token.
* Trained in this sequence: combine, router and decoder. All three are saved separately, and the decoder is also stored inside an "expert registry" file.

### 2.3 The three stages

| Stage | What it is | What it produced |
|---|---|---|
| **0** (about 2026-10-13 to 10-15) | A random search with successive halving of the decoder's configuration (learning rate, clipping, dropout, recursion depth, embedding initialisation, ...) on a pool of `logi_glue` rows: 24 candidates in round 1, 60 more around the best in a refine round | the configuration `c48` and recursion depth 1 |
| **1** | The whole text path on three datasets: `logi_glue` (logical entailment), `trivia_qa` and `nq_open` (factual questions); 357,989 training rows, 18,838 validation rows. First run: 50 epochs, 34 h on 5 nodes. The run used from then on (`long`) used full-length logic prompts: 20 epochs, 13 h | `t2t_stage1_long`, best epoch 19, validation loss 2.1586 on the mixed set (**2.8208 on clean rows**) |
| **2** | Long-form text, worked solutions and instruction following, with a small replay of stage-1 question answering | `p1`, then `cf`, `cc` and finally **`cb`** (section 4D) |

### 2.4 Glossary

| Term | Meaning |
|---|---|
| **State collapse** | the state (and so the output) is the same for every input. Measured as the cosine similarity of the pooled state between different inputs: about 1.0 means collapsed, about 0.0 to 0.2 healthy |
| **ReZero scale** | a learned multiplier on a residual branch, initialised to 0, so a freshly added layer starts as the identity and cannot destroy what is already there |
| **KoLeo term** | a regulariser that pushes the embeddings of different inputs apart (it rewards a large distance to each embedding's nearest neighbour), used against collapse |
| **Teacher-forced cross-entropy** (CE, in nats) | how surprised the decoder is by the true next token when it is given the true previous tokens; lower is better. "Composite validation loss" is the training objective on the validation rows and is **only comparable between runs with the same data and loss terms** |
| **First-token accuracy / CE** | the same measured on the first token of the answer only |
| **Free run** | letting the decoder generate from scratch (greedy decoding). **Free-run reward** scores the result (exact match or numeric equality for short answers, ROUGE-L, an overlap score, for long text). **Loop rate**: the share of free runs that contain a repeated 4-gram |
| **Final-answer accuracy** | for worked solutions: whether the answer at the end is right |
| **Clean rows** | validation rows whose question does not occur in any training data of the model being compared; **seen rows** are those that do. Many datasets contain duplicates, so unclean comparisons mostly measure memory |
| **Scheduled sampling** | during training, sometimes feeding the model its own prediction instead of the true previous token |
| **Replay** | mixing rows of an earlier stage into a later one so that it is not forgotten |
| **Epoch window** | a fresh slice of a very large source used each epoch, instead of the whole source |
| **Retention** | how much of the earlier stage's behaviour survives (here: first-token accuracy on `trivia_qa` rows the model memorised in stage 1) |
| **State-use gap** | the increase in CE when the decoder is given the state of a different row of the same source: how much the decoder actually uses its state |

### 2.5 The runs, by name

| Name | What it was |
|---|---|
| `c00` to `c48` | stage-0 candidates; `c48` is the winner |
| `long` | stage 1 on full-length prompts (the stage-1 weights used afterwards) |
| `long_x` | an attempted continuation of stage 1 |
| `p1`, `l1`, `l2`, `l4`, `l4tm`, `p2`, `p4` | stage 2 on three sources (`asqa`, `deepmind_math`, `minerva_math`): `l*` the first depth trials (1, 2, 4 decoder layers; `tm` = with token memory), `p*` the same depth trials with the final recipe; `p1` is the 1-layer production run |
| `w1`, `w2`, `w4`, `w4tm` | the first "wide" stage 2 (eight added sources, capped) with the old loss recipe, 1 / 2 / 4 layers |
| `b0`, `s0`, `ce` | 4-epoch loss-recipe trials: the old recipe, scheduled sampling off, cross-entropy only |
| `cw`, `cf`, `ctm`, `tm1`, `tm3` | the corrected recipe (cross-entropy only) on `wide` (`cw`, `ctm`, `tm1`, `tm3`) and on `wide-full` (`cf`); `tm` runs add token memory |
| `f1`, `f4` | the first full-data runs, which lost every checkpoint (section 4H) |
| `cc`, `cctm` | the same recipe on licence-clean data (`wide-clean`) |
| `co` | a variant that was set up and rejected before running |
| **`cb`** | the final run, on the balanced mix `wide-bal` |

---

## 3. The result of each stage, briefly

* **Stage 0** found a decoder configuration that for the first time scored above the answer prior (first-token cross-entropy gain of +0.45 to +0.57 nats over the unigram answer prior, best single evaluations +0.85) once the decoder was made causal (section 4B). The refine round showed a flat neighbourhood: its winner beat its control by 0.061, within the noise of the maximum of 31 candidates.
* **Stage 1** trained stably (no collapse, no NaN) but mostly added memorisation of question-answering rows; on clean rows its question-answering is weak and its logic (`logi_glue`) signal is modest but real. Full-length prompts mattered (section 4C).
* **Stage 2** took six iterations of recipe and data (sections 4C to 4E) to reach `cb`.

---

## 4. The changes, in the order they were made

### A. Stopping the state from collapsing (before stage 0)

The first real-scale runs produced the same output for every input. Diagnostics showed the **state itself** was collapsing (cosine similarity of pooled states within and across datasets about 1.0 at every checkpoint), so the decoder was not at fault. A layer-by-layer trace localised it: the difference between inputs fell from 0.1792 to 0.0033 **inside the first layer** of the combine encoder, and the other nine layers only inherited it.

What fixed it: a **ReZero scale** on every residual branch of the combine encoder, its pooling feed-forward and the router (the stack starts as the identity), plus the **KoLeo term** on the encoder's output. A second KoLeo term on the pooled output duplicated the first and made early training worse in an A/B run, so it is off. The last confirming run held the difference between inputs flat at about 0.05 from the pooled state through the router.

### B. The decoder could see the answer it predicted

With two or more recursion steps the decoder's halting and attention-residual modules averaged over all positions of the sequence, so the prediction at position 0 depended on later true tokens (changing the second target token moved the first position's logits by 13.7). Training and validation loss therefore saw the answer, the decoder had no need for the state, and generation (where later positions do not exist) got an untrained function. **The decoder is now causal.** This is why stage-0 candidates began to beat the answer prior.

### C. Stages 0 and 1

| Change | Why | What it did |
|---|---|---|
| Scaled embedding initialisation, logit cap, gradient clipping at 1.0, separate learning-rate groups | the default random embedding initialisation was the worst setting (8 of 9 candidates that used it scored below -1.4) | scaled initialisation became the default |
| The stage-0 winner `c48` is applied to stages 1 and 2 | one search, used everywhere | `c48` = the earlier best configuration plus logit cap 30, batch 32, entropy coefficient 0.02, ponder cost 0 |
| A safer checkpoint loader | the architecture fixes of section A added parameters, and the warm start and the mid-run resume treated **any** load failure as file corruption and deleted the checkpoint: the first warm start under the new architecture would have destroyed 18 to 31 real epochs of stage-1 weights | a parameter-set mismatch is recoverable and never deletes |
| Per-source evaluation and a collapse watchdog | see a collapse early | used from stage 1 on |
| Full-length `logi_glue` prompts (384 words instead of 96) | the 96-word cap removed the statement, question and options from most logic prompts | the rerun `long` reached 2.1586 and a real but modest logic signal (first-token accuracy 0.505 against a 0.383 baseline) |
| Evaluation on clean rows | 84.4% of the `trivia_qa` validation questions also occur in training, so stage-1 numbers were largely memory | all later comparisons use clean rows (see the corrections in section 8) |
| Extending stage 1 (`long_x`) | the loss was still falling slightly at the floor learning rate | **no gain** (clean baseline 2.8208, best 2.8134, stopped at epoch 3) |

### D. The stage-2 data mix: six iterations

| # | Tag (run) | What changed | What it taught |
|---|---|---|---|
| 0 | `long` (`p1`) | stage 2 on `asqa`, `deepmind_math`, `minerva_math` only (28,140 rows, about 90% of them `deepmind_math`) plus a **10% replay of stage-1 question answering** | the replay prevents forgetting: without it stage 2 loses most of the memorised rows (seen `trivia_qa` 0.96 to 0.61), with it they stay (0.915) at little cost. But the decoder only wrote short answers and its long text looped |
| 1 | `wide` (`w1`, `cw`) | eight sources added (capped), a reversible **escape layer** for characters the tokenizer lacks (section F) | input-related text of the right length, but 80% to 84% of long outputs looped |
| 2 | `wide-full` (`cf`) | every row that fits, longer length caps, one large news-summary source as a 60,000-row epoch window | with the corrected loss recipe (section E) the best decoder so far (CE 3.42), **but** trained on one non-commercial and one untagged dataset, so it cannot be cited in a paper |
| 3 | `wide-clean` (`cc`) | the two restricted datasets replaced by ones with accepted licences (`qasc`, `cnn_dailymail`) | level with `cf` on rows neither saw; the replacement news source gave no free-run gain and 55% of its outputs looped; `logi_glue` was forgotten (CE 2.41 against 1.97) because it was in neither the stage-2 sources nor the replay |
| 3a | `wide-core` (`co`, **never run**) | drop `cnn_dailymail`, replay `logi_glue` | **rejected before running**: removing the only large non-math long-form source made the mix 71.7% math (97% of the target tokens) |
| 4 | **`wide-bal` (`cb`)** | eight new sources (`dolly_open`, `oasst1`, `ultrachat`, `quartz`, `squad_v2`, `hotpot_qa`, `ruletaker`, `strategyqa`), math windowed down to the minority, replay 0.31 over `trivia_qa`, `nq_open`, `logi_glue` | the final decoder (section 6) |

### E. The loss recipe

The full-data runs showed **underfitting** (training cross-entropy 4 to 5 nats, as high as validation), which weakened the idea that the decoder was short of text. Three 4-epoch arms on the same data isolated the cause:

| Arm | What | Result |
|---|---|---|
| `b0` | the existing recipe | the reference; 87 min |
| `s0` | scheduled sampling off | cross-entropy **0.24 nats lower than `b0`** (4.87), first-token accuracy +0.03, loops from the start of generation 0.60 to 0.38, 75 min |
| `ce` | plain cross-entropy for the decoder only | the same as `s0` to three decimals (4.87), **41 min** |

Scheduled sampling (35% of rows were fed the model's own looping rollout while the targets stayed true) was **hurting**; the other auxiliary decoder terms made no difference and doubled the time. Plain cross-entropy has been the recipe since. With it, 12 epochs (`cw`) beat the old recipe (`w1`) on every measure, and `cf` (four times the text) passed the data test: **CE 4.42 to 3.42 on the same rows**, top-1 accuracy 0.25 to 0.39, loops from the start 0.57 to 0.40. Under the old recipe the same text volume had changed nothing: the recipe was the lock, the text the key.

### F. The character layer and the replay

* **Escape layer.** The tokenizer has no piece for `* \ ^ _ # < > { } | ~` and a few others, so 6.9% of `deepmind_math` target tokens and 21.6% of `minerva_math` target tokens were the unknown token: the decoder was being trained to emit it for `*` and `\`. A reversible layer (`@` plus a letter code for those characters, a canonical spelling for typography) brings every source to 0.00 unknown tokens with no round-trip failure on 46,315 rows. The character space a model was trained in is recorded in a small marker file beside its weights and followed automatically by every later stage.
* **Replay module.** Later stages train on one-token answers, which makes a fluent decoder forget how to write long text (in a mock of those stages the cross-entropy on real long text rose from 11 to 27 nats, and on `trivia_qa` from 1.6 to 19.5). A replay module mixes licence-clean long-form rows, with their own length caps, into those stages.

### G. Licences

The decoder is meant for a paper, so every dataset passes an automatic gate that refuses non-commercial and untagged licences unless an explicit override is set. The `wide-full` build did use the override (one non-commercial dataset, one without a licence tag), which is why `cf` cannot be cited; both were replaced, and no later build uses an override: every source added since passed on its card. **Still open for the paper:** the two stage-1 sources `logi_glue` (it may include non-commercial parts) and `minerva_math` have no usable licence; the project lead decided to keep them as they are and the paper must say so. Two of the generated-text sources (`ultrachat`, `orca_math`) are model-written text under permissive cards, so the generating provider's terms also apply.

### H. Infrastructure that changed what the results can be trusted for

* **Checkpoint guards.** Two full-data runs trained for 18 and about 27 hours and kept nothing, because the weights folder could no longer take a file (probably a full quota) and the save routine swallowed the failure by design. Now: a run stops after n consecutive failed saves, a 12 GB write test runs before training, and a stage is never recorded as complete when its last save failed. The same guards were added to the later stages.
* **Mock runs.** The OCR and reasoning stages were exercised on a CPU and then on the cluster from `cc` and `cb` (22 of 22, 35 of 35 and 49 of 49 automatic checks passed with `cb`) before the real stages started.

---

## 5. What worked

1. **Fixing the state collapse at its source** (ReZero scales and the KoLeo term) rather than adding more loss terms downstream.
2. **Making the decoder causal.** Without it no decoder experiment meant anything.
3. **Plain cross-entropy for the decoder.** Switching scheduled sampling off is worth 0.24 nats at an equal schedule and 14% less time; removing every auxiliary term made it twice as fast with the same result.
4. **More and broader text, once the recipe was right.** `cf` against `w1` on the same rows: CE -1.0 nats, top-1 accuracy 0.25 to 0.39.
5. **A small replay of stage-1 question answering in stage 2** (and of `logi_glue` in `cb`). Memorised `trivia_qa` retention stayed at 0.83 to 0.92 in the runs that had the replay (`p1`, `cw`, `cf`) against a drop to 0.61 without it; `logi_glue` cross-entropy went from 2.36 to 1.18.
6. **The escape layer.** 0.00 unknown tokens, lossless.
7. **Early stopping and picking the best epoch.** Stage 2 reached its best at epoch 3 to 4 of schedules of 12 to 40 (`p1`); `cb` was converged at epoch 16, unlike `cc`, which was still improving at epoch 11.
8. **Clean, cross-dataset evaluation** (rows that no compared model trained on). It overturned two apparent results (section 8).

## 6. What did not work, and was settled

| Tried | Result |
|---|---|
| A deeper decoder (2 and 4 layers; 4 layers plus token memory) | no gain on any clean measure; best validation loss `p1` 3.1468 (1 layer), `p4` 3.1563, `p2` 3.1643; **several independent comparisons agree** (four variants, a clean-measure check, controlled reruns, the decoder diagnosis); the 1-layer decoder is final |
| **Token memory** (a gated path that lets the decoder read the input tokens directly instead of only the pooled state) | **null three times**: 4-epoch screens `tm1` and `tm3`, and at 12 epochs `cctm` (copy-token CE 3.35 against 3.31, the gate moved from 0.3 to 0.249 and did not help); `ctm` was null by construction (its gate could not open) |
| Extending stage 1 (`long_x`) | no gain |
| Four times more text under the old recipe (`f1`, `f4`) | no change (and both runs lost their checkpoints) |
| `cnn_dailymail` as the long-form source | no free-run gain, 55% of outputs looped, 22% of every epoch |
| A math-heavy mix (`co`, and `cc` at 59%) | math took 59% to 72% of the rows and left the long-form text to one source |
| Any data mix against the **loops** | unchanged: 0.56 loops from the start for `cb` against 0.54 for `cc` on the same rows |

---

## 7. The final results for the decoder

Composite validation losses are **not comparable across runs with different mixes** (each has its own validation rows and loss terms): the table is a history, not a ranking. CE values in the middle rows are the pure teacher-forced cross-entropy from a separate diagnosis script.

| Decoder | Data | Reading |
|---|---|---|
| `t2t_stage1_long` | stage 1, 20 epochs | validation 2.1586 on the mixed set; **2.8208 on clean rows**; a modest, real `logi_glue` signal; `trivia_qa` is memory |
| `p1` | stage 2 on three sources, replay 0.1 | best epoch 3, validation 3.1468; right type and format of answer, mostly wrong content (clean first-token accuracy: `trivia_qa` 6%, `nq_open` 18%, `deepmind_math` 43%, `logi_glue` 49%); long answers repeat |
| `w1` | `wide`, old recipe | CE 4.42 on long targets, loops from the start 0.60, 80% to 84% of long outputs loop |
| `cw` | `wide`, plain CE, 12 epochs | better than `w1` on every measure but not a clear win (CE 4.19, loops 0.48) |
| `cf` | `wide-full` | CE 3.42 on the same rows, loops from the start 0.40; **not citable** |
| `cc` | `wide-clean` | level with `cf` on rows neither saw (mean accuracy difference +0.002); citable |
| **`cb`** | **`wide-bal`** | validation 3.7737 (best epoch 16); see below |

### `cb` against `cc`, on rows neither trained on (200 per source; 60 for the free run)

The readings below were written before the results, with thresholds chosen by the project team (they are not standards), and applied as written, including the ones `cb` failed.

| Reading | Outcome |
|---|---|
| (1) the new mix costs nothing on the old sources | **fails**: mean accuracy -0.030 and mean CE +0.133 over the 12 shared sources other than `logi_glue`. The damage is two sources: `orca_math` (CE 1.14 to 1.99, accuracy 0.660 to 0.425) and `dolly_ctx` (6.08 to 6.69). The other ten are level (accuracy -0.006, CE +0.015) |
| (2) the `logi_glue` replay fixed the forgetting | **passes** by a wide margin: CE 2.36 to 1.18 (`cf` had 1.97), accuracy 0.470 to 0.510, free-run reward 0.503 to 0.550 |
| (3) non-math long-form text improved | **mixed**: free-run reward is higher on held-out `dolly_open` (0.076 against 0.009), `oasst1` (0.056 against 0.030) and `ultrachat` (0.075 against 0.044), and outputs are as long as the targets (83, 220 and 295 words against 42, 57 and 101); but the free-run loop rate is higher (0.48, 0.75, 0.90 against 0.20, 0.28, 0.53), partly because longer text loops more, and on the tests that start from the true first tokens the loops are unchanged |
| (4) math is not hurt much | **fails on `orca_math` only**: its exposure fell from about 12 passes per run to 1.4. `gsm8k` CE +0.114 (within the 0.15 allowed), `math_l1_3` -0.016, `deepmind_math` -0.173 (better) |

**Verdict at the time:** not a clean win and not a loss, a trade made on purpose. The project lead chose `cb` on 2026-11-03 for its diverse mix and decided to treat it as ground truth for later stages unless something can be done to improve it.

**Open weaknesses that no data mix fixed:** loops when generating freely; digits lost in the pooling (0.478 to 0.325); extractive reading at chance; `orca_math` and worked-solution final answers near 0; copy-token CE worse for `cb` than for `cc` (4.02 against 3.32, indicative only because the long-target sets differ).

### How `cb` looks downstream (from the reasoning stage that follows this sequence)

On the reasoning stage's held-out text rows (12 sources), `cb` alone scores a macro reward of **0.067** and the first reasoning arm (trained from `cb`) **0.265** (difference +0.198, interval [0.18, 0.22]). Most of that gap is the answer format the reasoning stage trains (for example `cb` answers "High 6" to a multiple-choice question whose answer is a letter), not evidence about the reasoning module itself. The control that separates the two has been run: a decoder trained on the same rows with the same loss terms but without the reasoning module scores **0.263** (training effect against `cb`: +0.195, interval [0.18, 0.21]), and the arm with the module scores 0.264 (module minus control +0.001, interval [-0.014, +0.016]; the version with the guided VAE 0.271, +0.007 [-0.003, +0.018]). So on this measure the whole gain comes from what the stage trains, and the reasoning module adds nothing that the measurement could see.

---

## 8. Corrections made along the way

These matter for how far any earlier number in the project's logs can be trusted.

1. **The stage-1 validation set was contaminated by duplicate questions** (84.4% of `trivia_qa`): the first stage-1 "best epoch" and the in-training metrics rewarded memory. Fixed by evaluating on clean rows.
2. **"The head did not learn `logi_glue`"** (and later "its exact match is chance level") was wrong: on 400 clean rows first-token accuracy is 0.505 against a 0.383 baseline, a modest real signal.
3. **Stage-0 candidates trained on an incomplete pool.** 15 of 60 refine candidates (and 2 of 24 in round 1) loaded 102,899 rows instead of 120,899 (one sub-dataset failed to download); their scores are not comparable. The search harness now refuses a short load.
4. **The comparison of `cf` with `w1` was leaked.** The apparent "regressions" of `cf` on three small sources were `w1`'s memory: about 94% of those validation rows were in `w1`'s training rows (two dataset versions shuffle the same rows differently). The memory-retention check stood, `cf`'s gains are lower bounds, and a clean cross-dataset evaluation replaced the comparison.
5. **The first reading of `cc` against `cf` was leaked the other way** (`cf`'s weights were favoured on exactly the shared small sources); the clean cross-dataset evaluation showed `cc` level.
6. **`co` was a mistake.** Dropping the only large non-math long-form source made the mix more math-heavy; the project lead rejected it before it ran.
7. **`cnn_dailymail` was first described as "a third of `cc`'s training rows"**; that is its share of the dataset, not of an epoch (22%).
8. **An early claim that every `deepmind_math` row held an unknown token** came from reading raw byte literals and was wrong (6.9% of target tokens; 11.5% of rows).
9. **The two full-data runs (`f1`, `f4`) trained for hours with no checkpoint**, because a full quota made every save fail silently.

---

## 9. Caveats for anyone using these results

* **Single seeds and small evaluation sets.** One standard error of an accuracy at 200 rows is about 0.03; at 60 free-run rows about 0.065. Differences below about 0.02 in validation loss are epoch-to-epoch noise. The logs say when a comparison rests on 60 rows.
* **Thresholds were the team's own**, written before each result and applied as written.
* **Licences.** The stage-1 sources `logi_glue` and `minerva_math` have no usable licence, and `logi_glue` may include non-commercial parts; the paper has to say so.
* **`cb` is a deliberate trade**, not the best on every measure; `cc` stays as a comparison run and its weights are kept.
* **The tokenizer cannot change** without retraining the frozen text encoder, so numbers are split into pieces inconsistently and the escape layer is the only fix.

---

## Appendix: where the numbers come from

The project keeps its detailed logs in a `Logs/` folder next to this file. They are not needed to read this document; they are listed for anyone who wants to check a figure.

| Topic | File in `Logs/` |
|---|---|
| What each run was and showed (stage 0 in sections 2 to 3, stage 1 in 7 to 10, first stage 2 in 12 to 17, the wide stage 2 and the loss recipe in 19 to 26, `cc`, `co` and `cb` in 30 to 32) | `RUNS_CATALOG.md` |
| Every code change with its reason and verification (rounds 15 to 48 for this sequence) | `CHANGELOG_text_to_text.md`, `CHANGELOG_TextOutput.md`, `CHANGELOG_EncCombine.md`, `CHANGELOG_Logic.md` |
| The collapse diagnosis | `CHANGELOG_diagnose_state_collapse.md`, `CHANGELOG_diagnose_decoder.md` |
| Data sources, filters, licences and the mix iterations | `STAGE2_WIDE_DATASETS.md`, `LICENSE_AUDIT.md`, `CHANGELOG_check_wide_licenses.md`, `CHANGELOG_derive_wide_dataset.md` |
| The character layer, the replay, the tokenizer | `CHANGELOG_text_escape.md`, `CHANGELOG_t2t_replay.md`, `TOKENIZER_AUDIT.md` |
| Architecture and parameter counts | `MODEL_ARCHITECTURE.md`, `AUDIT_text_to_text_architecture.md` |
| Stage 0 | `CHANGELOG_screen_stage0.md`, `CHANGELOG_collapse_fix_harness.md` |
| Result files | `Logs/results/`: `eval_bal_vs_cc.json`, `diagnose_decoder_cb.json`, `eval_clean_cc.json`, `eval_cf.json`, `eval_clean_cross.json`, `eval_wide_ce.json` |
| What happened after `cb` | `CHANGELOG_ocr_to_text.md`, `CHANGELOG_reasoning_to_text.md`, `STAGE_GATES.md` |
