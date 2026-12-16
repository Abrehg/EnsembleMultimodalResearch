# The reasoning module with a readable, steerable chain of thought (arm `cot`, written 2026-12-07, before any result)

## The goal (the user, 2026-12-07)
One transformer block, trained once and reused in a loop, transforms a hidden reasoning state; **the transformations themselves do the reasoning**; each step's state is also **read out as text** by the text decoder, for compliance and observability; the readout is **not** fed back; and the trace can be **steered**: the model can be moved to think about particular things.

## What was wrong before (RUNS_CATALOG.md section 60)
The loop and the shared weights existed. The chosen arm halted after one step; no loss tied a step to a piece of reasoning; the depth-trained arms taught every step to say the final answer. Decoding a step gave an answer guess, never a thought.

## Design
1. **The loop.** The TRM block runs a fixed number of steps `K` (`R2T_COT_STEPS`, default 4) in training and evaluation, with the question's token features as context (as `trm3`). No halting head, so nothing can collapse to one step.
2. **Readout targets.** Steps 1 to K-1 are thought steps, step K is the answer step. The worked solution of a row is cut into K-1 chunks; the target of thought step k is the **headline** of chunk k: its first sentence, cut at a clause or word boundary to at most `R2T_COT_THOUGHT_TOKENS` (48) tokens; a cut headline carries no end-of-sentence token, so the decoder is never taught to stop mid-thought. When a solution has fewer chunks than thought steps the last headline repeats (nothing new to think). Rows without a worked solution (about one fifth) are trained on the answer only.
   *Why headlines:* whole chunks do not fit the decoder (three chunks of a numinamath or openmath2 solution fit in 96 tokens in only 20 to 31% of rows); a short statement of what the step is about is what an observer needs.
3. **Loss.** Answer cross-entropy from the last step's state (as every arm) + `R2T_COT_THOUGHT_COEF` (1.0) x the mean cross-entropy of the decoder writing headline k from the state after step k. The gradient reaches the block, so the state at step k has to *hold* the thought, and the later steps are computed from it. The deep supervision of `trm2`/`trm3` (every step says the answer) and the two whole-solution terms of the arms are **off** for this arm. Rows, start weights (`cb`), tuned hyper-parameters, the self-correction and scheduled RL terms are the arms'.
4. **Observability.** `cot_trace.trace()` returns the text of every thought step and the answer. The readout is a greedy decode of the state; it never enters the next step.
5. **Control, two ways.**
   - **Guide (trained):** a text can be given for any thought step; its frozen-encoder token features are appended to that step's cross-attention memory through a small projection of their own. In training, on `R2T_COT_GUIDE_PROB` (0.5) of the rows each thought step is guided by its own headline with probability 0.5, so the block learns to take a guide into its state. The answer step is never guided.
   - **Counter-guide (trained, added 2026-12-11):** a row's own headline can be written from the question alone, so a guide that always agrees with it can be ignored at no cost. On `R2T_COT_COUNTER_PROB` (0.5) of the rows a second pass of the block guides one thought step with a headline of **another** training row, and that step must write the injected headline (only that step is scored; the answer is not). This is the only supervision that makes the block depend on a guide.
   - **Nudge (untrained baseline):** at inference the state after a step is moved along the gradient that makes the decoder more likely to write a given text, and the loop continues from there.
6. **Stage gate `cot_readout`** (written by `eval_cot.py`); later phases built on this arm (`rl_text`) require it.
7. **Text-only RL on this arm.** The reward sees the answer only, which would let the thoughts drift into text that means nothing. Every RL iteration therefore also trains answer + thoughts (with guides) on rows that have worked solutions, weight `R2T_COT_RL_COEF` (1.0). `eval_cot.sh --after-rl` takes the readings again on the RL weights (no gate record).

## Readings, fixed before any result (thresholds are mine; the user may change them before the training job starts, not after)
Measured on validation rows that have a worked solution, unguided unless said.

| Reading | Passes when | In the gate |
|---|---|---|
| C1 the readout is about *this* problem | ROUGE-L of the decoded thought with the row's own headline minus with another row's headline (same source, same step) >= 0.05, 95% interval above 0 | yes |
| C2 the steps say different things | among consecutive thought steps whose targets differ, the decoded texts differ in at least half | yes |
| C3 accuracy is not given up | macro reward >= the decoder-only control `dec` minus 0.02 (same rows, same metric) | yes |
| C4 the trace can be steered | step 1 guided with another row's headline: the decoded thought is closer (ROUGE-L) to the injected text than to the row's own headline in at least half the rows | yes |
| C5 steering reaches the answer (causal use of the thought) | the share of rows whose answer changes under another row's guide exceeds the share under the row's own guide by at least 0.10 | no: reported |

C5 is deliberately outside the gate and is the number to watch for **compliance**: if the thought can be steered but the answer does not move, the block is reasoning around its own trace (every step can still look at the question), and the readout would describe something the answer does not depend on. The remedy then is a design change (limit what the answer step can see), not a longer run.

## What the readout can and cannot claim
It is a decode of the state the later steps are computed from, trained to resemble worked solutions. It can read fluently and still not be the reason for the answer; C5 and the nudge test are the evidence either way. The text decoder is one transformer layer that loops on long text and rarely gets worked math right: expect rough thoughts, especially with numbers.

## Plan to the end of cluster access (2026-12-31)
| When | Step | Who |
|---|---|---|
| 12-07 to 12-08 | build and CPU tests | Claude |
| 12-08 | GPU smoke + fit test (job 4964490): **failed**; causes in `RUNS_CATALOG.md` section 62 | done |
| 12-11 | counter-guides, guard, corrected fit test (Round 20 of the changelog) | Claude |
| 12-11 | `smoke_cot.sh` again (job 4971391): **passed** (`RUNS_CATALOG.md` section 63) | done |
| 12-13 | full arm (job 4971405): trained; the free-running thoughts are not readable (`RUNS_CATALOG.md` section 64) | done |
| next, on new hardware | on the trained weights, before any redesign: how well a guided step copies the given sentence, free decoding without repeats, then `eval_cot.sh` | |
| then | one redesign and retrain; text-only RL; the OCR path with this block | |
| **before 12-31** | **copy weights, results, logs and the data that cannot be rebuilt off the cluster** (in progress since 12-16; `RUNS_CATALOG.md` section 65) | |

**Found on 2026-12-16:** reading C1 (more overlap with the row's own headline than with another's) can pass on text nobody can read. A readability reading is needed before the gate means what it says; its threshold is the user's decision and has not been set.

## Commands, in order (each waits for the one before)
```bash
sbatch smoke_cot.sh                                   # continue only if the last line says ALL CHECKS OK
./reasoning_text_arms.sh cot                          # pre-flight
SUBMIT=1 ./reasoning_text_arms.sh cot                 # the arm
sbatch eval_cot.sh                                    # readings C1-C5 and the gate cot_readout
sbatch cot_trace.sh --question "..." --guide 1="..."  # read and steer it yourself
R2T_ARCH=cot sbatch smoke_rl_text.sh                  # needs the RL sets (all four) and the passed gate
R2T_ARCH=cot SUBMIT=1 ./reasoning_text_arms.sh rl_text
sbatch eval_cot.sh --after-rl                         # did the trace survive RL?
```
