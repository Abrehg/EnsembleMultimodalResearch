# Ensemble Multimodal Research

A research codebase for a modular multimodal model: frozen encoders (text, vision, document-page OCR) feed one shared latent state, a router picks an expert, and the experts write the output. The central question of the project is whether **one reusable reasoning block** (a recurrent-depth transformer in the form of TRM) can be dropped into that state and raise accuracy across applications. The code trains the model stage by stage, with an acceptance test ("gate") between stages, and the repository also holds the evaluation, analysis and bookkeeping that go with each stage.

*Status as of 2026-12-16. Everything below the progress table is written to be checked against the logs in [`Logs/`](Logs/).*

## Progress

```
Pipeline  [████░░░░░░]  4 of 10 stages done · 3 in progress · 3 not started
```

| # | Stage | Status | Where it stands |
|---|-------|--------|-----------------|
| 1 | Text encoder pretraining | Done | Frozen from here on. |
| 2 | Vision encoder pretraining | Done | Frozen from here on; its page-versus-blank sensitivity probe is not run yet. |
| 3 | Text decoder (text-to-text, three stages) | Done | Decoder `cb` chosen as the base for every later stage (validation loss 3.7737). |
| 4 | Reasoning block, text-only arms | In progress | The accuracy arms are trained and evaluated: none beats the decoder-only control. None of them produces a readable chain of thought, which is what the module is for, so a new arm (`cot`) is built. It passed its GPU fit test and was trained in full on 2026-12-13, but its free-running thoughts are repetition loops that cannot be read, so the goal is not met yet. |
| 5 | OCR encoder pretraining | Done | Gate passed on 2026-12-08, judged by the page-level read-out (character error rate 0.26, limit 0.30; the learned reader reads at 0.55). |
| 6 | OCR-to-text stage | In progress | The one-epoch pilot is trained. The page lowers the answer loss only slightly (0.1 to 0.2 nats against a white page), and the stage's own evaluation has not been run. |
| 7 | Reasoning with OCR (`ocr_reason`) | Not started | Waits for stage 6. |
| 8 | Text-only reinforcement learning (`rl_text`) | In progress | Code and CPU tests are done, it does not need OCR, and its four training sets are built. It will run on the `cot` block once that arm passes its gate. |
| 9 | Image stages (image-to-text, image reasoning) | Built, not run | Opt-in code paths exist and are tested locally only. |
| 10 | Image RL and the smaller student model | Not started | Follows the image stages. |

**Target:** the reasoning block with a readable, steerable trace, and text-only RL on it. Access to the cluster used so far ends on 2026-12-31, so the work moves to other hardware.

### Findings so far

- **Text decoder.** The final decoder writes answers of the right form and is stable under training, but it is not a standalone answerer: free-running generation on long targets loops, and final-answer accuracy on worked math is close to zero. These limits were not moved by decoder depth, text volume, the loss recipe or the data mix. Details: [`TEXT_TO_TEXT_SUMMARY.md`](TEXT_TO_TEXT_SUMMARY.md).
- **Reasoning block, so far a null result on text.** Against a decoder-only control trained on the same rows, TRM scores 0.266 versus 0.264 macro reward (difference +0.002, 95% interval [-0.014, +0.017]); the large gain over the stage-1 decoder is the stage's training, not the block. A diagnosis found that the adaptive-halting loop stopped after its first step, so the recursion was never used; a fixed-depth, deeply supervised arm and a depth-8 confirmation did not beat the control either. Tests of the block on its own show the mechanism works (pointer chasing with context 1.000 versus 0.314 without, and extra steps at test time help). Giving the block the question's token features as context did not change this (0.265 versus 0.264). Details: [`Logs/RUNS_CATALOG.md`](Logs/RUNS_CATALOG.md), [`Logs/CHANGELOG_reasoning_to_text.md`](Logs/CHANGELOG_reasoning_to_text.md).
- **Chain of thought.** The goal is one block reused in a loop whose every step can be read as text and steered. A decode of the trained arms shows they do not do that: the chosen arm stops after one step, and the deeper arms say the answer at every step. The `cot` arm trains each step to write what that step of a worked solution is about, can take a guide text at any thought step, and is judged by readings fixed in advance, including whether steering a thought changes the answer. In small local fit tests the thoughts are learned and a steering sentence seen in training is obeyed; copying a sentence never seen, and the effect of a thought on the answer, are not shown. In the first full run, giving step 1 another row's sentence moved it closer to that sentence than to its own in 0.89 of 64 validation rows, and the answer loss stayed about level with the decoder-only control (2.187 against 2.179), but the free-running thoughts are not readable; the cause is not established. One of the fixed readings is too weak: unreadable text can pass it. Details: [`Logs/REASONING_COT_DESIGN.md`](Logs/REASONING_COT_DESIGN.md).
- **OCR encoder.** Per-patch character recognition is accurate (F1 about 0.98) and the characters of a page can be read from the encoder's output in order (error rate 0.26). A small learned reader on the same output does worse (0.55). Details: [`Logs/CHANGELOG_ocr_to_text.md`](Logs/CHANGELOG_ocr_to_text.md).

## The model

```
text ------> TextEncoder    --+
image/video > VisionEncoder --+--> EncodingCombination --> RoutingLogic --> expert --> output
page image -> OCREncoder    --+     (10-layer hybrid        (state + route   (eos | text_output | reasoning |
                                    linear-attention         vector)          local_mem | internet_search)
                                    encoder + attention
                                    pooling, 4-128 cells)
```

- One latent state of up to 128 cells at width 1024; every expert reads and writes that state.
- The text-only model has 267 M parameters (about 241 M trained); the full model with vision, memory and all experts has 489 M. The OCR encoder (145 M) is trained separately.
- The reasoning expert is a small TRM-style block that can run several recursive steps over the state (and, optionally, over token-level context). Its use as a standalone component is documented in [`Logs/REASONING_BLOCK_API.md`](Logs/REASONING_BLOCK_API.md).

Full description with parameter counts: [`Logs/MODEL_ARCHITECTURE.md`](Logs/MODEL_ARCHITECTURE.md).

## Training pipeline and gates

Each stage starts from the weights of the one before and may start only if the previous stage's gate has passed. A gate is a recorded test with a control that must fail when the property is absent (for example, a white page instead of the real page). Thresholds are fixed before a result is seen. The gate table and the rules are in [`Logs/STAGE_GATES.md`](Logs/STAGE_GATES.md); the implementation is [`stage_gates.py`](stage_gates.py).

```
text encoder, vision encoder  ->  text decoder  ->  reasoning (text arms)  ->  text-only RL
                                        \
                            OCR encoder -> OCR stage -> reasoning with OCR      image stages -> image RL -> student model
```

## Repository layout

The project root holds what you run stage by stage; occasional tools and the unit tests have their own folders.

| Path | What it holds |
|------|---------------|
| `models/` | The model: encoders (`models/Encoders/`), experts (`models/Experts/`), routing logic, the overall model and weight I/O. |
| `enc_pre.py` / `.sh` | Encoder pretraining (text and vision). |
| `ocr_read_pretrain.py`, `ocr_to_text.py` (+ `.sh`) | OCR encoder pretraining and the OCR-to-text stage; `ocr_prepare_data.sh` builds its data. |
| `reasoning_to_text.py` (+ `.sh`), `r2t_data.py` | Reasoning stages (text arms, depth-trained arms, OCR reasoning, text-only RL) and their data layer; `reasoning_text_arms.sh` submits the arms, `reasoning_prepare_data.sh` builds the data. |
| `image_to_text.py` (+ `.sh`), `img2t_data.py` | Image stage and its data layer; `image_prepare_data.sh` builds its data. |
| `eval_reasoning_text.py`, `eval_cot.py`, `eval_ocr_docvqa.py`, `analyze_reasoning_module.py` (+ `.sh`) | Evaluation and analysis of the stages. |
| `cot_trace.py` (+ `.sh`) | Read the chain of thought of the reasoning block, and steer it. |
| `smoke_*.py` (+ `.sh`) | Short smoke tests that run what a job's first minutes do, before a long job is submitted. |
| `stage_gates.py`, `reasoning_preflight.py`, `dist_utils.py`, `t2t_replay.py`, `text_escape.py`, `render_tatdqa_pages.py` | Gate enforcement, pre-flight checks and shared helpers. |
| `training_scripts/` | The text-to-text stages and the dimension and stage-0 tuning scripts. |
| `tools/` | Occasional diagnostics, probes, mock runs and the stage-2 dataset builders ([`tools/README.md`](tools/README.md)). |
| `tests/` | Unit tests (standard `unittest`; no GPU needed). |
| `load_secrets.sh`, `secrets.env.example` | How the launchers get credentials (see below). |
| `Logs/` | Documentation: per-module changelogs, the runs catalog, architecture notes, licence and tokenizer audits, gate records. |

## Getting started

```bash
pip install -r requirements.txt                                  # Python 3.9+, a CUDA GPU for training
python -m unittest tests.test_trm_recursion tests.test_r2t_data  # a few CPU unit tests
python -m unittest discover -s tests -t .                        # all of them (long)
```

Stages are run through their launchers on a SLURM cluster, for example `sbatch smoke_rl_text.sh` or `./reasoning_text_arms.sh trm3`; read the header of a launcher before using it, since paths and partition settings are site-specific.

**Credentials and cluster paths.** Copy `secrets.env.example` to `secrets.env` (untracked, listed in `.gitignore`) and fill in `HF_TOKEN` (Hugging Face), `WANDB_API_KEY` (Weights & Biases), `MAIL_USER` (address for job notifications) and the three folders of your cluster account: `PROJECT_DIR` (this repository), `CONDA_ENVS` (the folder holding the training environment) and `CLUSTER_SCRATCH` (scratch space for datasets and caches). The launchers load the file through `load_secrets.sh`, so **submit jobs from the project folder**; no launcher or script holds a credential or a cluster path, and two tests (`tests/test_secrets_wiring.py`, `tests/test_cluster_paths.py`) keep it that way. A launcher that needs `CONDA_ENVS` or `CLUSTER_SCRATCH` stops with a message if it is missing. `#SBATCH` lines cannot read variables, so notification mail is added by a small `sbatch` wrapper that `load_secrets.sh` defines: put `. /path/to/load_secrets.sh` in your shell profile to get it for jobs you submit by hand (or pass `--mail-user` yourself). Never commit, copy or paste `secrets.env`.

## Documentation

All design notes and run records are in [`Logs/`](Logs/). Good starting points:

- [`TEXT_TO_TEXT_SUMMARY.md`](TEXT_TO_TEXT_SUMMARY.md): a self-contained account of the text decoder.
- [`Logs/RUNS_CATALOG.md`](Logs/RUNS_CATALOG.md): what every run showed, in order.
- [`Logs/STAGE_GATES.md`](Logs/STAGE_GATES.md): the acceptance tests between stages.
- [`Logs/MODEL_ARCHITECTURE.md`](Logs/MODEL_ARCHITECTURE.md) and [`Logs/REASONING_BLOCK_API.md`](Logs/REASONING_BLOCK_API.md).
- `Logs/CHANGELOG_<module>.md`: one history per module.

## Data and licences

Datasets are audited one by one before use; the audit is in [`Logs/LICENSE_AUDIT.md`](Logs/LICENSE_AUDIT.md), and the text-stage data builders enforce a licence gate. Some gated datasets need their terms accepted on the Hugging Face Hub with the account whose token is used.

## License

Code: MIT, see [`LICENSE`](LICENSE). Datasets and pretrained components keep their own licences.
