# Scripts removed, moved or re-wired on 2026-11-30 (repository tidy for GitHub)

Requested by the user: remove the tracked junk and most of the scripts in the project root that were used once and are redundant; organise the useful ones instead of leaving them in the root; remove `bench/`; and move the credentials and the notification address into a `secrets.env` that every launcher reads. This note is the map: what went, why, where the results are recorded, how to restore any of it, and where everything that moved is now. The full log of the pass is in `CLEANUP_LOG.md` (entries of 2026-11-30).

**Restore point.** `Logs/archive/pre_tidy_2026-11-30.tar.gz` (234 files, 1.9 MB) holds every source file, test, launcher and top-level document as it was just before the removals and moves, after the credentials had been taken out of the launchers (verified byte for byte; contains no credential and no address). To bring a file back: `tar -xzf Logs/archive/pre_tidy_2026-11-30.tar.gz -C <empty folder> <path>` and copy it from there. The folder is ignored by git.

## Removed (single-use scripts; their results are recorded in the changelogs and `RUNS_CATALOG.md`)

| Script | What it did | Recorded in |
|---|---|---|
| `chain_loss_ablation.sh` | Submitted the three loss-recipe trials of the text decoder's stage 2 | `CHANGELOG_text_to_text.md` Round 32; `RUNS_CATALOG.md` section 23 |
| `chain_ce_runs.sh` | Submitted the three runs with the corrected loss recipe (and the later cw / cf / ctm / cx runs) | Round 33; sections 24 and 25 |
| `chain_full_stage2.sh` | Submitted the whole full-data stage 2 as one dependency chain | Round 30 |
| `submit_stage2_variants.sh`, `compare_stage2_variants.py` | Submitted the stage-2 decoder variants and compared their logs | Round 24 |
| `adopt_encoder_run.sh` | Made the finished encoder chain the start of the image stages of the main encoder run | `CHANGELOG_enc_pre.md` Round 27 |
| `recover_encoder_chain.sh` | Put the encoder run directory back to its state after the 98,000-iteration checkpoint | Round 26 |
| `submit_encoder_chain.sh`, `enc_probe_gate.py` / `.sh` | Submitted the encoder follow-up as a dependency chain and judged its go / no-go | Round 21 |
| `test_sinkhorn_eps.sh` | The teacher-scale test for the DINO plateau | Round 10 |
| `move_weights_to_scratch.sh` | Moved model weights from `weights/` to scratch | `CHANGELOG_text_to_text.md` Round 31 |
| `analyze_reasoning_curriculum.py` | Data-versus-capacity analysis of the OCR and reasoning curriculum | `REASONING_CURRICULUM_ANALYSIS.md` |
| `audit_tokenizer.py` / `.sh` | Audit of the 32,000-piece tokenizer | `TOKENIZER_AUDIT.md` |
| `smoke_image_tune.py` / `.sh` | Smoke test of the five image tasks of the encoder pretraining | `CHANGELOG_enc_pre.md` Round 28 |

Removed with them, because their subject is gone (10 modules, 216 tests in the baseline run): `test_adopt_encoder_run`, `test_chain_ce_runs`, `test_chain_full_stage2`, `test_chain_loss_ablation`, `test_enc_probe_gate`, `test_move_weights`, `test_recover_encoder_chain`, `test_smoke_image_tune`, `test_stage2_variants`, `test_submit_encoder_chain`.

**`tools/mock_runs.py` lost the scenarios that only exercised the removed chains:** `stage2-wide`, `stage2-clean`, `stage2-core`, `stage2-bal`, `ablation`, `ce-runs`, `tm-screen`, `cf-continue` (587 lines and the dead helpers `wide_fake_datasets_code`, `CLEAN_WIDE_SOURCES`, `BAL_NEW_SOURCES`), and seven test methods of `test_mock_fit_helpers.py` that tested them. All other scenarios (`stage2`, `stage2-replay`, `stage2x`, `ocr`, `ocr-reasoning`, `image`, `reasoning*`, `stage-options`, `ckpt-guard*`, `fit*`, `stage1x*`) are unchanged. The text decoder `cb` was built with the removed scenarios' scripts and is fixed as the ground truth of the later stages; rebuilding it would start from the restore point.

## Moved

| Was | Is now |
|---|---|
| `test_*.py` (49 files kept) | `tests/` (run as `python -m unittest tests.test_<name>` from the project root; `tests/__init__.py` puts the project root, `tests/`, `tools/` and `training_scripts/` on `sys.path`) |
| `diagnose_decoder.py` / `.sh`, `eval_clean_val.py` / `.sh`, `mock_runs.py` / `.sh`, `probe_domain.py` / `.sh`, `probe_linear.py` / `.sh`, `block_toy_tasks.py`, `build_wide_dataset.sh`, `derive_wide_dataset.py`, `check_wide_licenses.py` | `tools/` (commands: `sbatch tools/diagnose_decoder.sh`, `python tools/block_toy_tasks.py`, ...; see `tools/README.md`) |
| `bench/` | deleted (see below) |

Everything the next jobs import stayed where it was (`reasoning_to_text.py`, `r2t_data.py`, `ocr_read_pretrain.py`, `ocr_to_text.py`, `image_to_text.py`, `img2t_data.py`, `stage_gates.py`, `dist_utils.py`, `t2t_replay.py`, `text_escape.py`, `enc_pre.py`, the launchers and the smoke and evaluation scripts), because jobs queued on 2026-11-30 import them by flat name. Documents written before this date (changelogs, `RUNS_CATALOG.md`) name the moved scripts by their old root path.

## Re-wired: credentials and the notification address
`secrets.env` (untracked, mode 600; ignored by `.gitignore`) now holds `HF_TOKEN`, `WANDB_API_KEY` and `MAIL_USER`; `secrets.env.example` is the tracked template; `load_secrets.sh` is sourced by the launchers. The 8 launchers that held `HF_TOKEN=` / `WANDB_API_KEY=` lines, and the three data builders and `reasoning_text_arms.sh`, now source it; the 29 `#SBATCH --mail-user=` lines were removed (a `#SBATCH` line cannot read a variable), and `load_secrets.sh` defines an `sbatch` wrapper that adds `--mail-user="$MAIL_USER"` in any shell that sourced it. Launchers that had the placeholder `"_"` (`image_to_text.sh`, `ocr_to_text.sh`, `training_scripts/text_to_text.sh`, `training_scripts/dim_tune.sh`, `training_scripts/test_datasets.sh`) keep `"_"` when there is no `secrets.env`, but with it they now receive the real values: **`ocr_to_text.sh`, `image_to_text.sh` and `training_scripts/text_to_text.sh` now log to Weights & Biases and log in to the Hub, which they did not before.** The migration was checked by hash (the loader reproduces the original three values exactly), by a search of the whole tree and of every git commit for the real values (none outside `secrets.env`; the address appears in two earlier commits as `#SBATCH --mail-user` lines), and by `tests/test_secrets_wiring.py`.

## `bench/` (deleted at the user's request)
7 files, 1.95 GB, catalogued before removal: `t2t_stage1_{combine,expert_registry,router,text_output}_best_epoch_0018_batch_0010944_valLoss1.0594.pt` (the leak-era stage-1 decoder weights, "not comparable", `CLEANUP_LOG.md`), `t2t_stage1_combine_latest_epoch_0001_batch_0007992.pt.tmp156204` (an aborted write), and `vision_ssl_pretrain_{encoder,wrapper}_latest_epoch_0000_batch_0092000.pt` (the pre-normalised-head vision checkpoint). Replacements present in `weights/`: `t2t_stage1_long_*` (8 files), `vision_ssl_pretrain_encoder`, `vision_gram_anchor_encoder`, `vision_hires_adapt_encoder`, `t2t_stage2_wide-bal_cb_*` (9 files). No code, launcher or document referred to the folder by path. Not archived (superseded and not reproducible-critical).

## Verification and what was found on the way
Before and after: the full suite, one process per module (59 modules, 1456 tests before; 50 modules, 1245 after). Every surviving module kept its count and result except `test_mock_fit_helpers` (52 to 46). One module failed in both runs, `test_stage_ckpt_guards`, because of a stale assertion of mine (`CHANGELOG_reasoning_to_text.md` Round 18); it is fixed and the module is green. The apply step changed only paths that still equalled the snapshot (0 conflicts) and every path was compared byte for byte afterwards. Also found: the `--gate-only` defect (`CHANGELOG_ocr_to_text.md` Round 22).
