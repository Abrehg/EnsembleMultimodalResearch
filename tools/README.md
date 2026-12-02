# tools/

Occasional diagnostics, evaluations and data builders. They are not part of the stage-by-stage pipeline in the project root, so they live here. Run them from the project root (the launchers change into the project folder themselves); each Python tool puts the project root on `sys.path` before importing the stage modules.

| Tool | What it does | Typical use |
|------|--------------|-------------|
| `diagnose_decoder.py` / `.sh` | Is the looping of the text decoder caused by a state that does not carry the question, or by the decoder? Probes saved checkpoints. | `sbatch tools/diagnose_decoder.sh` |
| `eval_clean_val.py` / `.sh` | Evaluates text-to-text checkpoints on validation rows whose question never occurs in the training rows. | `sbatch tools/eval_clean_val.sh` |
| `mock_runs.py` / `.sh` | Mock runs of the training stages: the real entry points on a handful of rows, to find bugs before a real submission. | `sbatch tools/mock_runs.sh ocr --prefix <weights prefix>` |
| `probe_linear.py` / `.sh`, `probe_domain.py` / `.sh` | CIFAR-10 kNN and linear probes of the vision encoders, and a domain probe (charts, geometry, science diagrams). | `sbatch tools/probe_linear.sh` |
| `block_toy_tasks.py` | Capability tests of the reasoning block on its own (pointer chasing with and without context, depth scaling). See `Logs/REASONING_BLOCK_API.md`. | `python tools/block_toy_tasks.py` |
| `build_wide_dataset.sh`, `derive_wide_dataset.py`, `check_wide_licenses.py` | Build and licence-audit the stage-2 text datasets the decoder was trained on. | `ARM=bal sbatch tools/build_wide_dataset.sh` |

Scripts that were run once for a finished experiment (the stage-2 run chains, the encoder-chain recovery scripts and similar) were removed on 2026-11-30; `Logs/REMOVED_SCRIPTS_2026-11-30.md` lists them, what each did and how to restore them.
