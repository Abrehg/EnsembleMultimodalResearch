#!/bin/bash
#SBATCH --mail-type=end,fail
#SBATCH --job-name=mock_runs
#SBATCH --output=mock_runs_slurm-%j.out
#SBATCH --error=mock_runs_slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --qos=dcs-48hr

# Mock runs of the training stages on one compute node, in the training environment (CHANGELOG_text_to_text.md Round 25).
# The first cluster mock runs were started with the login node's `python`, the base miniconda, which has no torch ("No module named 'torch'").
# This launcher puts the training environment on PATH the way training_scripts/text_to_text.sh does, then runs tools/mock_runs.py with the arguments given:
#
#   sbatch tools/mock_runs.sh stage2 --from-csv $CLUSTER_SCRATCH/text_to_text_data --device auto
#   sbatch tools/mock_runs.sh stage2-replay --from-csv $CLUSTER_SCRATCH/text_to_text_data --device auto
#   sbatch tools/mock_runs.sh stage2x --from-csv $CLUSTER_SCRATCH/text_to_text_data --prefix t2t_stage2_long_p1 --device auto
#   sbatch tools/mock_runs.sh stage1x-2rank --from-csv $CLUSTER_SCRATCH/text_to_text_data
#   sbatch tools/mock_runs.sh ocr --from-csv $CLUSTER_SCRATCH/text_to_text_data --prefix t2t_stage2_long_p1 --device auto
#   sbatch tools/mock_runs.sh ocr-reasoning --prefix t2t_stage2_long_p1 --device auto
#   sbatch tools/mock_runs.sh fit --from-csv $CLUSTER_SCRATCH/text_to_text_data --prefix t2t_stage1_long --device auto   # Round 35: does the OCR stage, then trm_text, trm_ocr and vae_text,
#                                         # FIT a handful of rows (validation = training), and how much of the starting decoder's cross-entropy on real text rows is lost at each stage
#   sbatch --time=04:00:00 tools/mock_runs.sh stage-options --from-csv $CLUSTER_SCRATCH/text_to_text_data --prefix t2t_stage2_wide-full_cf --device auto --fit-lr 1e-4 --fit-epochs 6 --fit-ocr-epochs 12
#                                         # Round 38: the OCR stage and the reasoning phases with the Round 4 / 5 options (escape marker adopted, wide-full text replay, worked solutions as decoder
#                                         # targets, decoder rate x0.1, KoLeo) against a control, from the same weights, then the forgetting probe on real long text (two arms: allow 4 h)
#   sbatch --time=04:00:00 tools/mock_runs.sh stage-options --from-csv $CLUSTER_SCRATCH/text_to_text_data --prefix t2t_stage2_wide-clean_cc --replay-tag wide-clean --device auto --fit-lr 1e-4 --fit-epochs 6 --fit-ocr-epochs 12
#                                         # Round 41: the same from the license-clean run cc, replaying the wide-clean text rows (--replay-tag defaults to wide-full, cf's dataset)
#   sbatch --time=04:00:00 tools/mock_runs.sh stage-options --from-csv $CLUSTER_SCRATCH/text_to_text_data --prefix t2t_stage2_wide-clean_cc --replay-tag wide-clean --device auto --fit-lr 1e-4 --fit-epochs 6 --fit-ocr-epochs 12 --workdir $CLUSTER_SCRATCH/mock_runs/stage-options-cc
#                                         # Round 42: the same, with its work folder kept on scratch (--workdir): if the job is killed by its time limit, submit the SAME command again and it continues
#                                         # where it stopped (a finished stage is recognised and skipped quickly); the start weights are also looked up in scratch/weights when weights/ lacks them
#   From cc (Round 42; --workdir keeps the folder on scratch so a job killed by its time limit continues when the SAME command is submitted again; one folder per scenario):
#   sbatch --time=02:00:00 tools/mock_runs.sh ocr --from-csv $CLUSTER_SCRATCH/text_to_text_data --prefix t2t_stage2_wide-clean_cc --replay-tag wide-clean --device auto --workdir $CLUSTER_SCRATCH/mock_runs/ocr-cc
#   sbatch --time=04:00:00 tools/mock_runs.sh ocr-reasoning --from-csv $CLUSTER_SCRATCH/text_to_text_data --prefix t2t_stage2_wide-clean_cc --replay-tag wide-clean --device auto --workdir $CLUSTER_SCRATCH/mock_runs/ocr-reasoning-cc
#   sbatch --time=06:00:00 tools/mock_runs.sh reasoning-chain --from-csv $CLUSTER_SCRATCH/text_to_text_data --prefix t2t_stage2_wide-clean_cc --replay-tag wide-clean --selector fixed --device auto --workdir $CLUSTER_SCRATCH/mock_runs/reasoning-chain-cc
#   sbatch --time=04:00:00 tools/mock_runs.sh fit --from-csv $CLUSTER_SCRATCH/text_to_text_data --prefix t2t_stage2_wide-clean_cc --device auto --fit-lr 1e-4 --workdir $CLUSTER_SCRATCH/mock_runs/fit-cc
#   From cb (Round 45, 2026-11-03; cb is the decoder of the later stages; a separate --workdir per scenario so cc's mock folders are not resumed):
#   sbatch --time=02:00:00 tools/mock_runs.sh ocr --from-csv $CLUSTER_SCRATCH/text_to_text_data --prefix t2t_stage2_wide-bal_cb --replay-tag wide-bal --device auto --workdir $CLUSTER_SCRATCH/mock_runs/ocr-cb
#   sbatch --time=04:00:00 tools/mock_runs.sh ocr-reasoning --from-csv $CLUSTER_SCRATCH/text_to_text_data --prefix t2t_stage2_wide-bal_cb --replay-tag wide-bal --device auto --workdir $CLUSTER_SCRATCH/mock_runs/ocr-reasoning-cb
#   sbatch --time=06:00:00 tools/mock_runs.sh reasoning-chain --from-csv $CLUSTER_SCRATCH/text_to_text_data --prefix t2t_stage2_wide-bal_cb --replay-tag wide-bal --selector fixed --device auto --workdir $CLUSTER_SCRATCH/mock_runs/reasoning-chain-cb
#   sbatch --time=04:00:00 tools/mock_runs.sh stage-options --from-csv $CLUSTER_SCRATCH/text_to_text_data --prefix t2t_stage2_wide-bal_cb --replay-tag wide-bal --device auto --fit-lr 1e-4 --fit-epochs 6 --fit-ocr-epochs 12 --workdir $CLUSTER_SCRATCH/mock_runs/stage-options-cb   # (Round 46) the only mock that runs the OCR stage with and without the KoLeo term and prints the pooled-state cosine of each; never run on the cluster before
#   sbatch --time=02:00:00 tools/mock_runs.sh ocr --from-csv $CLUSTER_SCRATCH/text_to_text_data --prefix t2t_stage2_wide-bal_cb --replay-tag wide-bal --device auto --ocr-data-options docvqa-train,cord,rendered --workdir $CLUSTER_SCRATCH/mock_runs/ocr-data-cb   # (Round 48) the OCR stage with the extended data options of ocr_to_text.sh (Round 6), on a dataset the real builder makes from fixture shards
#   From the OCR weights or cb (CHANGELOG_image_to_text.md Round 2, 2026-11-10): the image stage as handed over, with IMG2T_SOURCES (the seven sources), IMG2T_CAP and IMG2T_INIT_PREFIX set,
#   the extended dataset built by the real builders from fake Hub shards (no network), then tune and train; --prefix is the IMG2T_INIT_PREFIX of the real command (ocr2t once the OCR stage is done):
#   sbatch --time=02:00:00 tools/mock_runs.sh image --prefix t2t_stage2_wide-bal_cb --device auto --workdir $CLUSTER_SCRATCH/mock_runs/image_cb
#   sbatch --time=02:00:00 tools/mock_runs.sh image --prefix ocr2t --device auto --workdir $CLUSTER_SCRATCH/mock_runs/image_ocr2t
#   From the OCR weights or cb (CHANGELOG_reasoning_to_text.md Round 7): the five reasoning phases with the v2 mixes, in order, as the handed commands run them (R2T_MIX=v2, full-size
#   images, the cadence variables, the Round 5 options); fake Hub files, the image stage's store from fake shards with real image sizes; --prefix is R2T_INIT_PREFIX of the first phase:
#   sbatch --time=06:00:00 tools/mock_runs.sh reasoning-v2 --from-csv $CLUSTER_SCRATCH/text_to_text_data --prefix ocr2t --replay-tag wide-bal --selector fixed --device auto --workdir $CLUSTER_SCRATCH/mock_runs/reasoning_v2
#   sbatch tools/mock_runs.sh reasoning --real-loaders
#   sbatch tools/mock_runs.sh reasoning-chain --selector fixed
#
# The scenarios are separate jobs on purpose (`all` can pass the 2 h limit). --from-csv samples real rows of the run "long" (train_long.csv / val_long.csv); without --synthesize the real stage-1 weights are linked,
# never modified. Nothing in weights/, the progress files or the scratch data is written (the run ends by checking that). `python tools/mock_runs.py
# --help` lists every option. The exit status is 1 if any check failed. No tokens are used (the runs pass a placeholder).

# >>> secrets (load_secrets.sh)
# Credentials, the job-notification address and the cluster paths come from secrets.env (untracked; copy secrets.env.example). Submit from the project folder.
. "${SLURM_SUBMIT_DIR:-$PWD}/load_secrets.sh" 2>/dev/null || true
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
# <<< secrets
ENV_BIN="${CONDA_ENVS:?CONDA_ENVS is not set (copy secrets.env.example to secrets.env)}/mulEnv/bin"

if [ "$#" -lt 1 ]; then
    echo "Usage: sbatch $0 <scenario> [options]   (scenarios: stage2x ocr ocr-reasoning image reasoning-v2 reasoning reasoning-2rank reasoning-chain stage2 stage2-replay ckpt-guard stage-options fit fit-ocr fit-reasoning stage1x stage1x-2rank all)"
    exit 2
fi
if [ ! -x "$ENV_BIN/python" ]; then
    echo "Error: training environment not found at $ENV_BIN"
    exit 2
fi

module purge
module load gcc
export http_proxy=http://proxy:8888
export https_proxy=http://proxy:8888
export HTTP_PROXY=http://proxy:8888
export HTTPS_PROXY=http://proxy:8888
export OMP_NUM_THREADS=4
export PATH="$ENV_BIN:$PATH"
export HF_HUB_HTTP_TIMEOUT=300
export REQUESTS_TIMEOUT=300

cd "$PROJECT_DIR" || { echo "Error: cannot cd to $PROJECT_DIR"; exit 2; }
echo "Python executable: $(which python)"
python -u tools/mock_runs.py --python "$ENV_BIN/python" "$@"      # a --python given by the caller comes later and wins
EXIT_CODE=$?
echo "mock_runs finished with exit code $EXIT_CODE"
exit $EXIT_CODE
