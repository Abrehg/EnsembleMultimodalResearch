#!/bin/bash
#SBATCH --mail-type=end,fail
#SBATCH --job-name=eval_clean_val
#SBATCH --output=eval_clean_val_slurm-%j.out
#SBATCH --error=eval_clean_val_slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --qos=dcs-48hr

# Clean-validation evaluation of the stage-0 winner and the stage-1 checkpoints (tools/eval_clean_val.py; CHANGELOG_text_to_text.md, Round 21).
# Evaluates on validation rows whose question never occurs in the training rows ("clean") and, separately, on the ones that do ("seen").
# No training; one GPU; about an hour. Nothing is written except eval_clean_val_results.json (a few KB) and the slurm logs.
#
#   sbatch tools/eval_clean_val.sh                      # stage-0 winner, stage-1 best (epoch 15) and stage-1 latest (epoch 49)
#   sbatch tools/eval_clean_val.sh --ckpt a=t2t_stage0 --ckpt b=t2t_stage1:best --n-per-source 400       # your own selection
#
# Free-run measures and the wider stage 2 (CHANGELOG_text_to_text.md, Round 28): --free-run N also generates for N clean rows per source. Evaluate a
# variant with the environment it was trained with, and give each job its own result file:
#   EVAL_OUT=eval_wide_w1.json T2T_RUN_TAG=wide T2T_DECODER_LAYERS=1 sbatch tools/eval_clean_val.sh --ckpt p1=t2t_stage2_long_p1:best --ckpt w1=t2t_stage2_wide_w1:best \
#       --n-per-source 200 --free-run 60
#   (p1 was trained without the text layer: the script says so and its scores are for the other character space; run the same command with
#    T2T_RUN_TAG=wide-raw for the like-for-like baseline of p1 on the same rows without the layer.)
# Read the [eval] lines at the end. No tokens are used or stored here.

# >>> secrets (load_secrets.sh)
# Credentials, the job-notification address and the cluster paths come from secrets.env (untracked; copy secrets.env.example). Submit from the project folder.
. "${SLURM_SUBMIT_DIR:-$PWD}/load_secrets.sh" 2>/dev/null || true
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
# <<< secrets
set -u
cd "$PROJECT_DIR"
module purge; module load gcc
export PATH="${CONDA_ENVS:?CONDA_ENVS is not set (copy secrets.env.example to secrets.env)}/mulEnv/bin:$PATH"
export OMP_NUM_THREADS=8
export CUBLAS_WORKSPACE_CONFIG=:4096:8
echo "Python executable: $(which python)"

for f in tools/eval_clean_val.py training_scripts/text_to_text.py stage0_winner.json; do
    [ -f "$f" ] || { echo "MISSING: $f"; exit 1; }
done
ls weights/t2t_stage0_*_best_*.pt >/dev/null 2>&1 || { echo "MISSING: weights/t2t_stage0_*_best_*.pt"; exit 1; }
ls weights/t2t_stage1_*_best_*.pt >/dev/null 2>&1 || { echo "MISSING: weights/t2t_stage1_*_best_*.pt"; exit 1; }

if [ "$#" -gt 0 ]; then
    python -u tools/eval_clean_val.py "$@" --out "${EVAL_OUT:-eval_clean_val_results.json}"
else
    python -u tools/eval_clean_val.py --ckpt stage0=t2t_stage0 --ckpt stage1_best=t2t_stage1:best --ckpt stage1_latest=t2t_stage1:latest \
        --n-per-source 800 --out "${EVAL_OUT:-eval_clean_val_results.json}"
fi
RC=$?
echo "eval_clean_val exited with code $RC"
exit $RC
