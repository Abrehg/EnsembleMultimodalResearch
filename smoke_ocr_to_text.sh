#!/bin/bash
#SBATCH --mail-type=end,fail
#SBATCH --job-name=smoke_ocr_to_text
#SBATCH --output=smoke_ocr_to_text_slurm-%j.out
#SBATCH --error=smoke_ocr_to_text_slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --qos=dcs-48hr

# Smoke test of the OCR stage on real inputs (smoke_ocr_to_text.py; CHANGELOG_ocr_to_text.md, Round 2): real DocVQA rows from the hub, the real
# text_to_text rows, the real frozen encoders and the real starting weights; checks the logic in a minute or two and writes nothing.
# Run it BEFORE `sbatch ocr_to_text.sh`.
#   sbatch smoke_ocr_to_text.sh                                  # starts from t2t_stage2_long_p1, replay 0.5
#   sbatch smoke_ocr_to_text.sh --n-docvqa 32 --replay 1.0       # arguments go to smoke_ocr_to_text.py
# The last line says ALL CHECKS OK, or FAILED: [...] with the failing checks marked [FAIL] above it. No tokens are used.
# >>> secrets (load_secrets.sh)
# Credentials, the job-notification address and the cluster paths come from secrets.env (untracked; copy secrets.env.example). Submit from the project folder.
. "${SLURM_SUBMIT_DIR:-$PWD}/load_secrets.sh" 2>/dev/null || true
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
# <<< secrets
cd "$PROJECT_DIR"
module purge; module load gcc
export http_proxy=http://proxy:8888
export https_proxy=http://proxy:8888
export HTTP_PROXY=http://proxy:8888
export HTTPS_PROXY=http://proxy:8888
export PATH="${CONDA_ENVS:?CONDA_ENVS is not set (copy secrets.env.example to secrets.env)}/mulEnv/bin:$PATH"
export OMP_NUM_THREADS=8
export HF_HUB_HTTP_TIMEOUT=300
export REQUESTS_TIMEOUT=300
echo "Python executable: $(which python)"
python -u smoke_ocr_to_text.py --device cuda "$@"
EXIT_CODE=$?
echo "smoke_ocr_to_text finished with exit code $EXIT_CODE"
exit $EXIT_CODE
