#!/bin/bash
#SBATCH --mail-type=end,fail
#SBATCH --job-name=eval_ocr_docvqa
#SBATCH --output=eval_ocr_docvqa_slurm-%j.out
#SBATCH --error=eval_ocr_docvqa_slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --qos=dcs-48hr

# The DocVQA evaluation of the OCR stage's weights (eval_ocr_docvqa.py, CHANGELOG_ocr_to_text.md Round 9): does ocr2t read pages? Held-out DocVQA validation questions with a
# blank-page and a shuffled-page control, against the decoder the stage started from (cb) and against the last epoch; ANLS, exact match and the cross-entropy of the gold answer, and
# whether the unsaved modality embeddings matter. One GPU, no training, nothing written but Logs/results/eval_ocr_docvqa.json and this job's logs. Read-only on weights/ and scratch.
#
#   sbatch eval_ocr_docvqa.sh                              # 1,000 DocVQA questions + 100 of each other source (about 1 hour: 9 passes over about 1,400 rows)
#   sbatch eval_ocr_docvqa.sh --n-docvqa 2000              # a tighter interval (about 2 hours)
#   sbatch eval_ocr_docvqa.sh --models ocr2t_best --extra-embed-seeds ""     # only the main model, no embedding check (about 15 minutes)
# The OCR2T_* variables below are the ones of the OCR command that made the weights (they only resolve the validation folder and apply the stage-0 decoder configuration);
# override them from the environment if that command changes. No tokens or keys are used or stored here.

# --- User-configurable ---
# >>> secrets (load_secrets.sh)
# Credentials, the job-notification address and the cluster paths come from secrets.env (untracked; copy secrets.env.example). Submit from the project folder.
. "${SLURM_SUBMIT_DIR:-$PWD}/load_secrets.sh" 2>/dev/null || true
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
# <<< secrets
ENV_BIN="${ENV_BIN:-${CONDA_ENVS:?CONDA_ENVS is not set (copy secrets.env.example to secrets.env)}/mulEnv/bin}"

if [ ! -f "$PROJECT_DIR/eval_ocr_docvqa.py" ]; then
    echo "Error: $PROJECT_DIR/eval_ocr_docvqa.py does not exist."
    exit 1
fi

echo "Loading modules..."
if type module > /dev/null 2>&1; then
    module purge
    module load gcc
fi
export OMP_NUM_THREADS=4
export PATH="$ENV_BIN:$PATH"

export OCR2T_INIT_PREFIX="${OCR2T_INIT_PREFIX:-t2t_stage2_wide-bal_cb}"
export OCR2T_REPLAY_TAG="${OCR2T_REPLAY_TAG:-wide-bal}"
export OCR2T_DOCVQA_TRAIN="${OCR2T_DOCVQA_TRAIN:-1}"
export OCR2T_CORD="${OCR2T_CORD:-1}"
export OCR2T_RENDERED="${OCR2T_RENDERED:-2000}"

echo "Python executable: $(which python)"
cd "$PROJECT_DIR" || exit 1
echo "[eval_ocr_docvqa] OCR2T_INIT_PREFIX=$OCR2T_INIT_PREFIX OCR2T_DOCVQA_TRAIN=$OCR2T_DOCVQA_TRAIN OCR2T_CORD=$OCR2T_CORD OCR2T_RENDERED=$OCR2T_RENDERED args: $*"
python -u eval_ocr_docvqa.py "$@"
status=$?
echo "[eval_ocr_docvqa] exit status $status"
exit $status
