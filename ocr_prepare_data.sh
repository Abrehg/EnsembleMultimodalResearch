#!/bin/bash
#SBATCH --mail-type=end,fail
#SBATCH --job-name=ocr_prepare_data
#SBATCH --output=ocr_prepare_data_slurm-%j.out
#SBATCH --error=ocr_prepare_data_slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --qos=dcs-48hr

# The data build of the OCR stage's extended data options (CHANGELOG_ocr_to_text.md Rounds 6 to 8) as a SLURM job, so that a login node cannot kill it
# (the first full build, started with nohup on the login node, stopped after 6 of 12 DocVQA train shards with nothing in its log). It only prepares data:
# it runs `ocr_to_text.py --prepare_data_only`, which downloads the shards, streams them into arrow in ocr_to_text_data/ext_<options>/ and writes DONE.json.
# The GPU is requested only because the partition's QOS needs one (build_wide_dataset.sh does the same); it is not used.
#
# The options are read from the environment, exactly as for ocr_to_text.sh, and must be the same ones the stage is run with (the folder name and the progress
# record carry them). From cb, with everything on:
#   OCR2T_REPLAY_TAG=wide-bal OCR2T_DOCVQA_TRAIN=1 OCR2T_CORD=1 OCR2T_RENDERED=2000 sbatch ocr_prepare_data.sh
# A quick check of the whole path on one shard of each split (a folder of its own; minutes):
#   OCR2T_REPLAY_TAG=wide-bal OCR2T_DOCVQA_TRAIN=1 OCR2T_CORD=1 OCR2T_RENDERED=2000 OCR2T_DATA_MAX_SHARDS=1 sbatch --time=01:00:00 ocr_prepare_data.sh
# Resubmit the same command if it stops: finished downloads are kept in ocr_to_text_data/hf_cache, and a finished build is skipped. Needs about 30 GB on scratch when
# done and up to about 70 GB while building (the arrow data is written twice at the end), plus about 14 GB of downloaded shards in hf_cache.
# No tokens or keys are used or stored here.

# --- User-configurable ---
# >>> secrets (load_secrets.sh)
# Credentials, the job-notification address and the cluster paths come from secrets.env (untracked; copy secrets.env.example). Submit from the project folder.
. "${SLURM_SUBMIT_DIR:-$PWD}/load_secrets.sh" 2>/dev/null || true
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
# <<< secrets
ENV_BIN="${ENV_BIN:-${CONDA_ENVS:?CONDA_ENVS is not set (copy secrets.env.example to secrets.env)}/mulEnv/bin}"

# --- Sanity Checks ---
if [ ! -d "$PROJECT_DIR" ]; then
    echo "Error: Project directory $PROJECT_DIR does not exist."
    exit 1
fi
if [ ! -f "$PROJECT_DIR/ocr_to_text.py" ]; then
    echo "Error: $PROJECT_DIR/ocr_to_text.py does not exist."
    exit 1
fi
# This launcher is for the extended data options; without one set it would prepare the plain DocVQA validation split, which ocr_to_text.sh does by itself.
if [ -z "${OCR2T_RENDERED:-}" ] && [ "${OCR2T_DOCVQA_TRAIN:-0}" = "0" ] && [ "${OCR2T_CORD:-0}" = "0" ]; then
    echo "Error: none of OCR2T_DOCVQA_TRAIN, OCR2T_CORD, OCR2T_RENDERED is set; set the options the stage will run with (see the header of this file)."
    exit 1
fi

# --- Environment Setup ---
echo "Loading modules..."
if type module > /dev/null 2>&1; then
    module purge
    module load gcc
fi

export http_proxy=http://proxy:8888
export https_proxy=http://proxy:8888
export HTTP_PROXY=http://proxy:8888
export HTTPS_PROXY=http://proxy:8888
export OMP_NUM_THREADS=4
export PATH="$ENV_BIN:$PATH"

# The cluster's huggingface_hub (0.34.4) sends large files through hf_xet, which stalled behind the proxy on the last byte of a 1 GB shard: the plain HTTP path
# resumes and honours the read timeout (HF_HUB_HTTP_TIMEOUT, set by the other launchers, does not exist in that version). The script forces this too.
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60

echo "Python executable: $(which python)"
echo "Changing to project directory: $PROJECT_DIR"
cd "$PROJECT_DIR" || exit 1
echo "[ocr_prepare_data] options: OCR2T_DOCVQA_TRAIN=${OCR2T_DOCVQA_TRAIN:-0} OCR2T_CORD=${OCR2T_CORD:-0} OCR2T_RENDERED=${OCR2T_RENDERED:-} OCR2T_DATA_MAX_SHARDS=${OCR2T_DATA_MAX_SHARDS:-} OCR2T_REPLAY_TAG=${OCR2T_REPLAY_TAG:-}"
echo "[ocr_prepare_data] scratch before:"
df -h "${CLUSTER_SCRATCH:-.}" 2>/dev/null | tail -n 1

python -u ocr_to_text.py --prepare_data_only
status=$?

echo "[ocr_prepare_data] scratch after:"
df -h "${CLUSTER_SCRATCH:-.}" 2>/dev/null | tail -n 1
echo "[ocr_prepare_data] exit status $status"
exit $status
