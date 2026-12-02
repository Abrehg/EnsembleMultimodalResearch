#!/bin/bash
#SBATCH --mail-type=end,fail
#SBATCH --job-name=image_prepare_data
#SBATCH --output=image_prepare_data_slurm-%j.out
#SBATCH --error=image_prepare_data_slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --qos=dcs-48hr

# The data build of the image stage's extended data options (CHANGELOG_image_to_text.md Round 2, CHANGELOG_img2t_data.md) as a SLURM job of its own, so that a login
# node cannot kill it and the 48-hour training job does not spend its first hours downloading. It only prepares data: it runs `image_to_text.py --prepare_data_only`,
# which downloads what the chosen sources need, stores every image ONCE and writes the questions (see img2t_data.py) into
# $CLUSTER_SCRATCH/image_to_text_data/ext_<options>/<source>/ with a DONE.json per source. The GPU is requested only because the partition's QOS
# needs one (ocr_prepare_data.sh does the same); it is not used.
#
# The options are read from the environment, exactly as for image_to_text.sh, and must be the same ones the stage is run with (the folder name and the progress file
# carry them). The mix of 2026-11-10 with the cap:
#   IMG2T_SOURCES=clevr,clevr_math,gqa,vqav2,textvqa,chartqa,geoqa IMG2T_CAP=150000 sbatch image_prepare_data.sh
# With the reasoning stage's vae_image phase planned (the user's "expand the existing dataset" rule, CHANGELOG_img2t_data.md Round 2), add IMG2T_EXTRA: 50000 more questions per capped source are
# stored after the base ones and tagged `extra`; the image stage trains on the base rows only and vae_image on base + extra. The image stage and the reasoning stage must then be run with the same
# IMG2T_* variables (the folder name carries them):
#   IMG2T_SOURCES=clevr,clevr_math,gqa,vqav2,textvqa,chartqa,geoqa IMG2T_CAP=150000 IMG2T_EXTRA=50000 sbatch image_prepare_data.sh
# A quick check of the whole path on a small cap, without the 7 GB TextVQA archive (a folder of its own; minutes):
#   IMG2T_SOURCES=clevr,clevr_math,gqa,vqav2,chartqa,geoqa IMG2T_CAP=300 IMG2T_VAL_CAP=100 sbatch --time=01:00:00 image_prepare_data.sh
# Resubmit the same command if it stops: a finished source is skipped, finished Hub downloads are kept in image_to_text_data/hf_cache, and an interrupted TextVQA
# download resumes from its .part file. What is downloaded: CLEVR (the 19 GB release already extracted in image_to_text_data/clevr_raw is used, else it is downloaded),
# Geometry3K (image_to_text_data/geometry3k_raw, already there), CLEVR-Math (28 MB of questions), GQA (the 180 MB question file and a few of the 21 image shards of 0.5 GB when
# capped), VQAv2 (about 100 MB per shard, a random subset of the 136 train shards when capped), ChartQA (0.85 GB), TextVQA (a 7 GB image archive and two small JSON files, into
# image_to_text_data/textvqa_raw; the archive can be deleted after the build). Check the free space on scratch first: the built ext_<options> folder is about 20 to 25 GB
# with the default IMG2T_MAX_SIDE=1024 and the cap above (CLEVR and CLEVR-Math images are PNG files of about 190 KB each, stored as they are), and about 25 GB of downloads
# are kept beside it.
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
if [ ! -f "$PROJECT_DIR/image_to_text.py" ] || [ ! -f "$PROJECT_DIR/img2t_data.py" ]; then
    echo "Error: $PROJECT_DIR/image_to_text.py or img2t_data.py does not exist."
    exit 1
fi
# This launcher is for the extended data options; without IMG2T_SOURCES it would prepare the original five-source dataset, which image_to_text.sh does by itself.
if [ -z "${IMG2T_SOURCES:-}" ]; then
    echo "Error: IMG2T_SOURCES is not set; set the options the stage will run with (see the header of this file)."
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

# The cluster's huggingface_hub (0.34.4) sends large files through hf_xet, which stalled behind the proxy on the last byte of a 1 GB shard (CHANGELOG_ocr_to_text.md
# Round 8): the plain HTTP path resumes and honours the read timeout. img2t_data.py forces this too.
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60
# The same Hub cache as image_to_text.sh, so that a later training job finds the downloads.
export HF_HOME="${CLUSTER_SCRATCH:?CLUSTER_SCRATCH is not set (copy secrets.env.example to secrets.env)}/image_to_text_data/hf_cache"
export HF_DATASETS_CACHE="$HF_HOME"

echo "Python executable: $(which python)"
echo "Changing to project directory: $PROJECT_DIR"
cd "$PROJECT_DIR" || exit 1
echo "[image_prepare_data] options: IMG2T_SOURCES=${IMG2T_SOURCES} IMG2T_CAP=${IMG2T_CAP:-} IMG2T_VAL_CAP=${IMG2T_VAL_CAP:-} IMG2T_MAX_SIDE=${IMG2T_MAX_SIDE:-}"
echo "[image_prepare_data] scratch before:"
df -h "${CLUSTER_SCRATCH:-.}" 2>/dev/null | tail -n 1

python -u image_to_text.py --prepare_data_only
status=$?

echo "[image_prepare_data] scratch after:"
df -h "${CLUSTER_SCRATCH:-.}" 2>/dev/null | tail -n 1
echo "[image_prepare_data] exit status $status"
exit $status
