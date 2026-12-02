#!/bin/bash
#SBATCH --mail-type=end,fail
#SBATCH --job-name=reasoning_prepare_data
#SBATCH --output=reasoning_prepare_data_slurm-%j.out
#SBATCH --error=reasoning_prepare_data_slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --qos=dcs-48hr

# The data build of the reasoning stage's v2 mixes (CHANGELOG_reasoning_to_text.md Round 7, CHANGELOG_r2t_data.md) as a SLURM job of its own: it runs
# `reasoning_to_text.py --prepare_data_only` for the selected phase, which downloads what the phase needs and writes $CLUSTER_SCRATCH/reasoning_to_text_data/v2/<folder>/
# <source>/ (one folder per source with a DONE.json: a finished source is skipped, so resubmit the same command if it stops). The GPU is requested only because the partition's
# QOS needs one; it is not used. Options are read from the environment and must be the ones the phase will run with. R2T_MIX=v2 is required.
#
#   rl_text (v3, the text-only RL phase; the four RL sets deepscaler, openr1, eurus, bigmath; Big-Math is GATED: accept its terms on the Hub with the account whose token this job uses):
#       R2T_MIX=v3 R2T_PHASE=rl_text R2T_ARCH=trm sbatch reasoning_prepare_data.sh
#   trm_text and vae_text share ONE dataset (tier base for trm_text, base + extra for vae_text): build it once, with either phase name:
#       R2T_MIX=v2 R2T_PHASE=trm_text sbatch reasoning_prepare_data.sh
#     downloads about 4 GB (NuminaMath 1.2 GB, OpenMathInstruct-2 train_1M 0.64 GB, MetaMathQA 0.4 GB, MathInstruct 0.2 GB, HotpotQA 0.75 GB, the rest small) and the FinQA archive
#     from GitHub (github.com/czyssrs/FinQA/archive/refs/heads/main.zip). Test the GitHub route first from the node's proxy: it is the one source that is not on the Hub.
#   trm_ocr (needs the OCR stage's extended dataset for DocVQA and rendered TAT-DQA pages; both folders must exist):
#       R2T_MIX=v2 R2T_PHASE=trm_ocr R2T_DOCVQA_DIR=$CLUSTER_SCRATCH/ocr_to_text_data/ext_dvqa-train_cord_render-2000-squad_v2+hotpot_qa+ruletaker-wide-bal \
#           R2T_TATDQA_PAGES=$CLUSTER_SCRATCH/reasoning_to_text_data/tatdqa_pages sbatch reasoning_prepare_data.sh
#     The TAT-DQA pages are made once by render_tatdqa_pages.py (see its header: the Hub's page images are 224 x 224 thumbnails, the pages come from the PDFs).
#   rl (the RL text sets; Big-Math-RL-Verified is gated: accept its terms on its Hub page with your account and export HF_TOKEN=<your token> in the shell that submits):
#       R2T_MIX=v2 R2T_PHASE=rl IMG2T_SOURCES=clevr,clevr_math,gqa,vqav2,textvqa,chartqa,geoqa IMG2T_CAP=150000 IMG2T_EXTRA=50000 sbatch reasoning_prepare_data.sh
#   vae_image reads the image stage's own dataset (image_prepare_data.sh with the same IMG2T_* variables, including IMG2T_EXTRA); nothing is built here for it, the job only checks it.
# Caps (R2T_OVERRIDES='{"data.openmath2_cap": 100000, ...}') change a source's folder record, so a source is rebuilt when its cap changed and kept when not.
# No tokens or keys are stored here; HF_TOKEN is read from the environment of the submitting shell when it is set.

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
if [ ! -f "$PROJECT_DIR/reasoning_to_text.py" ] || [ ! -f "$PROJECT_DIR/r2t_data.py" ]; then
    echo "Error: $PROJECT_DIR/reasoning_to_text.py or r2t_data.py does not exist."
    exit 1
fi
if [ "${R2T_MIX:-}" != "v2" ] && [ "${R2T_MIX:-}" != "v3" ]; then      # v3 reads and writes the v2 data layer (CHANGELOG_reasoning_to_text.md Round 17: the RL text sets of the v3 phase rl_text)
    echo "Error: R2T_MIX=v2 (or v3) is not set; this launcher is for the v2 data layer (see the header of this file)."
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
# plain HTTP downloads: hf_xet stalled behind the cluster proxy (CHANGELOG_ocr_to_text.md Round 8); img2t_data.py forces this too
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60
export HF_HOME="${CLUSTER_SCRATCH:?CLUSTER_SCRATCH is not set (copy secrets.env.example to secrets.env)}/reasoning_to_text_data/hf_cache"
export HF_DATASETS_CACHE="$HF_HOME"

echo "Python executable: $(which python)"
echo "Changing to project directory: $PROJECT_DIR"
cd "$PROJECT_DIR" || exit 1
echo "[reasoning_prepare_data] R2T_PHASE=${R2T_PHASE:-trm_text} R2T_DOCVQA_DIR=${R2T_DOCVQA_DIR:-} R2T_TATDQA_PAGES=${R2T_TATDQA_PAGES:-} IMG2T_SOURCES=${IMG2T_SOURCES:-} IMG2T_CAP=${IMG2T_CAP:-} IMG2T_EXTRA=${IMG2T_EXTRA:-} R2T_OVERRIDES=${R2T_OVERRIDES:-}"
echo "[reasoning_prepare_data] scratch before:"
df -h "${CLUSTER_SCRATCH:-.}" 2>/dev/null | tail -n 1

python -u reasoning_to_text.py --prepare_data_only
status=$?

echo "[reasoning_prepare_data] scratch after:"
df -h "${CLUSTER_SCRATCH:-.}" 2>/dev/null | tail -n 1
echo "[reasoning_prepare_data] exit status $status"
exit $status
