#!/bin/bash
#SBATCH --mail-type=end,fail
#SBATCH --job-name=probe_domain
#SBATCH --output=probe_domain_slurm-%j.out
#SBATCH --error=probe_domain_slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --qos=dcs-48hr

# Domain probe of the vision encoders (tools/probe_domain.py; CHANGELOG_enc_pre.md, Round 29): do the pretrained encoders help on charts, line-drawn
# geometry and ScienceQA diagrams as much as they help on CIFAR-10? One GPU, read-only; writes only probe_domain_results.json and the slurm logs.
#
#   sbatch tools/probe_domain.sh                          the five encoders below at 224 and then 128 pixels, with the CIFAR-10 control and few-shot rows
#                                                   (stops starting new encoders after MAX_MINUTES, default 200, and writes the rows it has: the first run, job 4888859,
#                                                   was cancelled by its 4-hour limit with no output; the log of every encoder now shows its timings)
#   PROBE_OUT=probe_domain_b.json SIZES=224 sbatch tools/probe_domain.sh runs/<run>/weights/<encoder>.pt     your own encoders ('init' is added)
#
# The default encoders are 'init' (random weights, the floor), the 100k SSL encoder, the Gram-anchored one, the high-resolution one (all three
# copied into weights/ by adopt_encoder_run.sh) and image_encoder_best (the high-resolution encoder after image_train, trained at 128 pixels).
# The cifar10 rows at 224 must reproduce the table of RUNS_CATALOG.md section 18 (the same subset and seed as tools/probe_linear.py); if they do not,
# the probe pipeline differs from the earlier one and nothing else in the output can be trusted. No tokens are used or stored here.
set -u
# >>> secrets (load_secrets.sh)
# Credentials, the job-notification address and the cluster paths come from secrets.env (untracked; copy secrets.env.example). Submit from the project folder.
. "${SLURM_SUBMIT_DIR:-$PWD}/load_secrets.sh" 2>/dev/null || true
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
# <<< secrets
ENV_BIN="${ENV_BIN:-${CONDA_ENVS:?CONDA_ENVS is not set (copy secrets.env.example to secrets.env)}/mulEnv/bin}"
cd "$PROJECT_DIR" || { echo "cannot cd to $PROJECT_DIR"; exit 2; }
module purge; module load gcc
export PATH="$ENV_BIN:$PATH"
export OMP_NUM_THREADS=8
export HF_HOME="${CLUSTER_SCRATCH:?CLUSTER_SCRATCH is not set (copy secrets.env.example to secrets.env)}/enc_pre_data/hf_cache"
export HF_DATASETS_CACHE="$HF_HOME"
export http_proxy=http://proxy:8888 https_proxy=http://proxy:8888 HTTP_PROXY=http://proxy:8888 HTTPS_PROXY=http://proxy:8888
export HF_HUB_HTTP_TIMEOUT=300 REQUESTS_TIMEOUT=300
echo "Python executable: $(which python)"

SIZES="${SIZES:-224,128}"
PROBE_OUT="${PROBE_OUT:-probe_domain_results.json}"
CIFAR="${CIFAR:-${CLUSTER_SCRATCH:?CLUSTER_SCRATCH is not set (copy secrets.env.example to secrets.env)}/enc_pre_data/cifar10}"
if [ "$#" -gt 0 ]; then
    ENC=(init "$@")
else
    ENC=(init
         weights/vision_ssl_pretrain_encoder_latest_epoch_0000_batch_0100000.pt
         weights/vision_gram_anchor_encoder_latest_epoch_0000_batch_0050000.pt
         weights/vision_hires_adapt_encoder_latest_epoch_0000_batch_0010000.pt)
    img=$(ls weights/image_encoder_best_epoch_*.pt 2>/dev/null | head -1)
    [ -n "$img" ] && ENC+=("$img")
fi
for f in "${ENC[@]}"; do
    [ "$f" = "init" ] || [ -f "$f" ] || { echo "MISSING: $f"; exit 2; }
done
[ -d "$CIFAR" ] || { echo "MISSING: $CIFAR (the CIFAR-10 control); set CIFAR= to another folder"; exit 2; }
echo "encoders: ${ENC[*]}"
python -u tools/probe_domain.py --tasks charts,geometry,scienceqa,cifar10 --cifar "$CIFAR" --sizes "$SIZES" --shots 10,50 --device cuda \
    --max-minutes "${MAX_MINUTES:-200}" --cache-dir "$HF_HOME" --out "$PROBE_OUT" "${ENC[@]}"
RC=$?
echo "probe_domain exited with code $RC"
exit $RC
