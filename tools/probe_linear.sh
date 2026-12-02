#!/bin/bash
#SBATCH --mail-type=end,fail
#SBATCH --job-name=probe_linear
#SBATCH --output=probe_linear_slurm-%j.out
#SBATCH --error=probe_linear_slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --qos=dcs-48hr

# CIFAR-10 kNN and linear probe of saved vision encoders (tools/probe_linear.py; CHANGELOG_enc_pre.md, Round 18).
# CIFAR-10 is at enc_pre_data/cifar10 on scratch.
#   sbatch tools/probe_linear.sh                                   # random init + the 30k encoder
#   sbatch tools/probe_linear.sh runs/<run>/weights/vision_ssl_pretrain_encoder_latest_epoch_0000_batch_<N>.pt
# >>> secrets (load_secrets.sh)
# Credentials, the job-notification address and the cluster paths come from secrets.env (untracked; copy secrets.env.example). Submit from the project folder.
. "${SLURM_SUBMIT_DIR:-$PWD}/load_secrets.sh" 2>/dev/null || true
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
# <<< secrets
cd "$PROJECT_DIR"
module purge; module load gcc
export PATH="${CONDA_ENVS:?CONDA_ENVS is not set (copy secrets.env.example to secrets.env)}/mulEnv/bin:$PATH"
export OMP_NUM_THREADS=8
export HF_HOME="${CLUSTER_SCRATCH:?CLUSTER_SCRATCH is not set (copy secrets.env.example to secrets.env)}/enc_pre_data/hf_cache"
export HF_DATASETS_CACHE="$HF_HOME"
ENC=("$@")
[ ${#ENC[@]} -eq 0 ] && ENC=(init runs/eps_ab_e0.05_g1.0_w0_bnfix30k/weights/vision_ssl_pretrain_encoder_latest_epoch_0000_batch_0030000.pt)
python -u tools/probe_linear.py --data "${CLUSTER_SCRATCH:?CLUSTER_SCRATCH is not set (copy secrets.env.example to secrets.env)}/enc_pre_data/cifar10" --n-train 10000 --n-test 2000 --device cuda "${ENC[@]}"
