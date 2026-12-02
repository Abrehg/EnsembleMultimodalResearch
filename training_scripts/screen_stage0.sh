#!/bin/bash
#SBATCH --mail-type=end,fail
#SBATCH --job-name=t2t_stage0
#SBATCH --output=screen_stage0_slurm-%j.out
#SBATCH --error=screen_stage0_slurm-%j.err
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:6
#SBATCH --time=16:00:00
#SBATCH --qos=dcs-48hr

# Stage 0 of text_to_text: parallel screening with automatic elimination (screen_stage0.py; CHANGELOG_screen_stage0.md).
#
# 24 candidate configurations, 12 per node, each a single-GPU run of the offline harness on a small logi_glue-only pool. Failing
# candidates are stopped early (NaN, gradient blow-up, a crash, or halved at rung 1000 / 2000 by score; the score is the
# first-token cross-entropy gain over the answer prior, so a decoder stuck on one token ranks last). When every shard has
# finished, the best survivor's weights are copied into weights/ as t2t_stage0_*, its configuration is written to
# stage0_winner.json, and the 'screen' stage is marked complete so stage 1 (text_to_text.sh) can warm-start from it.
#
#   sbatch screen_stage0.sh                       # 2 nodes, 24 candidates (the default)
#   sbatch --nodes=5 screen_stage0.sh             # 5 nodes, 60 candidates; shards and candidate count scale with the node count
#   N_CANDIDATES=12 SEED=3 sbatch screen_stage0.sh        # environment variables carry through
#
# Read the log for lines starting with [screen]: one per start / kill / completion, and the ranked table at the end.
# No tokens are used or stored here.

set -u

# >>> secrets (load_secrets.sh)
# Credentials, the job-notification address and the cluster paths come from secrets.env (untracked; copy secrets.env.example). Submit from the project folder.
. "${SLURM_SUBMIT_DIR:-$PWD}/load_secrets.sh" 2>/dev/null || true
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
# <<< secrets
cd "$PROJECT_DIR"

# 12 candidates per node (two waves of 6 per node): 24 on 2 nodes, 60 on 5. Override with N_CANDIDATES.
N_CANDIDATES="${N_CANDIDATES:-$(( 12 * ${SLURM_NNODES:-1} ))}"
SEED="${SEED:-0}"
GPUS_PER_NODE="${GPUS_PER_NODE:-6}"
RUN_DIR="${RUN_DIR:-$PROJECT_DIR/runs/stage0_${SLURM_JOB_ID:-manual}}"

module purge
module load gcc

export http_proxy=http://proxy:8888
export https_proxy=http://proxy:8888
export HTTP_PROXY=http://proxy:8888
export HTTPS_PROXY=http://proxy:8888
export OMP_NUM_THREADS=4
# Deterministic cuBLAS, as in collapse_fix_harness.sh (must be set before CUDA initialises).
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_HTTP_TIMEOUT=300
export REQUESTS_TIMEOUT=300
# Hugging Face caches stay on scratch: home is over quota.
export HF_HOME="${CLUSTER_SCRATCH:?CLUSTER_SCRATCH is not set (copy secrets.env.example to secrets.env)}/text_to_text_data/hf_cache"
export HF_DATASETS_CACHE="$HF_HOME"

export PATH="${CONDA_ENVS:?CONDA_ENVS is not set (copy secrets.env.example to secrets.env)}/mulEnv/bin:$PATH"
echo "Python executable: $(which python)"
echo "Run directory: $RUN_DIR   candidates: $N_CANDIDATES   seed: $SEED   nodes: ${SLURM_NNODES:-1}   gpus/node: $GPUS_PER_NODE"

# Preflight: fail before launching anything if the pieces every candidate needs are missing.
pre_ok=1
for f in screen_stage0.py collapse_fix_harness.py text_to_text.py models/Experts/TextOutput.py; do
    [ -f "$f" ] || { echo "MISSING: $f"; pre_ok=0; }
done
ls weights/text_encoder_best_epoch_*.pt >/dev/null 2>&1 || { echo "MISSING: frozen text encoder in weights/"; pre_ok=0; }
grep -q "T2T_DECODER_CAUSAL" models/Experts/TextOutput.py || { echo "MISSING: causal decoder code (T2T_DECODER_CAUSAL)"; pre_ok=0; }
grep -q "HARNESS_SAVE_DIR" collapse_fix_harness.py || { echo "MISSING: harness save hook (HARNESS_SAVE_DIR)"; pre_ok=0; }
if [ "$pre_ok" != "1" ]; then
    echo "ERROR: preflight failed; nothing launched."
    exit 1
fi
mkdir -p "$RUN_DIR"

# One orchestrator shard per node. Each runs its own 12 candidates on its own 6 GPUs, so the nodes never need to talk to each other.
# The shard index comes from SLURM_PROCID, which must be read inside each task's shell (hence bash -c with single quotes).
srun --nodes="${SLURM_NNODES:-1}" --ntasks="${SLURM_NNODES:-1}" --ntasks-per-node=1 \
    bash -c "python -u screen_stage0.py run --run-dir '$RUN_DIR' --shard \$SLURM_PROCID --n-shards ${SLURM_NNODES:-1} \
             --n-candidates $N_CANDIDATES --seed $SEED --gpus $GPUS_PER_NODE"
SHARD_RC=$?
echo "Shards finished with exit code $SHARD_RC"

# Choose the winner across every shard and promote it.
python -u screen_stage0.py select --run-dir "$RUN_DIR" --weights-dir "$PROJECT_DIR/weights" --winner-json "$PROJECT_DIR/stage0_winner.json"
SEL_RC=$?
if [ $SEL_RC -eq 0 ]; then
    echo "Stage 0 complete. Winner config: $PROJECT_DIR/stage0_winner.json. Submit text_to_text.sh to start stage 1."
else
    echo "Stage 0 produced no winner (exit $SEL_RC). Nothing was promoted and 'screen' was not marked complete."
fi
echo "Job finished."
exit $SEL_RC
