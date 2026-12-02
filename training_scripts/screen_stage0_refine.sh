#!/bin/bash
#SBATCH --mail-type=end,fail
#SBATCH --job-name=t2t_stage0_refine
#SBATCH --output=screen_stage0_refine_slurm-%j.out
#SBATCH --error=screen_stage0_refine_slurm-%j.err
#SBATCH --nodes=5
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:6
#SBATCH --time=24:00:00
#SBATCH --qos=dcs-48hr

# Stage 0, second round: refine around the round-1 winner (screen_stage0.py --around; CHANGELOG_screen_stage0.md, Round 7).
#
# 60 candidates on 5 nodes (12 per node, two waves of 6 GPUs). Every candidate starts from the round-1 winner's weights
# (weights/t2t_stage0_*_best_*, copied below to weights/t2t_s0init_* so the originals are never read by the candidates) and trains on a
# larger logi_glue pool. The candidates are the winner's own config (the control), one-factor changes of it, and random combinations of
# two to four changes. The architecture-defining flag (FFN gate) is locked, because it decides which tensors the checkpoint has.
# Validation is the same 400 rows as round 1 and never enters the training rows, so a candidate cannot gain by memorizing them.
#
# When every shard has finished, the best candidate with fresh weights is promoted over weights/t2t_stage0_* (the previous winner's file is
# kept as stage0_winner.json.prev-<time>, and as stage0_winner_round1.json), stage0_winner.json is rewritten, and stage 1
# (text_to_text.sh) will warm-start from the new winner. Candidate weights live on scratch (runs/<run>/weights is a symlink there),
# and only the 'best' set is saved, about 1.2 GB per candidate instead of 4 GB.
#
#   sbatch screen_stage0_refine.sh
#   POOL_SIZE=24400 SEED=1 sbatch screen_stage0_refine.sh          # environment variables carry through
#
# Read the lines starting with [screen] (one per start / kill / completion, then the ranked table). The control is c00: a candidate
# only matters if it beats it by more than the evaluation noise (about 0.05 to 0.1 nats). No tokens are used or stored here.

set -u

# >>> secrets (load_secrets.sh)
# Credentials, the job-notification address and the cluster paths come from secrets.env (untracked; copy secrets.env.example). Submit from the project folder.
. "${SLURM_SUBMIT_DIR:-$PWD}/load_secrets.sh" 2>/dev/null || true
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
# <<< secrets
SCRATCH="${CLUSTER_SCRATCH:?CLUSTER_SCRATCH is not set (copy secrets.env.example to secrets.env)}"
cd "$PROJECT_DIR"

N_CANDIDATES="${N_CANDIDATES:-$(( 12 * ${SLURM_NNODES:-1} ))}"
SEED="${SEED:-0}"
GPUS_PER_NODE="${GPUS_PER_NODE:-6}"
POOL_SIZE="${POOL_SIZE:-48400}"        # logi_glue rows: 400 validation + 48,000 training (3,000 steps of 16 = one pass)
VAL_ROWS="${VAL_ROWS:-400}"            # the round-1 validation rows (the first 400 of the seed-0 shuffle)
SCORE_WINDOW="${SCORE_WINDOW:-5}"      # more evals per score than round 1: the candidates are close, so noise decides otherwise
INIT_PREFIX="t2t_s0init"
RUN_DIR="${RUN_DIR:-$PROJECT_DIR/runs/stage0_refine_${SLURM_JOB_ID:-manual}}"
WEIGHTS_SCRATCH="$SCRATCH/stage0_refine_${SLURM_JOB_ID:-manual}_weights"

module purge
module load gcc

export http_proxy=http://proxy:8888
export https_proxy=http://proxy:8888
export HTTP_PROXY=http://proxy:8888
export HTTPS_PROXY=http://proxy:8888
export OMP_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_HTTP_TIMEOUT=300
export REQUESTS_TIMEOUT=300
export HF_HOME="$SCRATCH/text_to_text_data/hf_cache"
export HF_DATASETS_CACHE="$HF_HOME"

export PATH="${CONDA_ENVS:?CONDA_ENVS is not set (copy secrets.env.example to secrets.env)}/mulEnv/bin:$PATH"
echo "Python executable: $(which python)"
echo "Run directory: $RUN_DIR   candidates: $N_CANDIDATES   seed: $SEED   nodes: ${SLURM_NNODES:-1}   gpus/node: $GPUS_PER_NODE"
echo "Pool: $POOL_SIZE logi_glue rows, validation $VAL_ROWS fixed rows   score window: $SCORE_WINDOW   init prefix: $INIT_PREFIX"

# Preflight: fail before launching anything.
pre_ok=1
for f in screen_stage0.py collapse_fix_harness.py text_to_text.py models/Experts/TextOutput.py stage0_winner.json; do
    [ -f "$f" ] || { echo "MISSING: $f"; pre_ok=0; }
done
ls weights/text_encoder_best_epoch_*.pt >/dev/null 2>&1 || { echo "MISSING: frozen text encoder in weights/"; pre_ok=0; }
grep -q "HARNESS_INIT_PREFIX" collapse_fix_harness.py || { echo "MISSING: harness warm-start hook (HARNESS_INIT_PREFIX)"; pre_ok=0; }
grep -q "write_latest" text_to_text.py || { echo "MISSING: save_checkpoint write_latest"; pre_ok=0; }
grep -q -- "--around" screen_stage0.py || { echo "MISSING: screen_stage0.py --around"; pre_ok=0; }
n_best=$(ls weights/t2t_stage0_*_best_*.pt 2>/dev/null | wc -l)
[ "$n_best" -eq 4 ] || { echo "EXPECTED 4 weights/t2t_stage0_*_best_*.pt files (the round-1 winner), found $n_best"; pre_ok=0; }
if [ "$pre_ok" != "1" ]; then
    echo "ERROR: preflight failed; nothing launched."
    exit 1
fi
mkdir -p "$RUN_DIR"

# 1) Immutable copy of the init weights under a different prefix. The candidates read t2t_s0init_*; the final promotion overwrites
#    t2t_stage0_*. Each file goes through .partial, a byte comparison and a rename, so an interrupted copy is never read.
for src in weights/t2t_stage0_*_best_*.pt; do
    dest="weights/${INIT_PREFIX}_${src#weights/t2t_stage0_}"
    if [ -f "$dest" ] && [ "$(stat -c %s "$dest")" = "$(stat -c %s "$src")" ] && cmp -s "$src" "$dest"; then
        echo "init weights already staged: $(basename "$dest")"
        continue
    fi
    cp "$src" "$dest.partial" && cmp -s "$src" "$dest.partial" && mv "$dest.partial" "$dest" \
        || { echo "ERROR: could not stage $src"; rm -f "$dest.partial"; exit 1; }
    echo "staged $(basename "$dest")"
done

# 2) The base config every shard builds its candidates around, frozen for the whole run; and a permanent record of round 1's winner.
cp stage0_winner.json "$RUN_DIR/base_winner.json"
[ -f stage0_winner_round1.json ] || cp stage0_winner.json stage0_winner_round1.json

# 3) Candidate weights go to scratch: the quota on this directory is what broke the first round.
mkdir -p "$WEIGHTS_SCRATCH"
[ -e "$RUN_DIR/weights" ] || ln -s "$WEIGHTS_SCRATCH" "$RUN_DIR/weights"

COMMON="--run-dir '$RUN_DIR' --n-candidates $N_CANDIDATES --seed $SEED --around '$RUN_DIR/base_winner.json' \
        --init-prefix $INIT_PREFIX --pool-size $POOL_SIZE --val-rows $VAL_ROWS --per-source-rows $VAL_ROWS --score-window $SCORE_WINDOW"

# One orchestrator shard per node; the shard index comes from SLURM_PROCID, read inside each task's shell.
srun --nodes="${SLURM_NNODES:-1}" --ntasks="${SLURM_NNODES:-1}" --ntasks-per-node=1 \
    bash -c "python -u screen_stage0.py run $COMMON --shard \$SLURM_PROCID --n-shards ${SLURM_NNODES:-1} --gpus $GPUS_PER_NODE"
SHARD_RC=$?
echo "Shards finished with exit code $SHARD_RC"

# Choose the winner across every shard and promote it over weights/t2t_stage0_* (the previous winner file is kept as .prev-<time>).
python -u screen_stage0.py select --run-dir "$RUN_DIR" --score-window "$SCORE_WINDOW" --overwrite \
    --weights-dir "$PROJECT_DIR/weights" --winner-json "$PROJECT_DIR/stage0_winner.json"
SEL_RC=$?
if [ $SEL_RC -eq 0 ]; then
    echo "Refine round complete. Winner config: $PROJECT_DIR/stage0_winner.json. Submit text_to_text.sh to start stage 1."
    echo "Round 1's winner is still in weights/${INIT_PREFIX}_* and stage0_winner_round1.json; delete them once stage 1 is going."
else
    echo "Refine round produced no winner (exit $SEL_RC). weights/t2t_stage0_* and stage0_winner.json are unchanged (round 1's winner)."
fi
echo "Job finished."
exit $SEL_RC
