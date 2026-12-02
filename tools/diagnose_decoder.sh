#!/bin/bash
#SBATCH --mail-type=end,fail
#SBATCH --job-name=diagnose_decoder
#SBATCH --output=diagnose_decoder_slurm-%j.out
#SBATCH --error=diagnose_decoder_slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --qos=dcs-48hr

# Is the looping of the text decoder caused by a state that does not carry the question, or by the decoder? (tools/diagnose_decoder.py;
# CHANGELOG_diagnose_decoder.md, Round 1.) One GPU, read-only: no training, writes only diagnose_decoder_<label>.json and the slurm logs.
#
#   sbatch tools/diagnose_decoder.sh                       the five checkpoints below, one after the other (about 2.5 hours)
#   ONLY="p1 w1" sbatch tools/diagnose_decoder.sh          a subset
#   sbatch tools/diagnose_decoder.sh --tests t1,t3         extra arguments go to every run (see python tools/diagnose_decoder.py --help)
#
# label  dataset tag  decoder layers  token memory  weights
#   p1    wide-raw     1               off           t2t_stage2_long_p1      the earlier final stage 2 (raw text; the new sources are new to it)
#   r1    wide-raw     1               off           t2t_stage2_wide-raw_r1  the wide stage 2 on raw text
#   w1    wide         1               off           t2t_stage2_wide_w1      the wide stage 2 with the escape layer
#   w4    wide         4               off           t2t_stage2_wide_w4
#   w4tm  wide         4               on            t2t_stage2_wide_w4tm    (the token-memory path; a failure of this run does not stop the others)
# The full-data stage 2 (CHANGELOG_text_to_text.md Round 29), not in the default list (run them with ONLY="f1 f4 w1f"):
#   f1    wide-full    1               off           t2t_stage2_wide-full_f1
#   f4    wide-full    4               off           t2t_stage2_wide-full_f4
#   w1f   wide-full    1               off           t2t_stage2_wide_w1      the earlier w1 on the validation rows of wide-full (the new sources' validation
#                                                                            rows differ by tag; the base sources' are identical. Some of these rows were in w1's
#                                                                            training set, which favours w1: a gain of f1 over w1f is therefore not an artefact)
# The loss-recipe trials (CHANGELOG_text_to_text.md Round 32; chain_loss_ablation.sh submits this with ONLY="b0 s0 ce"): the wide dataset, 1 layer, 4 epochs each:
#   b0    wide         1               off           t2t_stage2_wide_b0      the current recipe (the baseline of the three)
#   s0    wide         1               off           t2t_stage2_wide_s0      scheduled sampling off
#   ce    wide         1               off           t2t_stage2_wide_ce      cross-entropy only for the decoder (no scheduled sampling, RL, auxiliary terms)
# The runs with the corrected recipe (CHANGELOG_text_to_text.md Round 33; chain_ce_runs.sh submits this): decoder cross-entropy only, 1 layer:
#   cw    wide         1               off           t2t_stage2_wide_cw      12 epochs on the wide dataset (the like-for-like comparison with w1)
#   cf    wide-full    1               off           t2t_stage2_wide-full_cf 12 epochs on the full data (the data test; compare with w1f on the same rows)
#   ctm   wide         1               on            t2t_stage2_wide_ctm     4 epochs with the token-memory block (compare with ce; the log line shows its gate)
# The token-memory screen (Round 34; chain_ce_runs.sh with RUNS="tm1 tm3"): ce recipe, 4 epochs, token memory with the gate starting at 0.1 / 0.3:
#   tm1   wide         1               on            t2t_stage2_wide_tm1
#   tm3   wide         1               on            t2t_stage2_wide_tm3
# The A/B continuation of cf (Round 38; chain_ce_runs.sh with RUNS="cx cxtm"; run it with ONLY="cf cx cxtm" to read all three on the same rows):
#   cx    wide-full    1               off           t2t_stage2_wide-full_cx    cf continued from its own weights, 6 epochs, learning rate 1e-4
#   cxtm  wide-full    1               on            t2t_stage2_wide-full_cxtm  the same plus the token-memory block (gate starting at 0.3)
# The paper-safe runs (Round 39; chain_ce_runs.sh with RUNS="cc cctm"; run it with ONLY="cc cctm cfc"): the wide-clean dataset (tools/build_wide_dataset.sh ARM=clean):
#   cc    wide-clean   1               off           t2t_stage2_wide-clean_cc    cf's recipe on license-clean sources, 12 epochs from the stage-1 weights
#   cctm  wide-clean   1               on            t2t_stage2_wide-clean_cctm  the same plus the token-memory block (gate starting at 0.3)
#   cfc   wide-clean   1               off           t2t_stage2_wide-full_cf     cf's weights on the validation rows of wide-clean: the reference for cc (a measurement
#                                                                                baseline only; cf saw sciq and xsum, so it is not a license-clean model)
# The core run (Round 42; chain_ce_runs.sh with RUNS="co"; run it with ONLY="co cco"): the wide-core dataset (tools/build_wide_dataset.sh ARM=core = wide-clean without cnn_dailymail, same rows and split):
#   co    wide-core    1               off           t2t_stage2_wide-core_co     cc's recipe without cnn_dailymail and with logi_glue added to the stage-1 replay
#   cco   wide-core    1               off           t2t_stage2_wide-clean_cc    cc's weights on the validation rows of wide-core: the SAME rows co is measured on (cc trained on
#                                                                                the same rows of every other source, so this is a fair reference, unlike cfc)
# The balanced run (Round 44; chain_ce_runs.sh with RUNS="cb"; run it with ONLY="cb ccb"): the wide-bal dataset (tools/build_wide_dataset.sh ARM=bal = wide-clean without cnn_dailymail plus eight sources):
#   cb    wide-bal     1               off           t2t_stage2_wide-bal_cb      cc's recipe on the balanced mix (math 16% of the rows), logi_glue replayed, 24 epochs
#   ccb   wide-bal     1               off           t2t_stage2_wide-clean_cc    cc's weights on the validation rows of wide-bal: the SAME rows of every old source that cb is measured on
#                                                                                (cc never saw the eight new sources: on those it is a baseline of 'no training', not a competitor)
# (a checkpoint that has the block carries its own gate, so no gate variable is set here)
# Every run sets T2T_RUN_TAG, T2T_DECODER_LAYERS and T2T_DECODER_TOKEN_MEMORY the way the checkpoint was trained. No tokens are used or stored here.
set -u
# >>> secrets (load_secrets.sh)
# Credentials, the job-notification address and the cluster paths come from secrets.env (untracked; copy secrets.env.example). Submit from the project folder.
. "${SLURM_SUBMIT_DIR:-$PWD}/load_secrets.sh" 2>/dev/null || true
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
# <<< secrets
ENV_BIN="${ENV_BIN:-${CONDA_ENVS:?CONDA_ENVS is not set (copy secrets.env.example to secrets.env)}/mulEnv/bin}"
ONLY="${ONLY:-p1 r1 w1 w4 w4tm}"
RUNS=(
    "p1|wide-raw|1|0|t2t_stage2_long_p1"
    "r1|wide-raw|1|0|t2t_stage2_wide-raw_r1"
    "w1|wide|1|0|t2t_stage2_wide_w1"
    "w4|wide|4|0|t2t_stage2_wide_w4"
    "w4tm|wide|4|1|t2t_stage2_wide_w4tm"
    "f1|wide-full|1|0|t2t_stage2_wide-full_f1"
    "f4|wide-full|4|0|t2t_stage2_wide-full_f4"
    "w1f|wide-full|1|0|t2t_stage2_wide_w1"
    "b0|wide|1|0|t2t_stage2_wide_b0"
    "s0|wide|1|0|t2t_stage2_wide_s0"
    "ce|wide|1|0|t2t_stage2_wide_ce"
    "cw|wide|1|0|t2t_stage2_wide_cw"
    "cf|wide-full|1|0|t2t_stage2_wide-full_cf"
    "ctm|wide|1|1|t2t_stage2_wide_ctm"
    "tm1|wide|1|1|t2t_stage2_wide_tm1"
    "tm3|wide|1|1|t2t_stage2_wide_tm3"
    "cx|wide-full|1|0|t2t_stage2_wide-full_cx"
    "cxtm|wide-full|1|1|t2t_stage2_wide-full_cxtm"
    "cc|wide-clean|1|0|t2t_stage2_wide-clean_cc"
    "cctm|wide-clean|1|1|t2t_stage2_wide-clean_cctm"
    "cfc|wide-clean|1|0|t2t_stage2_wide-full_cf"
    "co|wide-core|1|0|t2t_stage2_wide-core_co"
    "cco|wide-core|1|0|t2t_stage2_wide-clean_cc"
    "cb|wide-bal|1|0|t2t_stage2_wide-bal_cb"
    "ccb|wide-bal|1|0|t2t_stage2_wide-clean_cc"
)
cd "$PROJECT_DIR" || { echo "cannot cd to $PROJECT_DIR"; exit 2; }
module purge; module load gcc
export PATH="$ENV_BIN:$PATH"
export OMP_NUM_THREADS=8
echo "Python executable: $(which python)"

failed=0
for spec in "${RUNS[@]}"; do
    IFS='|' read -r label tag layers tm prefix <<< "$spec"
    case " $ONLY " in *" $label "*) ;; *) continue ;; esac
    if ! ls "weights/${prefix}_expert_registry_best_epoch_"*.pt >/dev/null 2>&1; then
        echo "[diagnose] $label: MISSING weights/${prefix}_expert_registry_best_epoch_*.pt"
        failed=1
        continue
    fi
    echo "[diagnose] ===== $label (T2T_RUN_TAG=$tag, layers $layers, token memory $tm) ====="
    if [ "$tm" = "1" ]; then export T2T_DECODER_TOKEN_MEMORY=1; else unset T2T_DECODER_TOKEN_MEMORY; fi
    T2T_RUN_TAG="$tag" T2T_DECODER_LAYERS="$layers" python -u tools/diagnose_decoder.py --ckpt "$label=$prefix:best" \
        --out "diagnose_decoder_${label}.json" "$@"
    rc=$?
    echo "[diagnose] $label exited with code $rc"
    [ "$rc" = "0" ] || failed=1
done
exit $failed
