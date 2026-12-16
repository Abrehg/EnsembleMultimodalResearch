#!/bin/bash
# The two text arms of the reasoning stage (CHANGELOG_reasoning_to_text.md Round 10), started from the same weights (cb), on the same rows, with the same tuned hyper-parameters,
# so that "TRM" against "TRM + guided VAE" is a comparison of the VAE and of nothing else. This script only sets the environment and submits `reasoning_to_text.sh`;
# it holds no credentials (the launcher it calls has its own). Without SUBMIT=1 it prints the command it would run after the pre-flight check.
#
#   ./reasoning_text_arms.sh tune        # step 1, once: the Optuna search of trm_text (one GPU, stops after the stage); its result is used by BOTH arms
#   ./reasoning_text_arms.sh arm_a       # step 2: TRM only; the job stops at the 48 h wall time: resubmit the same command until the log says the stage is complete
#   ./reasoning_text_arms.sh arm_b       # step 2 (may run at the same time as arm_a): TRM + the ReGuLaR-style guided VAE (the prior of each step from the frozen text-encoder feature of that segment of the worked solution)
#   ./reasoning_text_arms.sh control     # the decoder-only CONTROL (CHANGELOG_reasoning_to_text.md Round 11): the same rows, start weights, tuned hyper-parameters and loss terms as the arms, no row through the
#                                        #   reasoning expert; it is what lets "the reasoning module helps" be told apart from "the stage's training taught the decoder the answer formats"
#   ./reasoning_text_arms.sh trm2        # the DEPTH-TRAINED arm (CHANGELOG_reasoning_to_text.md Round 12): arm A's rows, start weights, hyper-parameters and loss terms, but the TRM block runs a fixed
#                                        #   number of recursive steps per row (R2T_TRM_DEPTH, default 2-6, drawn per row; R2T_TRM_EVAL_DEPTH, default 4, in validation) with deep supervision
#                                        #   (R2T_TRM_DEEP_SUP, default 0.5) instead of ACT, which halted after the first step in arm A; its weights are reasoning_trm2_text_*, arm A's are not touched
#   ./reasoning_text_arms.sh trm3        # the CONTEXT arm (CHANGELOG_reasoning_to_text.md Round 15): trm2 plus the question's token-level features as context of the block (the decoder never sees them);
#                                        #   weights reasoning_trm3_text_*
#   ./reasoning_text_arms.sh trm3p       # the one-step ablation of trm3 (depth 1: the tokens without recursion); weights reasoning_trm3p_text_*
#   ./reasoning_text_arms.sh rl_text     # TEXT-ONLY RL (CHANGELOG_reasoning_to_text.md Round 17; the user's decision of 2026-11-30: it can skip OCR): the small REINFORCE stage from the chosen text arm
#                                        #   (R2T_ARCH, default trm; its gate 'reasoning_text' must have passed), replaying text rows only, no OCR encoder; weights reasoning_rl_text_*. The RL text sets
#                                        #   (deepscaler, openr1, eurus, bigmath) must be built first: R2T_MIX=v3 R2T_PHASE=rl_text sbatch reasoning_prepare_data.sh; the pre-flight says if they are not.
#   ./reasoning_text_arms.sh cot         # THE READABLE, STEERABLE CHAIN OF THOUGHT (Logs/REASONING_COT_DESIGN.md): a fixed loop of R2T_COT_STEPS (4) steps; the decoder reads each step as a short
#                                        #   thought and the last as the answer; thoughts can be steered by a guide; arm A's rows, start weights and tuned hyper-parameters. Weights
#                                        #   reasoning_cot_text_*. Submit only after sbatch smoke_cot.sh says ALL CHECKS OK. Then sbatch eval_cot.sh (gate cot_readout).
#                                        #   Text-only RL on it: R2T_ARCH=cot sbatch smoke_rl_text.sh, then (ALL CHECKS OK) R2T_ARCH=cot SUBMIT=1 ./reasoning_text_arms.sh rl_text,
#                                        #   then sbatch eval_cot.sh --after-rl (did the trace survive RL?)
#   SUBMIT=1 ./reasoning_text_arms.sh arm_a
#
# The settings below are the ones the local mocks and the cluster mock of 2026-11-10 ran (the decoder keeps writing long text because of the text replay and the worked-solution
# targets, which the cluster fit mock found necessary: without them the decoder lost about 4 nats of long-text cross-entropy, with them about 0.6).
# >>> secrets (load_secrets.sh)
# Credentials, the job-notification address and the cluster paths come from secrets.env (untracked; copy secrets.env.example). Submit from the project folder.
. "${SLURM_SUBMIT_DIR:-$PWD}/load_secrets.sh" 2>/dev/null || true
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
# <<< secrets
STEP="${1:-}"
case "$STEP" in
    tune|arm_a|arm_b|control|trm2|trm3|trm3p|cot|rl_text) ;;
    *) echo "usage: $0 tune|arm_a|arm_b|control|trm2|trm3|trm3p|cot|rl_text   (SUBMIT=1 to submit; see the header)"; exit 2 ;;
esac
cd "$PROJECT_DIR" || exit 1

USER_OVERRIDES=0; [ -n "${R2T_OVERRIDES:-}" ] && USER_OVERRIDES=1
export R2T_MIX=v3
export R2T_INIT_PREFIX="${R2T_INIT_PREFIX:-t2t_stage2_wide-bal_cb}"
export R2T_SELECTOR="${R2T_SELECTOR:-fixed}"
export R2T_TEXT_REPLAY="${R2T_TEXT_REPLAY:-0.25}"
export R2T_TEXT_REPLAY_TAG="${R2T_TEXT_REPLAY_TAG:-wide-bal}"
export R2T_CKPT_EVERY="${R2T_CKPT_EVERY:-100}"
export R2T_EVAL_EVERY="${R2T_EVAL_EVERY:-1000}"
export R2T_OVERRIDES="${R2T_OVERRIDES:-{\"epochs\": 3, \"reward.trajectory_decoder_coef\": 0.5, \"decoder_lr_scale\": 0.1}}"
export R2T_TRM_DEPTH="${R2T_TRM_DEPTH:-2-6}"              # read by the trm2 arm and by the evaluation of its weights only; the other steps ignore them
export R2T_TRM_EVAL_DEPTH="${R2T_TRM_EVAL_DEPTH:-4}"
export R2T_TRM_DEEP_SUP="${R2T_TRM_DEEP_SUP:-0.5}"

case "$STEP" in
    tune)  export R2T_PHASE=trm_text;    SBATCH_ARGS="--gres=gpu:1 --time=08:00:00 --job-name=r2t_tune"; STAGE=tune ;;
    arm_a) export R2T_PHASE=trm_text;    SBATCH_ARGS="--job-name=r2t_trm_text";    STAGE=train ;;
    arm_b) export R2T_PHASE=trmvae_text; SBATCH_ARGS="--job-name=r2t_trmvae_text"; STAGE=train ;;
    control) export R2T_PHASE=dec_text;  SBATCH_ARGS="--job-name=r2t_dec_text";    STAGE=train ;;
    trm2)  export R2T_PHASE=trm2_text;   SBATCH_ARGS="--job-name=r2t_trm2_text";   STAGE=train ;;
    trm3)  export R2T_PHASE=trm3_text;   SBATCH_ARGS="--job-name=r2t_trm3_text";   STAGE=train ;;
    trm3p) export R2T_PHASE=trm3p_text;  SBATCH_ARGS="--job-name=r2t_trm3p_text";  STAGE=train ;;
    cot)   export R2T_PHASE=cot_text;    SBATCH_ARGS="--job-name=r2t_cot_text";    STAGE=train
           export R2T_COT_STEPS="${R2T_COT_STEPS:-4}" R2T_COT_THOUGHT_TOKENS="${R2T_COT_THOUGHT_TOKENS:-48}" R2T_COT_THOUGHT_COEF="${R2T_COT_THOUGHT_COEF:-1.0}" R2T_COT_GUIDE_PROB="${R2T_COT_GUIDE_PROB:-0.5}" R2T_COT_COUNTER_PROB="${R2T_COT_COUNTER_PROB:-0.5}"
           [ "$USER_OVERRIDES" = "1" ] || export R2T_OVERRIDES='{"epochs": 3, "decoder_lr_scale": 0.1}' ;;        # the whole-solution term of the other arms is replaced by the per-step thoughts
    rl_text) export R2T_PHASE=rl_text;   SBATCH_ARGS="--job-name=r2t_rl_text";     STAGE=train
             export R2T_ARCH="${R2T_ARCH:-trm}" R2T_RL_TEXT_FROM=arm
             unset R2T_OVERRIDES ;;                                # the arms' overrides (epochs, worked-solution term, decoder rate) are for the supervised stages; RL reads its own settings
esac

echo "[arms] step $STEP | phase $R2T_PHASE | stage $STAGE | start weights $R2T_INIT_PREFIX | selector $R2T_SELECTOR | overrides $R2T_OVERRIDES"
python3 reasoning_preflight.py --phase "$R2T_PHASE" --stage "$STAGE" || { echo "[arms] the pre-flight check failed: nothing submitted"; exit 1; }

CMD="sbatch $SBATCH_ARGS reasoning_to_text.sh"
if [ "${SUBMIT:-0}" = "1" ]; then
    echo "[arms] $CMD"
    eval "$CMD"
else
    echo "[arms] pre-flight passed. To submit:  SUBMIT=1 $0 $STEP     (this would run: $CMD)"
fi
