#!/bin/bash
#SBATCH --mail-type=end,fail
#SBATCH --job-name=build_wide
#SBATCH --output=build_wide_slurm-%j.out
#SBATCH --error=build_wide_slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --qos=dcs-48hr

# Build the dataset of the wider text_to_text stage 2 (CHANGELOG_text_to_text.md, Round 28; plan of 2026-10-24). One job per ARM; each reads the
# finished 'long' dataset (never modifies it), downloads and filters the new sources, and writes its own tagged files on scratch:
#
#   ARM=escape  (default)  tag 'wide'      the text layer on: characters the tokenizer lacks are written with ones it has (text_escape.py)
#   ARM=raw                tag 'wide-raw'  the same rows, text as it is: the control that measures what the layer is worth
#   ARM=digits             tag 'wide-dig'  layer on plus one token per digit (the digit-splitting A/B arm)
#   ARM=full               tag 'wide-full' (Round 29) the layer on, and EVERY row of each source that fits: no row caps (the first three tags
#                          took 40,000 of Orca-Math's 200,035 rows and 10,000 of XSum's 204,045), longer target caps (Orca 512 instead of 192,
#                          which also kept only about a third of Orca's rows; GSM8K 256, MATH 384, Dolly 256, ECQA 256, XSum 64) and MATH
#                          levels 1 to 5 instead of 1 to 3. About 430,000 stage-2 rows and 50 million target tokens against 85,000 and 6.
#                          The caps are recorded in the dataset meta, so the later stages adopt them. Plan for 2 to 3 hours of download
#                          and filtering: sbatch --time=08:00:00 tools/build_wide_dataset.sh
#
#   ARM=clean              tag 'wide-clean' (Round 39) the PAPER-SAFE build: ARM=full's data, layer and caps, but only sources whose card license the gate
#                          accepts with no switch. Default sources gsm8k,orca_math,math_l1_3,dolly_ctx,qasc,arc,ecqa,cnn_dailymail (qasc, CC BY 4.0, and
#                          cnn_dailymail, Apache-2.0, stand in for sciq and xsum). The license switches are CLEARED for this arm, so a source that needs
#                          one (sciq, xsum, esnli_expl) stops the build; when it finishes, tools/check_wide_licenses.py prints each source's license and the
#                          job fails (exit 3) if any decision is not 'ok'. Plan for 3 to 4 hours:  ARM=clean sbatch --time=08:00:00 tools/build_wide_dataset.sh
#
#   ARM=core               tag 'wide-core' (Round 42) 'wide-clean' WITHOUT cnn_dailymail (DROP_SOURCES, default cnn_dailymail), made by FILTERING the finished
#                          wide-clean files (tools/derive_wide_dataset.py), not by building again: every other row, its train / validation split and its order are exactly
#                          wide-clean's, so a decoder trained on this tag and cc (trained on wide-clean) are compared on the SAME validation rows. (A second build would
#                          re-split dolly_ctx, ecqa, gsm8k, math_l1_3, orca_math and qasc: the splitter walks the sources with one random generator, so removing a source
#                          shifts it for those after it.) No download, no GPU work: about 5 minutes, sbatch --time=01:00:00. Needs ARM=clean to have run
#                          (SOURCE_TAG, default wide-clean). Ends with tools/check_wide_licenses.py like ARM=clean.
#
#   ARM=bal                tag 'wide-bal' (Round 44) the BALANCED mix of stage 2 (Logs/STAGE2_WIDE_DATASETS.md): wide-clean without cnn_dailymail plus eight sources for the groups that were
#                          missing next to the math: dolly_open (dolly rows without a context), oasst1, quartz, squad_v2, hotpot_qa, ruletaker, strategyqa, ultrachat (NEW_SOURCES).
#                          ONE job, three steps: (1) build the new sources alone as tag 'wide-newsrc' (skipped when it exists; downloads, the license switches are CLEARED), (2) derive
#                          wide-bal = wide-clean minus DROP_SOURCES plus the sources of wide-newsrc (tools/derive_wide_dataset.py --add-from: every old row, its split and its order are
#                          wide-clean's, so the new decoder is compared with cc on the SAME validation rows; the new sources bring their own), (3) tools/check_wide_licenses.py (exit 3 unless
#                          all fifteen sources are 'ok'). Needs ARM=clean to have run. Plan for 2 to 4 hours:  ARM=bal sbatch --time=08:00:00 tools/build_wide_dataset.sh
#
#   sbatch tools/build_wide_dataset.sh                                      the escape arm, every wide source
#   ARM=raw sbatch tools/build_wide_dataset.sh
#   DRY_RUN=1 ./build_wide_dataset.sh                                 print what it would run (login node), change nothing
#
# Licenses (read from each dataset card and recorded in compiled_<tag>.meta.json): MIT, Apache-2.0, CC BY(-SA) and CDLA-sharing sources need
# nothing. Two decisions are YOURS and are refused until you set them, because the cards say:
#   sciq         CC BY-NC 3.0 (non-commercial)            -> T2T_ALLOW_NONCOMMERCIAL=1 (research use)
#   esnli_expl   no license on the card                   -> T2T_ALLOW_UNVERIFIED_LICENSE=esnli_expl
#   xsum         license 'unknown' on the card            -> T2T_ALLOW_UNVERIFIED_LICENSE=xsum
# T2T_WIDE_SOURCES=gsm8k,orca_math,... builds a subset (default: all eleven; ARM=clean: the eight license-clean ones). A source that cannot be built
# stops the job before anything is written. For a paper, use ARM=clean: the sciq and xsum lines above apply to the other arms only.
# (e-SNLI's download currently fails on the cluster, so the builds so far used T2T_WIDE_SOURCES=gsm8k,orca_math,math_l1_3,dolly_ctx,sciq,arc,ecqa,xsum.)
#   ARM=full T2T_WIDE_SOURCES=gsm8k,orca_math,math_l1_3,dolly_ctx,sciq,arc,ecqa,xsum T2T_ALLOW_NONCOMMERCIAL=1 T2T_ALLOW_UNVERIFIED_LICENSE=xsum \
#       sbatch --time=08:00:00 tools/build_wide_dataset.sh
#   T2T_ALLOW_NONCOMMERCIAL=1 T2T_ALLOW_UNVERIFIED_LICENSE=esnli_expl,xsum sbatch tools/build_wide_dataset.sh
#
# The first three arms keep the same rows (the digit arm can lose a few more whose digit-split form does not fit its larger cap). A tag that already
# has a compiled dataset is left alone. Afterwards the stage-2 jobs need only T2T_RUN_TAG=<tag>: the dataset records what it extends and which
# text-layer setting it uses (submit_stage2_variants.sh with RUN_TAG=<tag> STAGE1_FROM=long). No tokens are used or stored here.

# >>> secrets (load_secrets.sh)
# Credentials, the job-notification address and the cluster paths come from secrets.env (untracked; copy secrets.env.example). Submit from the project folder.
. "${SLURM_SUBMIT_DIR:-$PWD}/load_secrets.sh" 2>/dev/null || true
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
# <<< secrets
ENV_BIN="${ENV_BIN:-${CONDA_ENVS:?CONDA_ENVS is not set (copy secrets.env.example to secrets.env)}/mulEnv/bin}"
SCRATCH="${T2T_SCRATCH_DIR:-${CLUSTER_SCRATCH:?CLUSTER_SCRATCH is not set (copy secrets.env.example to secrets.env)}/}"
BASE_TAG="${BASE_TAG:-long}"
ARM="${ARM:-escape}"
DRY_RUN="${DRY_RUN:-0}"
CLEAN=""
CORE=""
BAL=""
SOURCE_TAG="${SOURCE_TAG:-wide-clean}"          # ARM=core / ARM=bal: the finished tag it is filtered from
DROP_SOURCES="${DROP_SOURCES:-cnn_dailymail}"   # ARM=core / ARM=bal: the wide sources left out
NEWSRC_TAG="${NEWSRC_TAG:-wide-newsrc}"         # ARM=bal: the tag the new sources are built into first
NEW_SOURCES="${NEW_SOURCES:-dolly_open,oasst1,quartz,squad_v2,hotpot_qa,ruletaker,strategyqa,ultrachat}"     # ARM=bal: the sources added (Round 44)

case "$ARM" in
    escape) TAG="wide";      ESCAPE=1; DIGITS=""; FULL="" ;;
    raw)    TAG="wide-raw";  ESCAPE=0; DIGITS=""; FULL="" ;;
    digits) TAG="wide-dig";  ESCAPE=1; DIGITS=1;  FULL="" ;;
    full)   TAG="wide-full"; ESCAPE=1; DIGITS=""; FULL=1 ;;
    clean)  TAG="wide-clean"; ESCAPE=1; DIGITS=""; FULL=1; CLEAN=1 ;;
    core)   TAG="wide-core";  ESCAPE=1; DIGITS=""; FULL=1; CLEAN=1; CORE=1 ;;
    bal)    TAG="wide-bal";   ESCAPE=1; DIGITS=""; FULL=1; CLEAN=1; BAL=1 ;;
    *) echo "ARM must be escape, raw, digits, full, clean, core or bal (got '$ARM')"; exit 2 ;;
esac
DATA="${SCRATCH%/}/text_to_text_data"

[ -f "$PROJECT_DIR/training_scripts/text_to_text.py" ] || { echo "Error: $PROJECT_DIR/training_scripts/text_to_text.py not found"; exit 2; }
if [ -n "$CORE" ] || [ -n "$BAL" ]; then NEEDED_TAG="$SOURCE_TAG"; else NEEDED_TAG="$BASE_TAG"; fi
for f in "train_${NEEDED_TAG}.csv" "val_${NEEDED_TAG}.csv"; do
    [ -f "$DATA/$f" ] || { echo "Error: $DATA/$f is missing: the dataset '$NEEDED_TAG' must exist first${CORE:+ (run ARM=clean first)}${BAL:+ (run ARM=clean first)}"; exit 2; }
done
if [ -f "$DATA/compiled_${TAG}.csv" ]; then
    echo "$DATA/compiled_${TAG}.csv already exists: nothing to build for tag '$TAG' (delete the tagged files yourself to rebuild)."
    exit 0
fi
[ -x "$ENV_BIN/python" ] || [ "$DRY_RUN" = "1" ] || { echo "Error: training environment not found at $ENV_BIN"; exit 2; }

if [ -n "$CLEAN" ]; then
    if [ -n "$BAL" ]; then export T2T_WIDE_SOURCES="$NEW_SOURCES"          # the new sources only: ARM=bal builds them as their own tag first
    elif [ -z "$CORE" ]; then export T2T_WIDE_SOURCES="${T2T_WIDE_SOURCES:-gsm8k,orca_math,math_l1_3,dolly_ctx,qasc,arc,ecqa,cnn_dailymail}"; fi
    unset T2T_ALLOW_NONCOMMERCIAL T2T_ALLOW_UNVERIFIED_LICENSE        # ARM=clean admits only what the gate accepts with no switch (ARM=core filters a clean tag)
fi
if [ -n "$CORE" ]; then
    echo "Arm $ARM -> tag $TAG: '$SOURCE_TAG' without $DROP_SOURCES (filtered from its finished files, nothing is downloaded or built again)"
elif [ -n "$BAL" ]; then
    echo "Arm $ARM -> tag $TAG: '$SOURCE_TAG' without $DROP_SOURCES plus $NEW_SOURCES (built as tag $NEWSRC_TAG when it does not exist, then appended with the old rows and splits unchanged)"
else
    echo "Arm $ARM -> tag $TAG (extends $BASE_TAG), text layer: escape=$ESCAPE digits=${DIGITS:-0}, every row that fits: ${FULL:-0}, sources: ${T2T_WIDE_SOURCES:-all eleven}"
fi
[ -n "$CORE" ] || [ -n "$BAL" ] || echo "MATH levels: ${T2T_MATH_LEVELS:-default (1 to 5 with ARM=full, otherwise 1 to 3)}"
echo "License switches: T2T_ALLOW_NONCOMMERCIAL=${T2T_ALLOW_NONCOMMERCIAL:-unset}  T2T_ALLOW_UNVERIFIED_LICENSE=${T2T_ALLOW_UNVERIFIED_LICENSE:-unset}"

export T2T_RUN_TAG="$TAG" T2T_EXTEND_FROM="$BASE_TAG" T2T_TEXT_ESCAPE="$ESCAPE"
[ -z "$BAL" ] || export T2T_RUN_TAG="$NEWSRC_TAG"          # ARM=bal: the build step writes the tag of the new sources; the derive step writes $TAG
if [ -n "$DIGITS" ]; then export T2T_TEXT_ESCAPE_DIGITS=1; else unset T2T_TEXT_ESCAPE_DIGITS; fi
if [ -n "$FULL" ]; then export T2T_WIDE_FULL=1; else unset T2T_WIDE_FULL; fi
unset T2T_EPOCH_WINDOWS
unset T2T_INPUT_LEN_OVERRIDES T2T_STAGE2_TAG T2T_STAGE1_TAG
if [ "$DRY_RUN" = "1" ]; then
    if [ -n "$CORE" ]; then
        echo "[dry run] cd $PROJECT_DIR && $ENV_BIN/python -u tools/derive_wide_dataset.py $DATA $SOURCE_TAG $TAG --drop $DROP_SOURCES"
    elif [ -n "$BAL" ]; then
        if [ -f "$DATA/compiled_${NEWSRC_TAG}.csv" ] && [ -f "$DATA/train_${NEWSRC_TAG}.csv" ] && [ -f "$DATA/val_${NEWSRC_TAG}.csv" ]; then
            echo "[dry run] step 1 skipped: tag $NEWSRC_TAG exists"
        else
            echo "[dry run] step 1: cd $PROJECT_DIR && $ENV_BIN/python -u training_scripts/text_to_text.py --prepare_data_only   (T2T_RUN_TAG=$NEWSRC_TAG T2T_WIDE_SOURCES=$NEW_SOURCES, the Round 44 loaders)"
        fi
        echo "[dry run] step 2: $ENV_BIN/python -u tools/derive_wide_dataset.py $DATA $SOURCE_TAG $TAG --drop $DROP_SOURCES --add-from $NEWSRC_TAG"
    else
        echo "[dry run] cd $PROJECT_DIR && $ENV_BIN/python -u training_scripts/text_to_text.py --prepare_data_only   (with the T2T_* variables above)"
    fi
    [ -z "$CLEAN" ] || echo "[dry run] then: $ENV_BIN/python tools/check_wide_licenses.py $DATA $TAG   (exit 3 unless every wide source is license-clean)"
    exit 0
fi

module purge
module load gcc
export http_proxy=http://proxy:8888
export https_proxy=http://proxy:8888
export HTTP_PROXY=http://proxy:8888
export HTTPS_PROXY=http://proxy:8888
export OMP_NUM_THREADS=4
export HF_HUB_HTTP_TIMEOUT=300
export REQUESTS_TIMEOUT=300
export PATH="$ENV_BIN:$PATH"
cd "$PROJECT_DIR" || { echo "Error: cannot cd to $PROJECT_DIR"; exit 2; }
echo "Python executable: $(which python)"
if [ -n "$CORE" ]; then
    python -u tools/derive_wide_dataset.py "$DATA" "$SOURCE_TAG" "$TAG" --drop "$DROP_SOURCES"
    EXIT_CODE=$?
elif [ -n "$BAL" ]; then
    EXIT_CODE=0
    if [ -f "$DATA/compiled_${NEWSRC_TAG}.csv" ] && [ -f "$DATA/train_${NEWSRC_TAG}.csv" ] && [ -f "$DATA/val_${NEWSRC_TAG}.csv" ]; then
        echo "Step 1 skipped: tag $NEWSRC_TAG already exists in $DATA"
    else
        python -u training_scripts/text_to_text.py --prepare_data_only       # T2T_RUN_TAG is $NEWSRC_TAG and T2T_WIDE_SOURCES the new sources (set above)
        EXIT_CODE=$?
    fi
    if [ "$EXIT_CODE" = "0" ]; then
        python -u tools/derive_wide_dataset.py "$DATA" "$SOURCE_TAG" "$TAG" --drop "$DROP_SOURCES" --add-from "$NEWSRC_TAG"
        EXIT_CODE=$?
    fi
else
    python -u training_scripts/text_to_text.py --prepare_data_only
    EXIT_CODE=$?
fi
if [ "$EXIT_CODE" = "0" ] && [ -n "$CLEAN" ]; then
    python tools/check_wide_licenses.py "$DATA" "$TAG"        # prints each source's license; exit 3 if any decision is not 'ok'
    EXIT_CODE=$?
fi
echo "build_wide_dataset finished with exit code $EXIT_CODE"
exit $EXIT_CODE
