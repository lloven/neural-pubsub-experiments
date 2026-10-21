#!/usr/bin/env bash
# One pre-campaign stage on VM1, the command a tmux session runs:
#     scripts/testbed_stage.sh STAGE [scripts.testbed_sequence run arguments...]
# STAGE, in order: smoke, knee (and knee@DELTA, the one fixed-point rerun at the derived Delta), tuning, pilot.
# Writes the stage's rows to $NPS_STAGE_DIR/STAGE.csv unless that file exists (default results/stages); the
# pilot's rows carry the tuned values of $NPS_TUNED (default deploy/tuned.yaml). Runs the driver from the code
# directory with NPS_REMOTE_DIR set to it (the same path on every VM), tees everything to $NPS_LOG_DIR/STAGE.log
# (default ~/nps-v2) and ends the log with the driver's exit code (0 done, 2 stopped).
set -uo pipefail
stage=$1
shift
root=$(cd "$(dirname "$0")/.." && pwd)
py=${PYTHON:-python3.12}
stages=${NPS_STAGE_DIR:-$root/results/stages}
logs=${NPS_LOG_DIR:-$HOME/nps-v2}
export NPS_REMOTE_DIR=${NPS_REMOTE_DIR:-$root}
mkdir -p "$stages" "$logs"
csv=$stages/$stage.csv
log=$logs/$stage.log
cd "$root" || exit 1
base=${stage%%@*}
case $stage in
    tuning) matrix=(--tuning) ;;
    knee@*) matrix=(--stage knee --knee-delta "${stage#*@}") ;;
    pilot) matrix=(--stage pilot --tuned "${NPS_TUNED:-$root/deploy/tuned.yaml}") ;;
    *) matrix=(--stage "$stage") ;;
esac
if [ ! -f "$csv" ]; then
    "$py" -m scripts.experiment_matrix_v2 "${matrix[@]}" --out "$csv" || exit 1
fi
"$py" -m scripts.testbed_sequence run --stage "$base" --matrix "$csv" "$@" 2>&1 | tee -a "$log"
rc=$?
echo "$(date '+%F %T %Z') EXIT $rc" | tee -a "$log"
exit "$rc"
