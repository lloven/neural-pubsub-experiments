#!/usr/bin/env bash
# One pre-campaign stage on VM1, the command a tmux session runs:
#     scripts/testbed_stage.sh STAGE [scripts.testbed_sequence run arguments...]
# STAGE, in order: smoke, knee (and knee@DELTA, the one fixed-point rerun at the derived Delta, B1 only), kappa, tuning, pilot,
# campaign (the right-sized testbed rows at --epoch-s, kappa.yaml and tuned.yaml, seeded order; also writes campaign.order.yaml),
# scaleout (the E-S rows, each on its host VM, at their own Delta, kappa.yaml and tuned.yaml, each shape at rho x its
# lambda*_shape per edge from deploy/scaleout_lambda.yaml; also writes scaleout.order.yaml), strengthen (development
# seeds, full length: DEP, MKT0 and DEPF at W0 rho 1.3, and over a kappa sweep at rho 1.5, at --epoch-s, kappa.yaml and
# tuned.yaml), rebase (evaluation seeds, full length: DEPF, the deployed posted rule, as the twin of every campaign DEP
# row bar the E-D rows already run, the E-B ablations on DEPF, and DEPF and MKT0 over kappa 1 and 2 at W0 rho 1.5 (E-K),
# at --epoch-s, kappa.yaml for the rows without their own, and tuned.yaml; also writes rebase.order.yaml), binding
# (E-P, evaluation seeds, full length: DEPR, DEP, B1 and EXA at W0 rho 0.8 and 1.3 at kappa.yaml's kappa_bind, at
# --epoch-s and tuned.yaml; also writes binding.order.yaml), extension (evaluation seeds, full length: E-R, DEPR and EXA
# at W0 rho 1.3 with every WAN pair at 2 and 80 ms, and the E-B ablations DEPR-SPLIT0 and DEPR-SL on DEPR's E-B cell
# and seeds, at --epoch-s, kappa.yaml and tuned.yaml; also writes extension.order.yaml).
# Writes the stage's rows to $NPS_STAGE_DIR/STAGE.csv unless that file exists (default results/stages); the kappa
# rows (DEPR at cap 20, every development seed) run at the driver's --epoch-s over $NPS_KAPPA_GRID (default
# experiment_matrix_v2.KAPPA_GRID); the tuning and pilot rows carry
# the driver's explicit --kappa, else that of $NPS_KAPPA (default deploy/kappa.yaml, refused if missing), and the pilot's the tuned values of
# $NPS_TUNED (default deploy/tuned.yaml). Every argument after STAGE goes to the driver: a wrapper script around
# this one must forward its own "$@" (an unforwarded --dry-run starts a real stage). Runs the driver from the code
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
argval() {  # the value of driver option $1 in the remaining arguments ("--opt v" or "--opt=v")
    local want=$1
    shift
    while [ $# -gt 0 ]; do
        case $1 in "$want") echo "${2:-}"; return ;; "$want"=*) echo "${1#*=}"; return ;; esac
        shift
    done
}
kappa=$(argval --kappa "$@")  # an explicit driver --kappa builds the tuning and pilot rows at it, else kappa.yaml
if [ -n "$kappa" ]; then kappa_file=(--kappa "$kappa"); else kappa_file=(--kappa-file "${NPS_KAPPA:-$root/deploy/kappa.yaml}"); fi
case $stage in
    tuning) matrix=(--tuning --epoch-s "$(argval --epoch-s "$@")" "${kappa_file[@]}") ;;
    knee@*) matrix=(--stage knee --knee-delta "${stage#*@}") ;;
    kappa) matrix=(--stage kappa --epoch-s "$(argval --epoch-s "$@")" ${NPS_KAPPA_GRID:+--kappa-grid $NPS_KAPPA_GRID}) ;;
    scaleout) matrix=(--stage scaleout --tuned "${NPS_TUNED:-$root/deploy/tuned.yaml}" "${kappa_file[@]}") ;;
    binding) matrix=(--stage binding --epoch-s "$(argval --epoch-s "$@")" --tuned "${NPS_TUNED:-$root/deploy/tuned.yaml}" --kappa-file "${NPS_KAPPA:-$root/deploy/kappa.yaml}") ;;
    pilot|campaign|strengthen|rebase|extension) matrix=(--stage "$stage" --epoch-s "$(argval --epoch-s "$@")" --tuned "${NPS_TUNED:-$root/deploy/tuned.yaml}" "${kappa_file[@]}") ;;
    *) matrix=(--stage "$stage") ;;
esac
if [ ! -f "$csv" ]; then
    "$py" -m scripts.experiment_matrix_v2 "${matrix[@]}" --out "$csv" || exit 1
fi
"$py" -m scripts.testbed_sequence run --stage "$base" --matrix "$csv" "$@" 2>&1 | tee -a "$log"
rc=$?
echo "$(date '+%F %T %Z') EXIT $rc" | tee -a "$log"
exit "$rc"
