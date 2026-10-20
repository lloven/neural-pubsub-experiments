#!/usr/bin/env bash
# Multi-process local smoke of the v2 arms on the laptop (12-PLAN V4c next): brokers, workers, one inference
# server per VM (tiny model) and two edge generators as processes on 127.0.0.1, then the replay gates V-1, V-2,
# V-6 and the inference gate per arm. Every process it starts is stopped before it exits. See
# scripts/local_smoke_v2.py; e.g. scripts/local_smoke_v2.sh --arms DEP,EXA --epochs 20
set -u
cd "$(dirname "$0")/.." || exit 1
# HiGHS (the replay's W*(F) solver) writes progress lines to stdout; the per-arm JSON and the table pass.
python -m scripts.local_smoke_v2 "$@" | grep -v --line-buffered '^HighsMipSolverData'
exit "${PIPESTATUS[0]}"
