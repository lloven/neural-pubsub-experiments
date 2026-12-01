"""Section 5 helper 3: cross-domain control traffic per offered and per admitted request, as
scripts.analyze_v2.traffic_summary and campaign_analysis.traffic_per_request count it, on the run's traffic-*.csv.

    python3 -m scripts.analysis.s3_traffic --runs RUNS_CSV [RUNS_CSV ...] GLOB [GLOB ...]

Measured epochs k >= k0 (k0 = max over gen-*.json of floor((t0 + warmup - epoch_t0) / epoch_s)); a row counts when
sender != receiver (CENTRE_DOMAIN third_party, the default), plane != data and kind != /health; messages = such rows
with dir == req; bytes = such rows' bytes (requests and replies); fields_leaf likewise. Per run divided by the run's
offered and admitted counts (RUNS_CSV, by run id). Each GLOB (run directories of one cell) is one output line.
Validation: on DEP E-A W0 rho 1.3 tight seeds 101-110 it reproduces campaign_analysis's E-C_cells DEP row.
"""
import argparse
import csv
import glob
import json
import math
import statistics as st

T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}


def k0(d):
    gs = [json.load(open(p)) for p in glob.glob(f"{d}/gen-*.json")]
    return max(math.floor((g["t0"] + g["warmup"] - g["epoch_t0"]) / g["epoch_s"] + 1e-9) for g in gs)


def traffic(d):
    k, m, b, fl = k0(d), 0, 0, 0
    for p in glob.glob(f"{d}/traffic-*.csv"):
        for r in csv.DictReader(open(p, newline="")):
            if int(r["epoch"]) < k or r["sender"] == r["receiver"] or r["plane"] == "data" or r["kind"] == "/health":
                continue
            m += r["dir"] == "req"
            b += int(r["bytes"])
            fl += int(r["fields_leaf"])
    return m, b, fl


def cell(pattern, runs):
    out = []
    for d in sorted(glob.glob(pattern)):
        rid = d.rstrip("/").split("/")[-1]
        r = runs.get(rid)
        if r is None:
            continue
        m, b, fl = traffic(d)
        off, adm = float(r["offered"]), float(r["admitted"])
        out.append((m / off, b / off, m / adm, b / adm, fl / adm))
    return out


def show(label, xs):
    n = len(xs)
    cols = list(zip(*xs))
    s = " | ".join(f"{name} {st.mean(c):.3f}±{T95.get(n, float('nan')) * st.stdev(c) / math.sqrt(n):.3f}"
                   for name, c in zip(("msgs/offered", "bytes/offered", "msgs/admitted", "bytes/admitted", "leaf fields/admitted"), cols))
    print(f"{label} n{n} {s}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("globs", nargs="+")
    a = ap.parse_args(argv)
    runs = {r["run_id"]: r for p in a.runs for r in csv.DictReader(open(p))}
    for pat in a.globs:
        xs = cell(pat, runs)
        if xs:
            show(pat, xs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
