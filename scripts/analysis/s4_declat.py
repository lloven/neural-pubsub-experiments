"""Section 5 helper 4: offer-to-admission latency of admitted requests in the measured window (t_offered >= t0 +
warmup of the request's generator), from gen-*.jsonl and gen-*.json of each run directory; also the median offered
deadline. Median per run, then mean and range of the per-run medians.

    python3 -m scripts.analysis.s4_declat GLOB [GLOB ...]
"""
import glob
import json
import statistics as st
import sys


def main(argv=None) -> int:
    for pat in (sys.argv[1:] if argv is None else argv):
        meds, dls, fr = [], [], []
        for d in sorted(glob.glob(pat)):
            lat, dl = [], []
            for g in glob.glob(f"{d}/gen-*.json"):
                meta = json.load(open(g))
                t_m = meta["t0"] + meta["warmup"]
                for line in open(g[:-5] + ".jsonl"):
                    r = json.loads(line)
                    if r.get("kind") != "request" or r["t_offered"] < t_m:
                        continue
                    dl.append(r["true_deadline_ms"] / 1000)
                    if r.get("t_admit"):
                        lat.append(r["t_admit"] - r["t_offered"])
            if lat:
                meds.append(st.median(lat))
                dls.append(st.median(dl))
                fr.append(st.median(lat) / st.median(dl))
        if meds:
            print(f"{pat}: runs {len(meds)} median offer-to-admit s: mean {st.mean(meds):.3f} range {min(meds):.3f}-"
                  f"{max(meds):.3f}; median deadline s mean {st.mean(dls):.3f}; ratio mean {st.mean(fr):.3f} range "
                  f"{min(fr):.3f}-{max(fr):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
