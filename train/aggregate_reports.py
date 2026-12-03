#!/usr/bin/env python3
"""Aggregate several E1 reports (e.g. seeds of one recipe on one benchmark
variant) into mean / min / max / sd per metric, in the same nested shape,
so the paper can cite {{stat:<file>.temperatureScaled.byClass.ambiguous.accuracy.mean}}.

    python aggregate_reports.py --out ../data/stats/bench-v1/seeds-fullv2-shuf.json \
        ../data/stats/bench-v1/qwen15b-fullv2-shuf/shuffled.json \
        ../data/stats/bench-v1/qwen15b-fullv2-shuf-s43/shuffled.json \
        ../data/stats/bench-v1/qwen15b-fullv2-shuf-s44/shuffled.json
"""

import argparse
import json
import math
import os


def stats(values):
    n = len(values)
    mean = sum(values) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else 0.0
    return {"mean": round(mean, 4), "min": round(min(values), 4), "max": round(max(values), 4), "sd": round(sd, 4), "n": n}


def merge(nodes):
    first = nodes[0]
    if isinstance(first, dict):
        return {k: merge([nd[k] for nd in nodes]) for k in first if all(isinstance(nd, dict) and k in nd for nd in nodes)}
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        return stats([float(nd) for nd in nodes])
    if isinstance(first, bool):
        return {"all": all(nodes), "any": any(nodes), "n": len(nodes)}
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("reports", nargs="+")
    args = ap.parse_args()
    reports = [json.load(open(p, encoding="utf-8")) for p in args.reports]
    keys = ["records", "temperature", "raw", "temperatureScaled", "confidenceLadderHolds"]
    out = {k: merge([r[k] for r in reports]) for k in keys if all(k in r and r[k] is not None for r in reports)}
    # Raw-versus-scaled mean KL per report: does the fitted temperature help?
    out["scaledMinusRawMeanKl"] = stats([r["temperatureScaled"]["meanKlToTarget"] - r["raw"]["meanKlToTarget"] for r in reports if r.get("temperatureScaled")])
    out["sources"] = [{"adapter": r.get("adapter"), "benchmark": r.get("benchmark"), "dataSha256": r.get("dataSha256")} for r in reports]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    ms = out["temperatureScaled"]["meanKlToTarget"]
    print(f"{len(reports)} reports: scaled mean KL {ms['mean']} (min {ms['min']}, max {ms['max']}, sd {ms['sd']}) -> {args.out}")


if __name__ == "__main__":
    main()
