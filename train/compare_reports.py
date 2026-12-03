#!/usr/bin/env python3
"""Regression check for the evaluator: two E1 reports must agree on every
number. Timing, timestamps and provenance labels are ignored; anything
else differing is a failure. Exit 1 on the first difference.

    python compare_reports.py A.json B.json            # exact: every number equal
    python compare_reports.py A.json B.json --tol 0.005  # within tolerance: the served
                                                        # (bf16-merged) model against the lab report

With --tol every numeric leaf must agree within the tolerance; the
largest difference and where it sits are printed either way.
"""

import argparse
import json
import sys

IGNORE = {"durationSec", "generatedAt", "data", "dataSha256", "adapter", "model", "shape", "head", "benchmark", "harness", "records", "shuffleSeed", "experiment"}


def leaves(a, b, path=""):
    """Yield (path, a, b) for every comparable leaf; a missing key is a leaf with None."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted((set(a) | set(b)) - IGNORE):
            yield from leaves(a.get(k), b.get(k), f"{path}/{k}")
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            yield from leaves(x, y, f"{path}[{i}]")
    else:
        yield path, a, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--tol", type=float, default=None, help="allowed absolute difference per number (default: exact)")
    args = ap.parse_args()
    a = json.load(open(args.a, encoding="utf-8"))
    b = json.load(open(args.b, encoding="utf-8"))
    worst = (0.0, "")
    for path, x, y in leaves(a, b):
        if isinstance(x, bool) or isinstance(y, bool) or not (isinstance(x, (int, float)) and isinstance(y, (int, float))):
            if x != y:
                print(f"DIFFERENT {path}: {x!r} != {y!r}")
                sys.exit(1)
            continue
        d = abs(float(x) - float(y))
        if d > worst[0]:
            worst = (d, path)
        if args.tol is None and d != 0:
            print(f"DIFFERENT {path}: {x!r} != {y!r}")
            sys.exit(1)
    if args.tol is not None:
        if worst[0] > args.tol:
            print(f"DIFFERENT beyond tolerance {args.tol}: largest gap {worst[0]:.4f} at {worst[1]}")
            sys.exit(1)
        print(f"WITHIN TOLERANCE {args.tol} (largest gap {worst[0]:.4f} at {worst[1] or 'n/a'}; timing and provenance ignored)")
        return
    print("IDENTICAL (all numbers equal; timing and provenance ignored)")


if __name__ == "__main__":
    main()
