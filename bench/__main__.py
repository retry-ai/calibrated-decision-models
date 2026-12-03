"""CLI: score | verify | report. See bench/__init__.py."""

import argparse
import json
import os
import sys
import time

from .adapters import ADAPTERS, make_adapter, to_logits
from .loader import VARIANTS, load_benchmark, load_soft, render_item, verify_benchmark
from .report import load_result_dir, markdown
from .scorer import fit_temperature, ladder, score_rows

HARNESS_VERSION = "1"


def collect(adapter, items, batch, context=None):
    if context is not None and hasattr(adapter, "context"):
        adapter.context = context
    logits = []
    for i in range(0, len(items), batch):
        chunk = items[i : i + batch]
        results = adapter.predict([it for it, _ in chunk])
        if len(results) != len(chunk):
            raise ValueError(f"adapter returned {len(results)} results for {len(chunk)} items")
        for (it, _), res in zip(chunk, results):
            logits.append(to_logits(res, len(it["slots"]), it["scenarioId"]))
    return logits


def score_variant(bench, variant, adapter, args):
    t0 = time.time()
    pairs = bench.items(variant)
    logits = collect(adapter, pairs, args.batch, {"benchmark": bench.version, "variant": variant})
    targets = [t for _, t in pairs]
    classes = [it["constructionClass"] for it, _ in pairs]
    raw = score_rows(logits, targets, classes, 1.0)
    scaled = None
    if args.temperature != 1.0:
        scaled = score_rows(logits, targets, classes, args.temperature)
    by = (scaled or raw)["byClass"]
    return {
        "experiment": "E1-calibration",
        "harness": {"version": HARNESS_VERSION, "adapter": adapter.name, "options": args.adapter_options},
        "model": args.name,
        "adapter": None,
        "shape": "choose",
        "head": f"adapter:{adapter.name}",
        "data": bench.file(variant),
        "dataSha256": bench.manifest["variants"]["paraphrased" if variant == "paraphrased" else "original"]["sha256"],
        "benchmark": {"version": bench.version, "variant": variant, "dataset": bench.dataset},
        "records": len(pairs),
        "shuffleSeed": None if variant == "original" else bench.shuffle_seed,
        "temperature": round(args.temperature, 4),
        "raw": raw,
        "temperatureScaled": scaled,
        "confidenceLadderHolds": ladder(by),
        "durationSec": round(time.time() - t0, 1),
        "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def cmd_score(args):
    bench = load_benchmark(args.benchmark, verify=not args.no_verify)
    adapter = make_adapter(args.adapter, **args.adapter_options)
    os.makedirs(args.out_dir, exist_ok=True)
    args.temperature = 1.0
    if args.fit_temperature:
        vrows = load_soft(args.fit_temperature)
        import random

        vrng = random.Random(bench.shuffle_seed + 1)
        vpairs = [render_item(r, vrng) for r in vrows]
        vlogits = collect(adapter, vpairs, args.batch, {"benchmark": bench.version, "variant": "temperature-fit"})
        args.temperature = fit_temperature(vlogits, [t for _, t in vpairs])
    elif args.fixed_temperature is not None:
        args.temperature = float(args.fixed_temperature)
    variants = args.variants or list(VARIANTS)
    for variant in variants:
        report = score_variant(bench, variant, adapter, args)
        out = os.path.join(args.out_dir, f"{variant}.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        b = report["temperatureScaled"] or report["raw"]
        print(json.dumps({"variant": variant, "byClass": b["byClass"], "meanKlToTarget": b["meanKlToTarget"], "ece": b["ece"], "temperature": report["temperature"], "confidenceLadderHolds": report["confidenceLadderHolds"]}, indent=2))
        print(f"-> {out}")


def cmd_verify(args):
    bench = load_benchmark(args.benchmark, verify=False)
    problems = verify_benchmark(bench)
    m = bench.manifest
    print(f"{m['benchmark']} ({m.get('dataset')}): {m['records']} records, shuffle seed {bench.shuffle_seed}, byClass {json.dumps(m['byClass'])}")
    if problems:
        for p in problems:
            print(f"  FAIL {p}")
        return 1
    print("  intact: hashes, counts and paraphrase coverage match the manifest")
    return 0


def cmd_report(args):
    results = {}
    for d in args.dirs:
        results[os.path.basename(os.path.normpath(d))] = load_result_dir(d)
    print(markdown(results, args.variant))


def parse_options(pairs):
    out = {}
    for kv in pairs or []:
        if "=" not in kv:
            raise SystemExit(f"--option expects key=value, got {kv!r}")
        k, v = kv.split("=", 1)
        out[k] = v
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bench")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("score", help="score an adapter on a frozen benchmark")
    s.add_argument("--benchmark", required=True, help="frozen benchmark dir (data/benchmark/vN)")
    s.add_argument("--adapter", choices=sorted(ADAPTERS), default="uniform")
    s.add_argument("--url", help="http adapter endpoint")
    s.add_argument("--target", help="python adapter module:attr")
    s.add_argument("--option", action="append", help="extra adapter option key=value", default=[])
    s.add_argument("--name", default=None, help="model name recorded in the report")
    s.add_argument("--out-dir", required=True)
    s.add_argument("--batch", type=int, default=8)
    s.add_argument("--variants", nargs="*", choices=VARIANTS, default=None)
    s.add_argument("--fit-temperature", default=None, help="soft val file: fit a scalar temperature on it first")
    s.add_argument("--fixed-temperature", default=None, help="apply this temperature instead of fitting")
    s.add_argument("--no-verify", action="store_true", help="skip manifest hash verification (never for a reported number)")

    v = sub.add_parser("verify", help="check a frozen benchmark against its manifest")
    v.add_argument("--benchmark", required=True)

    r = sub.add_parser("report", help="markdown table from result dirs")
    r.add_argument("dirs", nargs="+")
    r.add_argument("--variant", choices=VARIANTS, default="shuffled")

    args = ap.parse_args(argv)
    if args.cmd == "score":
        args.adapter_options = parse_options(args.option)
        if args.url:
            args.adapter_options["url"] = args.url
        if args.target:
            args.adapter_options["target"] = args.target
        args.name = args.name or (args.url or args.target or args.adapter)
        return cmd_score(args)
    if args.cmd == "verify":
        return cmd_verify(args)
    return cmd_report(args)


if __name__ == "__main__":
    sys.exit(main() or 0)
