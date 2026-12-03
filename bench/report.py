"""Markdown summary of one or more result directories (original.json,
shuffled.json, paraphrased.json as `python -m bench score` writes them —
the lab evaluator's --benchmark output has the same layout)."""

import json
import os

CLASSES = ("clear", "ambiguous", "underspecified", "out_of_scope")


def load_result_dir(path):
    out = {}
    for variant in ("original", "shuffled", "paraphrased"):
        p = os.path.join(path, f"{variant}.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                out[variant] = json.load(f)
    if not out:
        raise FileNotFoundError(f"{path}: no original.json / shuffled.json / paraphrased.json")
    return out


def _block(report):
    return report.get("temperatureScaled") or report["raw"]


def markdown(results, variant="shuffled"):
    """`results`: {name: {variant: report}}. One row per model on the
    chosen variant: mean KL, ECE (clear), then per-class accuracy /
    confidence / defer mass."""
    head = ["model", "benchmark", "T", "mean KL", "ECE clear"]
    for c in CLASSES:
        head += [f"{c} acc", f"{c} conf", f"{c} defer"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, variants in results.items():
        rep = variants.get(variant)
        if not rep:
            continue
        b = _block(rep)
        row = [
            name,
            f"{(rep.get('benchmark') or {}).get('version', '?')}/{variant}",
            f"{rep.get('temperature', 1.0):.2f}",
            f"{b['meanKlToTarget']:.3f}",
            "—" if b.get("eceClear") is None else f"{b['eceClear']:.3f}",
        ]
        for c in CLASSES:
            k = b["byClass"].get(c)
            row += ["—", "—", "—"] if not k else [f"{k['accuracy']:.2f}", f"{k['meanConfidence']:.2f}", f"{k['meanDeferMass']:.2f}"]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)
