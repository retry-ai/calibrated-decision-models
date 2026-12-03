#!/usr/bin/env python3
"""E1 — calibration per construction class. The study's go/no-go.

Reports per class: mean confidence (max option probability), accuracy
against the label support, defer mass; plus overall ECE. With
--fit-temperature the scalar temperature minimizing NLL on the given val
file is applied and both raw and scaled numbers are reported.

Pass criterion: mean confidence ordered clear > underspecified > ambiguous,
defer mass dominant on out_of_scope.

python eval_calibration.py --model Qwen/Qwen2.5-1.5B-Instruct \
  [--adapter runs/qwen15b-dev] --data ../data/training/soft.dev.test.jsonl \
  [--fit-temperature ../data/training/soft.dev.val.jsonl] \
  --out ../data/stats/e1-calibration.json
"""

import argparse
import json
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import file_sha256, load_soft
from heads import HEADS, DecoderLetterHead, EncoderPairHead, EncoderSlotHead
from shapes import SHAPES, batch_log_probs


def collect_logits(shape, head, rows, batch, rng=None):
    """Raw slot logits per row (temperature is applied later), targets on
    the CPU, and the records for per-class bookkeeping."""
    all_logits, all_targets, all_meta = [], [], []
    with torch.no_grad(), head.autocast():
        for i in range(0, len(rows), batch):
            chunk = rows[i : i + batch]
            texts, counts = [], []
            for r in chunk:
                text, slots, target = shape.render(r, rng)
                texts.append(text)
                counts.append(len(slots))
                all_targets.append(target)
                all_meta.append(r)
            all_logits.extend(head.logits(texts, counts))
    return all_logits, all_targets, all_meta


def metrics(shape, logits_list, targets, meta, temperature):
    per_class = {}
    bins = [[0, 0.0, 0.0] for _ in range(10)]  # count, conf sum, correct sum
    clear_bins = [[0, 0.0, 0.0] for _ in range(10)]
    for logits, target, r in zip(logits_list, targets, meta):
        p = shape.probs(logits.float().cpu() / temperature)
        d = shape.decode(p, target)
        conf, correct, defer_mass, kl = d["confidence"], d["correct"], d["deferMass"], d["kl"]
        c = per_class.setdefault(
            r["constructionClass"], {"n": 0, "conf": 0.0, "acc": 0.0, "defer": 0.0, "kl": 0.0}
        )
        c["n"] += 1
        c["conf"] += conf
        c["acc"] += correct
        c["defer"] += defer_mass
        c["kl"] += kl
        b = min(int(conf * 10), 9)
        bins[b][0] += 1
        bins[b][1] += conf
        bins[b][2] += correct
        if r["constructionClass"] == "clear":
            clear_bins[b][0] += 1
            clear_bins[b][1] += conf
            clear_bins[b][2] += correct
    total = sum(c["n"] for c in per_class.values())
    ece = sum((n / total) * abs(cs / n - as_ / n) for n, cs, as_ in bins if n > 0)
    clear_total = sum(n for n, _, _ in clear_bins)
    ece_clear = (
        sum((n / clear_total) * abs(cs / n - as_ / n) for n, cs, as_ in clear_bins if n > 0)
        if clear_total
        else None
    )
    out = {}
    for k, c in per_class.items():
        out[k] = {
            "n": c["n"],
            "meanConfidence": round(c["conf"] / c["n"], 4),
            "accuracy": round(c["acc"] / c["n"], 4),
            "meanDeferMass": round(c["defer"] / c["n"], 4),
            "meanKlToTarget": round(c["kl"] / c["n"], 4),
        }
    overall_kl = sum(c["kl"] for c in per_class.values()) / total
    return {
        "byClass": out,
        "meanKlToTarget": round(overall_kl, 4),
        "eceClear": round(ece_clear, 4) if ece_clear is not None else None,
        "ece": round(ece, 4),
    }


def fit_temperature(shape, logits_list, targets):
    # Option logits are tiny; fit the scalar on CPU so it works regardless
    # of where the model ran (a CUDA/CPU device mix crashes LBFGS otherwise).
    logits_cpu = [l.float().cpu() for l in logits_list]
    logt = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logt], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        loss = torch.zeros(1)
        for logits, target in zip(logits_cpu, targets):
            logp = shape.log_probs(logits / logt.exp())
            loss = loss + shape.loss(logp, target)
        loss = loss / len(logits_cpu)
        loss.backward()
        return loss

    opt.step(closure)
    return float(logt.exp().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--data", default=None, help="one soft file to score (single-report mode)")
    ap.add_argument("--benchmark", default=None, help="frozen benchmark dir (data/benchmark/vN): scores original, shuffled, paraphrased")
    ap.add_argument("--out-dir", default=None, help="with --benchmark: directory for original.json, shuffled.json, paraphrased.json")
    ap.add_argument("--fit-temperature", default=None, help="val soft file for temperature fit")
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--shape", choices=sorted(SHAPES), default="choose", help="decision shape (shapes.py)")
    ap.add_argument("--head", choices=sorted(HEADS), default="decoder-letters", help="see train_soft.py --head")
    ap.add_argument(
        "--shuffle-seed",
        type=int,
        default=None,
        help="permute option order per row with this seed (defer stays last); omit for roster order",
    )
    args = ap.parse_args()
    if bool(args.data) == bool(args.benchmark):
        ap.error("give exactly one of --data (with --out) or --benchmark (with --out-dir)")
    if args.data and not args.out:
        ap.error("--data needs --out")
    if args.benchmark and not args.out_dir:
        ap.error("--benchmark needs --out-dir")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    shape = SHAPES[args.shape]
    if args.head in ("encoder-slots", "encoder-pairs"):
        # A trained encoder run dir (weights + head.pt); --model alone scores
        # an untrained encoder with a random scorer, which is the base row.
        head = (EncoderPairHead if args.head == "encoder-pairs" else EncoderSlotHead).load(args.adapter or args.model, device, torch.float32, args.max_len)
        head.model.eval()
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.adapter or args.model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
        if args.adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, args.adapter)
        model.eval()
        head = DecoderLetterHead(model, tokenizer, device, args.max_len)

    if args.benchmark:
        import os

        manifest = json.load(open(os.path.join(args.benchmark, "manifest.json"), encoding="utf-8"))
        os.makedirs(args.out_dir, exist_ok=True)
        seed = int(manifest["variants"]["shuffled"]["shuffleSeed"])
        runs = [
            ("original", os.path.join(args.benchmark, "original.jsonl"), None),
            ("shuffled", os.path.join(args.benchmark, "original.jsonl"), seed),
            ("paraphrased", os.path.join(args.benchmark, "paraphrased.jsonl"), seed),
        ]
        for name, data, shuffle_seed in runs:
            out = os.path.join(args.out_dir, f"{name}.json")
            evaluate(shape, head, args, data, shuffle_seed, out, benchmark={"version": manifest["benchmark"], "variant": name, "dataset": manifest["dataset"]})
    else:
        evaluate(shape, head, args, args.data, args.shuffle_seed, args.out)


def evaluate(shape, head, args, data_path, shuffle_seed, out_path, benchmark=None):
    t0 = time.time()
    rows = load_soft(data_path)
    rng = random.Random(shuffle_seed) if shuffle_seed is not None else None
    logits, targets, meta = collect_logits(shape, head, rows, args.batch, rng)

    temperature = 1.0
    if args.fit_temperature:
        vrows = load_soft(args.fit_temperature)
        vrng = random.Random(shuffle_seed + 1) if shuffle_seed is not None else None
        vlogits, vtargets, _ = collect_logits(shape, head, vrows, args.batch, vrng)
        temperature = fit_temperature(shape, vlogits, vtargets)

    raw = metrics(shape, logits, targets, meta, 1.0)
    scaled = metrics(shape, logits, targets, meta, temperature) if temperature != 1.0 else None

    by = (scaled or raw)["byClass"]
    ladder = None
    if all(k in by for k in ("clear", "underspecified", "ambiguous")):
        ladder = (
            by["clear"]["meanConfidence"]
            > by["underspecified"]["meanConfidence"]
            > by["ambiguous"]["meanConfidence"]
        )
    report = {
        "experiment": "E1-calibration",
        "model": args.model,
        "adapter": args.adapter,
        "shape": shape.name,
        "head": head.name,
        "data": data_path,
        "dataSha256": file_sha256(data_path),
        "benchmark": benchmark,
        "records": len(rows),
        "shuffleSeed": shuffle_seed,
        "temperature": round(temperature, 4),
        "raw": raw,
        "temperatureScaled": scaled,
        "confidenceLadderHolds": ladder,
        "durationSec": round(time.time() - t0, 1),
        "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    import os

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({"variant": benchmark["variant"] if benchmark else None, "byClass": by, "ece": (scaled or raw)["ece"], "temperature": report["temperature"], "confidenceLadderHolds": ladder}, indent=2))
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
