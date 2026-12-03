#!/usr/bin/env python3
"""Export a trained student for serving: merge the LoRA adapter into the
base weights, save weights + tokenizer, and write model.json — the
serving manifest (base, adapter manifest, fitted temperature, shape,
renderer contract). The sidecar (serve/decision_server.py) loads the
directory as-is.

python export_model.py --model Qwen/Qwen2.5-1.5B-Instruct --adapter runs/qwen15b-fullv2-shuf \
  --report ../data/stats/bench-v1/qwen15b-fullv2-shuf/shuffled.json --out ../models/dispatcher-v1
"""

import argparse
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import LETTERS, letter_token_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="base model id")
    ap.add_argument("--adapter", required=True, help="LoRA run dir (with manifest.json)")
    ap.add_argument("--report", default=None, help="evaluation report whose fitted temperature the server applies")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    args = ap.parse_args()

    from peft import PeftModel

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    tokenizer = AutoTokenizer.from_pretrained(args.adapter)
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    os.makedirs(args.out, exist_ok=True)
    merged.save_pretrained(args.out, safe_serialization=True)
    tokenizer.save_pretrained(args.out)

    # The serving contract depends on every option letter being one token.
    letter_token_ids(tokenizer, len(LETTERS))

    adapter_manifest = {}
    mp = os.path.join(args.adapter, "manifest.json")
    if os.path.exists(mp):
        with open(mp, encoding="utf-8") as f:
            adapter_manifest = json.load(f)
    temperature = 1.0
    report = None
    if args.report:
        with open(args.report, encoding="utf-8") as f:
            rep = json.load(f)
        temperature = float(rep.get("temperature", 1.0))
        report = {"path": args.report, "benchmark": rep.get("benchmark"), "temperature": temperature, "meanKlToTarget": (rep.get("temperatureScaled") or rep.get("raw", {})).get("meanKlToTarget")}
    manifest = {
        "kind": "decision-model",
        "shape": "choose",
        "head": "decoder-letters",
        "base": args.model,
        "adapter": os.path.abspath(args.adapter),
        "adapterManifest": adapter_manifest,
        "temperature": temperature,
        "report": report,
        "dtype": args.dtype,
        "renderer": {"version": 2, "contract": "bench.loader.render — prompt + lettered options, defer last, 'Answer:' suffix; scored on the option-letter tokens"},
        "exportedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(os.path.join(args.out, "model.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"merged model + tokenizer + model.json -> {args.out} (temperature {temperature})")


if __name__ == "__main__":
    main()
