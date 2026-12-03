#!/usr/bin/env python3
"""Distill the decision student: LoRA/QLoRA, KL loss on option-letter logits
against the construction-class target distributions.

python train_soft.py --model Qwen/Qwen2.5-1.5B-Instruct \
  --train ../data/training/soft.dev.train.jsonl \
  --val   ../data/training/soft.dev.val.jsonl \
  --out   runs/qwen15b-dev [--qlora] [--epochs 3] [--lr 1e-4] [--batch 8]
"""

import argparse
import json
import os
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import collapse_hard, file_sha256, load_soft
from heads import HEADS, DecoderLetterHead, EncoderPairHead, EncoderSlotHead
from shapes import SHAPES, batch_log_probs


def batched_loss(shape, head, batch, rng=None):
    """Mean over the batch of the shape's loss — the v1 objective, now
    selected by target shape (losses.py) instead of written inline."""
    logps, targets = batch_log_probs(shape, head, batch, rng)
    loss = 0.0
    for logp, target in zip(logps, targets):
        loss = loss + shape.loss(logp, target)
    return loss / len(batch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--qlora", action="store_true", help="4-bit base (needs bitsandbytes)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--warmup", type=float, default=0.1, help="encoder heads: warmup fraction of total steps (linear warmup, linear decay)")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N training and validation rows (overfit smoke test)")
    ap.add_argument("--shape", choices=sorted(SHAPES), default="choose", help="decision shape (shapes.py)")
    ap.add_argument(
        "--head",
        choices=sorted(HEADS),
        default="decoder-letters",
        help="decoder-letters = causal LM + LoRA on option-letter logits (v1); encoder-pairs = bidirectional encoder, one sequence per candidate scored at the first token (E3, recommended); encoder-slots = single sequence, linear scorer on option markers (did not learn in the first run, kept for the record)",
    )
    ap.add_argument(
        "--targets",
        choices=["soft", "hard"],
        default="soft",
        help="soft = construction distributions (default); hard = one-hot on the deterministic SFT choice (ablation)",
    )
    ap.add_argument("--collapse-seed", type=int, default=42, help="seed of the split tie-break under --targets hard")
    ap.add_argument(
        "--shuffle",
        action="store_true",
        help="randomise option order per row and epoch (defer stays last); validation uses a fixed permutation",
    )
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # TF32 matmuls: the fp32 encoder path is several times faster on
    # Ampere+ with no measurable effect on the numbers.
    torch.set_float32_matmul_precision("high")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    if args.head in ("encoder-slots", "encoder-pairs"):
        # Full fine-tune of a small encoder; no LoRA, no quantisation. Use a
        # lower --lr than the decoder default (3e-5 is a sensible start).
        from heads import load_encoder

        # fp32 for the small encoder: a full fine-tune with AdamW in pure bf16
        # loses precision in the update, and 150M params fit easily.
        model = load_encoder(args.model, torch.float32).to(device)
        head = (EncoderPairHead if args.head == "encoder-pairs" else EncoderSlotHead)(model, tokenizer, device, args.max_len)
        trainable = sum(p.numel() for p in head.parameters() if p.requires_grad)
        print(f"{head.name} head: trainable params: {trainable:,}", flush=True)
    else:
        model_kwargs = {"torch_dtype": dtype}
        if args.qlora:
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
            )
        model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
        if not args.qlora:
            model = model.to(device)
        if args.qlora:
            from peft import prepare_model_for_kbit_training

            model = prepare_model_for_kbit_training(model)
        lora = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            task_type="CAUSAL_LM",
            target_modules="all-linear",
        )
        model = get_peft_model(model, lora)
        model.print_trainable_parameters()
        head = DecoderLetterHead(model, tokenizer, device, args.max_len)
    shape = SHAPES[args.shape]
    train_rows = load_soft(args.train)
    val_rows = load_soft(args.val)
    if args.limit:
        train_rows = train_rows[: args.limit]
        val_rows = val_rows[: args.limit]
    if args.targets == "hard":
        # Same rows, same loss function (KL to a one-hot is cross-entropy):
        # the only change is the target. Validation stays hard too, so the
        # checkpoint rule sees what the model was trained on.
        train_rows = [collapse_hard(r, args.collapse_seed) for r in train_rows]
        val_rows = [collapse_hard(r, args.collapse_seed) for r in val_rows]
    opt = torch.optim.AdamW(list(head.parameters()) if args.head.startswith("encoder-") else model.parameters(), lr=args.lr)
    # Encoder full fine-tune: linear warmup then linear decay (the BERT
    # recipe); a cold AdamW step at full lr on a 150M encoder knocks the
    # pretrained features out before the scorer has a signal. The decoder
    # LoRA path is untouched.
    sched = None
    if args.head.startswith("encoder-"):
        steps_per_epoch = (len(train_rows) + args.batch - 1) // args.batch
        total_steps = max(1, steps_per_epoch * args.epochs)
        warm = max(1, int(args.warmup * total_steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total_steps - s) / max(1, total_steps - warm))
        )
    os.makedirs(args.out, exist_ok=True)

    t0 = time.time()
    history = []
    best_val = float("inf")
    best_epoch = 0
    for epoch in range(args.epochs):
        model.train()
        random.shuffle(train_rows)
        # A fresh permutation per row per epoch; validation sees one fixed
        # permutation so epochs are comparable.
        train_rng = random.Random(args.seed * 1000 + epoch) if args.shuffle else None
        total = 0.0
        steps = 0
        for i in range(0, len(train_rows), args.batch):
            batch = train_rows[i : i + args.batch]
            with head.autocast():
                loss = batched_loss(shape, head, batch, train_rng)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            total += loss.item()
            steps += 1
            if steps % 10 == 0 or args.limit:
                print(f"epoch {epoch + 1} step {steps}: loss {total / steps:.4f} ({time.time() - t0:.0f}s)", flush=True)
        model.eval()
        val_rng = random.Random(args.seed) if args.shuffle else None
        with torch.no_grad(), head.autocast():
            vloss = sum(
                batched_loss(shape, head, val_rows[i : i + args.batch], val_rng).item()
                for i in range(0, len(val_rows), args.batch)
            ) / max(1, (len(val_rows) + args.batch - 1) // args.batch)
        history.append({"epoch": epoch + 1, "trainKl": total / max(steps, 1), "valKl": vloss})
        # Keep the best-validation checkpoint, not the last: small datasets
        # overfit within an epoch or two and the final epoch is often worse.
        saved = ""
        if vloss < best_val:
            best_val = vloss
            best_epoch = epoch + 1
            if args.head in ("encoder-slots", "encoder-pairs"):
                head.save(args.out)
            else:
                model.save_pretrained(args.out)
                tokenizer.save_pretrained(args.out)
            saved = " (checkpoint saved)"
        print(
            f"epoch {epoch + 1}: train KL {total / max(steps, 1):.4f} | val KL {vloss:.4f}{saved}",
            flush=True,
        )

    manifest = {
        "bestEpoch": best_epoch,
        "bestValKl": best_val,
        "stage": "07-train-soft",
        "model": args.model,
        "shape": shape.name,
        "head": head.name,
        "targetShape": shape.target_shape,
        "qlora": args.qlora,
        "epochs": args.epochs,
        "lr": args.lr,
        "warmup": args.warmup if args.head.startswith("encoder-") else None,
        "limit": args.limit,
        "batch": args.batch,
        "loraR": args.lora_r,
        "seed": args.seed,
        "shuffle": args.shuffle,
        "targets": args.targets,
        "hardCollapse": (
            {
                "rule": "option → itself; option_or_defer → area capability; split → optionIds[0] if hash32(scenarioId, seed) < 0.5 else optionIds[1]; defer → defer",
                "seed": args.collapse_seed,
            }
            if args.targets == "hard"
            else None
        ),
        "trainFile": args.train,
        "trainSha256": file_sha256(args.train),
        "valFile": args.val,
        "valSha256": file_sha256(args.val),
        "trainRecords": len(train_rows),
        "valRecords": len(val_rows),
        "history": history,
        "durationSec": round(time.time() - t0, 1),
        "device": device,
    }
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"adapter + manifest -> {args.out}")


if __name__ == "__main__":
    main()
