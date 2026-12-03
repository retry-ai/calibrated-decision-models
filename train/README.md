# decision-lab / train

The Python half: distill a small decision model from the exported training
data and measure the E1 calibration curve — the study's go/no-go.

The Node pipeline (../scripts) produces `../data/training/soft.*.jsonl`
with option-distribution targets from the construction classes. Training
minimizes KL against those targets over **option-letter logits**: each
scenario is rendered with lettered options (defer always included), and the
model is scored on the single letter it would answer — one forward pass per
example, restricted softmax over the letter tokens. The student therefore
learns *distributions*, not just answers: clear → 1.0, underspecified →
0.5 area/0.5 defer, ambiguous → 0.5/0.5, out-of-scope → defer.

## Setup (Windows/Linux, NVIDIA GPU)

```bash
cd research/decision-lab/train
python -m venv .venv && . .venv/bin/activate   # Windows cmd: .venv\Scripts\activate.bat
pip install -r requirements.txt
```

PowerShell: `.venv\Scripts\Activate.ps1` (if scripts are blocked, once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`). Or skip
activation and call the venv's interpreter directly, which works in any
shell: `.venv\Scripts\python.exe train_soft.py …`.

`bitsandbytes` (4-bit QLoRA) is only needed for students ≳7B on a 24 GB
card; smaller students train fine as plain LoRA in bf16 — omit `--qlora`.

## Shape registry

`shapes.py` holds the decision shapes (`choose` today; `noul`, `score`,
`compare` register beside it), `heads.py` the model-side logit extraction
(`DecoderLetterHead` today; an encoder slot head plugs in with the same
`(texts, slot_counts) -> logits` interface), `losses.py` one loss per
target shape. `train_soft.py` and `eval_calibration.py` take `--shape`
and never see which architecture they run. Regression gate for any change
here: re-score the canonical adapter and compare against the frozen report
with `compare_reports.py`; every number must be equal.

E3 encoder rung: the same records, targets, shuffling and metrics with a
bidirectional encoder instead of a decoder. `encoder-pairs` encodes one
sequence per candidate (prompt + "Candidate: <id>") and scores the first
token, the standard multiple-choice formulation; `encoder-slots` (one
sequence, scorer on option markers) is kept for the record; its first
run coincided with the memory spill described below and is unreported.
Full fine-tune, fp32 weights, bf16 forward. Result on benchmark-v1
(shuffled): mean KL 0.38 against the 1.5B decoder's 0.29, ladder holds,
sixteen minutes on a 3090.

```bash
python train_soft.py --head encoder-pairs --model answerdotai/ModernBERT-base \
  --train ../data/training/soft.fullv2.train.jsonl --val ../data/training/soft.fullv2.val.jsonl \
  --out runs/modernbert-pairs-fullv2-shuf --shuffle --lr 3e-5 --batch 4
python eval_calibration.py --head encoder-pairs --model runs/modernbert-pairs-fullv2-shuf \
  --benchmark ../data/benchmark/v1 --fit-temperature ../data/training/soft.fullv2.val.jsonl \
  --out-dir ../data/stats/bench-v1/modernbert-pairs-fullv2-shuf
```

## Commands

```bash
# Baseline before any training — is calibration even absent?
python eval_calibration.py --model Qwen/Qwen2.5-1.5B-Instruct \
  --data ../data/training/soft.dev.test.jsonl --out ../data/stats/e1-base.json

# Train (LoRA; add --qlora for 4-bit on big students)
python train_soft.py --model Qwen/Qwen2.5-1.5B-Instruct \
  --train ../data/training/soft.dev.train.jsonl \
  --val   ../data/training/soft.dev.val.jsonl \
  --out   runs/qwen15b-dev

# E1: calibration per construction class, with temperature fit on val
python eval_calibration.py --model Qwen/Qwen2.5-1.5B-Instruct \
  --adapter runs/qwen15b-dev \
  --data ../data/training/soft.dev.test.jsonl \
  --fit-temperature ../data/training/soft.dev.val.jsonl \
  --out ../data/stats/e1-calibration.json
```

Option-order randomisation (v2 §2.1): `--shuffle` on training permutes the
capability options per row and epoch (`defer` stays last; the prompt's
capability lines move with the letters), so the student cannot learn letter
priors or positions. Evaluate a shuffled student with `--shuffle-seed 7`
(any fixed seed) so the eval permutation is reproducible.

E8, the recipe-vs-decision gate (v2 §2.2): paraphrase the test split with a
third model family, then evaluate the same adapter on it. The ladder must
survive:

```bash
node ../scripts/04b-paraphrase.mjs --dataset full --split test \
  --endpoint http://127.0.0.1:1234/v1 --model <neither Gemma nor Qwen> --concurrency 4
python eval_calibration.py --model Qwen/Qwen2.5-1.5B-Instruct --adapter runs/qwen15b-full-shuf \
  --data ../data/training/soft.full.test.para.jsonl --shuffle-seed 7 \
  --fit-temperature ../data/training/soft.full.val.jsonl --out ../data/stats/e1-paraphrase.json
```

Frozen benchmarks: `node ../scripts/freeze-benchmark.mjs --dataset full --version v1`
copies the test split and its paraphrase into `data/benchmark/v1/` with
hashes; a version is never overwritten. Score any adapter on all three
variants at once, so a later regeneration is compared on the same rows:

```bash
python eval_calibration.py --model Qwen/Qwen2.5-1.5B-Instruct --adapter runs/qwen15b-full-shuf \
  --benchmark ../data/benchmark/v1 --fit-temperature ../data/training/soft.full.val.jsonl \
  --out-dir ../data/stats/bench-v1/qwen15b-full-shuf
```

Seeds: train the same recipe with `--seed 43`, `--seed 44`, score each on
the frozen benchmark, then `python aggregate_reports.py --out
../data/stats/bench-v1/seeds-fullv2-shuf.json <the three shuffled.json>`
writes mean/min/max/sd per metric in the report's shape for the paper.

Hard-label ablation: `--targets hard` trains the same rows with one-hot
targets (the SFT export's deterministic choice; split tie-break by
`hash32(scenarioId, seed)`, recorded in the manifest). Everything else
identical, so the difference to the soft run is the distribution target
alone. Evaluate it on the soft files as usual; KL is always to the
construction target.

`e1-calibration.json` reports, per construction class: mean confidence
(max option probability), accuracy against the label support, defer mass,
and overall ECE — before and after temperature scaling. **The pass
criterion:** mean confidence must order clear > underspecified > ambiguous,
with defer mass dominant on out-of-scope. If that ladder does not appear,
the headline claim fails (and we say so).

Model notes: any causal HF checkpoint works (`--model`) as long as its
tokenizer gives each option letter one token (`common.py` refuses
otherwise). Gemma weights on Hugging Face are license-gated — accept the
terms once with your HF account and `huggingface-cli login`. Qwen
checkpoints are ungated and make good first students. Keep
teacher/generator and student families distinct where possible: the
scenarios were written by Gemma 4, so a Gemma student (E2B included)
inherits its family's phrasing of "clear" versus "ambiguous" and its
numbers need the cross-family test split next to them (E3 in the paper).

E3 ladder, same data and objective, one table:

```bash
for m in Qwen/Qwen2.5-0.5B-Instruct google/gemma-4-e2b-it Qwen/Qwen2.5-1.5B-Instruct; do
  python train_soft.py --model $m --train ../data/training/soft.full.train.jsonl \
    --val ../data/training/soft.full.val.jsonl --out runs/$(basename $m)-full
done
python train_soft.py --model Qwen/Qwen2.5-7B-Instruct --qlora ...   # 24 GB card
```

Mobile-class students (0.5B–2B) are in the ladder for the size-frontier
result, not because the platform needs them: the dispatcher is served
on-premises. Check the Gemma 4 E2B model id on Hugging Face before running;
it is the effective-2B mobile checkpoint with per-layer embeddings.

All runs write a manifest next to the adapter (`runs/<name>/manifest.json`)
with model, data hashes, hyperparameters, and durations — same discipline
as the Node stages.

### Encoder smoke test

Before a full encoder run, prove the path learns at all: 32 rows, 15
epochs, high lr. The loss must fall well below 1.0 (memorisation); if it
sits near 1.5 the bug is in the code path, not the data or the model.

```bash
python train_soft.py --head encoder-pairs --model answerdotai/ModernBERT-base \
  --train ../data/training/soft.fullv2.train.jsonl --val ../data/training/soft.fullv2.val.jsonl \
  --out runs/smoke-pairs --shuffle --limit 32 --epochs 15 --lr 1e-4 --batch 8
```

Encoder heads warm up linearly over `--warmup` (default 10 %) of the
steps and decay to zero; the decoder LoRA path keeps its constant lr.
ModernBERT's reference torch.compile is switched off (variable-length
batches recompile on every new padded length). The encoder forward runs
under bf16 autocast (weights and AdamW in fp32): full fp32 attention at
48 sequences per step needs more than 24 GB.

Windows: the NVIDIA driver's default "CUDA sysmem fallback" turns an
out-of-memory into a silent 50× slowdown (dedicated memory full, shared
GPU memory climbing in Task Manager). Set "CUDA - Sysmem Fallback Policy"
to "Prefer No Sysmem Fallback" in the NVIDIA Control Panel so OOM raises
instead.

### Memory on large-vocabulary students

The decoder head projects only the answer position (the inner decoder's
hidden state at the last non-pad token through the output embedding),
never the full `[batch, length, vocab]` logits tensor — for Gemma's 262k
vocabulary that tensor alone spilled a 24 GB card at batch 8. Set
`TF_FULL_LOGITS=1` to force the original full-logits path when checking
that the two agree (`compare_reports.py`).
