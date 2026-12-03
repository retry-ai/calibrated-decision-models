# Decision benchmark harness

Score any model on a frozen benchmark version without the lab's training
stack. Standard library only; the training code under `train/` is not
imported.

```bash
cd research/decision-lab
python -m bench verify --benchmark data/benchmark/v1
python -m bench score  --benchmark data/benchmark/v1 --adapter uniform --out-dir results/uniform
python bench/examples/http_server.py --port 8080 &          # the contract, as a keyword baseline
python -m bench score  --benchmark data/benchmark/v1 --adapter http \
    --url http://127.0.0.1:8080/decide --out-dir results/keyword --fit-temperature data/training/soft.fullv2.val.jsonl
python -m bench report results/uniform results/keyword      # markdown table, shuffled variant
python -m unittest discover -s bench/tests -t .              # harness tests (no model needed)
```

## What the harness owns

- **Loader** (`bench/loader.py`): reads `data/benchmark/vN/`, checks every
  file hash, count and the 1:1 paraphrase coverage against the manifest,
  and renders each row exactly as the lab's student sees it (lettered
  options, `defer` last, prompt ending in `Answer:`). The `shuffled`
  variant is not a file: it is the permutation `permute_options` produces
  for the manifest's seed, advanced row by row in file order. That code is
  a port of `train/common.py` and must stay identical to it.
- **Scorer** (`bench/scorer.py`): the lab evaluator's metrics on plain
  floats — per construction class mean confidence, accuracy against the
  label support, defer mass, KL(target ‖ p); overall ECE and clear-class
  ECE; optional scalar temperature fitted on a validation file. Same keys
  and rounding as `train/eval_calibration.py`, so a harness report works
  with `train/compare_reports.py`, `aggregate_reports.py` and the paper.
- **Report** (`bench/report.py`): one markdown row per result directory.

## What an adapter owns

An adapter turns a batch of items into probabilities (or logits) over each
item's slots:

```
item   = {"scenarioId", "constructionClass", "prompt", "slots", "letters"}
result = {"probs": [...]}  or  {"logits": [...]}      # one value per slot, slot order, defer last
```

The target never reaches the adapter. `prompt` is the canonical student
text; a model is free to ignore it and render `slots` its own way, as long
as the returned vector is in slot order. Built-ins:

| adapter | use |
|---|---|
| `uniform` | the floor: KL to a clear target is log(n) |
| `http` | POST `{"items": [...], "benchmark", "variant"}` to `--url`, read `{"results": [...]}` back |
| `python` | `--target module:callable` (a function over the item list, or a class with `predict`) |
| `python --target bench.adapters.lab:LabAdapter` | the lab's own heads (needs torch); `--option model=… adapter=… head=…` |

`bench/examples/http_server.py` is a complete endpoint in forty lines.

## Reporting a number

Score on a frozen version with verification on (the default), under the
`shuffled` variant, with a temperature fitted on the dataset's validation
split and never on the benchmark rows; report the version and the
shuffle seed. A result directory has `original.json`, `shuffled.json`,
`paraphrased.json`; the `paraphrased` variant is the E8 gate (a model that
learned the generator's phrasing rather than the decision drops there).

The regression proof for the harness itself is the lab adapter: scoring
the canonical model through `bench` and through `eval_calibration.py
--benchmark` must agree to the fourth decimal (float64 here, float32
there; the temperature fit is golden-section here, LBFGS there).
