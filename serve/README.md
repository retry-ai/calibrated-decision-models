# Decision model sidecar

Serves an exported student over HTTP for a host platform's dispatcher or its
shadow mode. One process, one model.

```bash
# 1. export: merge the LoRA adapter, write model.json (base, temperature, renderer contract)
cd train
python export_model.py --model Qwen/Qwen2.5-1.5B-Instruct --adapter runs/qwen15b-fullv2-shuf \
  --report ../data/stats/bench-v1/qwen15b-fullv2-shuf/shuffled.json --out ../models/dispatcher-v1
# 2. serve
cd ..
python serve/decision_server.py --model models/dispatcher-v1 --port 8090
# 3. prove the served model is the scored model: the harness scores it over HTTP
python -m bench score --benchmark data/benchmark/v1 --adapter http --url http://127.0.0.1:8090/decide \
  --fixed-temperature <T from model.json> --out-dir results/served
python train/compare_reports.py data/stats/bench-v1/qwen15b-fullv2-shuf/shuffled.json results/served/shuffled.json --tol 0.005
```

The served model is the bf16-merged adapter, so its numbers sit a few
thousandths from the lab report (merged weights round differently from
base plus adapter applied on the fly); `--tol 0.005` is the serving gate,
exact equality is the evaluator's own regression gate.

## Contract

`POST /decide` with `{"decision": {...}}` or `{"decisions": [...]}`:

```json
{"message": {"text": "Hei, tarvitsen kopion laskusta 1234", "senderRole": "customer"},
 "capabilities": [{"id": "invoice-copy-3", "name": "Invoice copy", "description": "Fetches a copy of an invoice for a customer."}]}
```

Result per decision: `choice` (a capability id or `defer`), `confidence`
(probability of the choice after the fitted temperature), `deferMass`,
`probs` and `raw` (before temperature) over every slot, `letters`, the
`renderSha256` of the exact text scored, and `model`. The sidecar renders
with a byte-identical port of `scripts/lib/student-prompt.mjs`
(`test_prompt_port.py` proves it against node) and the lab's lettered
option block, so serving sees the same bytes as training — harness
replay by construction.

`POST /decide` with `{"items": [...]}` is the benchmark harness contract
(`bench/README.md`): rendered prompts in, logits out.

The sidecar never acts. The host platform applies its own act / confirm /
defer thresholds to `confidence` and `deferMass`: the model proposes, it
does not decide alone.

### Jev compatibility (partial)

`POST /v1/decisions` or `POST /v1/systemone` accept Typesafe's Jev decision
shape — `{"model", "state", "questions": {qid: {"type", "instructions", "criteria"}}}`
— so a client built against that API can point at this sidecar for the one
shape our model actually decides: a single `choice` question over a string
`state`, `criteria` as an option id → description map, at most 23 options
(the model's lettered-option cap, minus the implicit `defer` slot it always
adds). Response: `{"model", "answers": {qid: {"type": "choice", "choice",
"confidence", "probabilities"}}, "usage"}`.

Not supported yet, and rejected with a 400 rather than silently misread:
`noul` (yes/no) and `score` questions, more than one question per call, and
non-string `state`. This model was trained to route to a capability or
defer, not to answer arbitrary yes/no or scored questions — adding those
would mean training a different head, not just a wire-format shim.

Tests without torch: `python serve/test_server.py`, `python serve/test_prompt_port.py`.
