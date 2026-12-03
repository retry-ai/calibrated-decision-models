#!/usr/bin/env python3
"""Decision model sidecar. Serves an exported student
(train/export_model.py) over HTTP for a host platform's dispatcher
or its shadow mode. One process, one model, one contract.

    python serve/decision_server.py --model ../models/dispatcher-v1 [--port 8090] [--device cuda|cpu]

Endpoints
  GET  /health                    -> {ok, model, base, temperature, device}
  POST /decide  {"decisions": [...]}  one result per decision (see below)
  POST /decide  {"items": [...]}      the benchmark harness contract (bench/README.md):
                                     items carry the rendered prompt + slots; results carry logits
  POST /v1/decisions, /v1/systemone   Jev-shaped compatibility surface (see JEV_SUPPORTED below)

A decision is the structured input the host platform has — nothing rendered:
  {"message": {"text": "...", "senderRole": "customer"},
   "capabilities": [{"id": "quote-request-1", "name": "Quote request", "description": "..."}, ...]}
The sidecar renders it with the student prompt (a byte-identical port of
scripts/lib/student-prompt.mjs) and the lettered options (bench.loader.render),
so training and serving see the same bytes. Result:
  {"choice": "<id>|defer", "confidence": p(choice), "deferMass": p(defer),
   "probs": {"<id>": p, ..., "defer": p}, "raw": {...unscaled...}, "temperature": T, "renderSha256": "..."}

Jev compatibility (partial, by design — see JEV_SUPPORTED): a client built
against Typesafe's Jev decision API (POST .../v1/decisions or .../v1/systemone,
body `{"model", "state", "questions": {qid: {"type", "instructions", "criteria"}}}`)
can point at this sidecar unmodified for the one shape our model actually
decides: a single `choice` question over a string `state`, criteria mapping
option id -> description, at most 23 options (plus the implicit `defer`).
`noul` and `score` questions, multiple questions per call, and non-string
`state` are rejected with a clear 400 rather than silently misread — this
model was trained for capability routing, not arbitrary yes/no or scoring.
"""

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LAB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, LAB)
sys.path.insert(0, os.path.join(LAB, "train"))

from bench.loader import LETTERS, render  # noqa: E402  (torch-free renderer, port of train/common.py)

DEFER_LINE = "none of the above fits, or the message is too vague or ambiguous to choose confidently"


def student_prompt(message_text, sender_role, capabilities):
    """Port of scripts/lib/student-prompt.mjs `studentPrompt` — must stay byte-identical."""
    options = "\n".join(f"- {c['id']}: {c['name']} — {c['description']}" for c in capabilities)
    return (
        "You are the dispatcher of a company's AI assistant. An incoming message must be routed to "
        "exactly one capability, or deferred to a human when nothing fits or the right choice cannot "
        "be determined from the message alone.\n\n"
        f"Message (from a {sender_role}):\n\"{message_text}\"\n\n"
        f"Capabilities:\n{options}\n- defer: {DEFER_LINE}\n\n"
        "Answer with the single best choice."
    )


def decision_record(decision):
    message = decision.get("message") or {}
    caps = decision.get("capabilities") or []
    if not isinstance(caps, list) or not caps:
        raise ValueError("decision needs a non-empty capabilities list")
    for c in caps:
        for k in ("id", "name", "description"):
            if not isinstance(c.get(k), str):
                raise ValueError(f"capability {c!r} needs string {k}")
        if c["id"] == "defer":
            raise ValueError("'defer' is reserved")
    text = message.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("decision.message.text is required")
    role = message.get("senderRole") or "customer"
    return {
        "scenarioId": decision.get("id") or "live",
        "constructionClass": "live",
        "prompt": student_prompt(text, role, caps),
        "options": [c["id"] for c in caps] + ["defer"],
        "target": {},
    }


class Model:
    def __init__(self, path, device=None, max_len=2048):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        manifest_path = os.path.join(path, "model.json")
        self.manifest = {}
        if os.path.exists(manifest_path):
            with open(manifest_path, encoding="utf-8") as f:
                self.manifest = json.load(f)
        self.name = os.path.basename(os.path.normpath(path))
        self.temperature = float(self.manifest.get("temperature", 1.0))
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        self.model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype).to(self.device).eval()
        from heads import DecoderLetterHead

        self.head = DecoderLetterHead(self.model, self.tokenizer, self.device, max_len)
        self.lock = threading.Lock()

    def logits(self, texts, counts):
        with self.lock, self.torch.no_grad():
            out = self.head.logits(texts, counts)
        return [[float(v) for v in l.float().cpu().tolist()] for l in out]


def softmax(values):
    import math

    m = max(values)
    e = [math.exp(v - m) for v in values]
    s = sum(e)
    return [x / s for x in e]


def decide(model, decisions):
    records = [decision_record(d) for d in decisions]
    rendered = [render(r) for r in records]
    logits = model.logits([t for t, _, _ in rendered], [len(s) for _, s, _ in rendered])
    results = []
    for (text, slots, _), lg in zip(rendered, logits):
        raw = softmax(lg)
        scaled = softmax([v / model.temperature for v in lg])
        top = max(range(len(slots)), key=lambda i: scaled[i])
        results.append(
            {
                "choice": slots[top],
                "confidence": scaled[top],
                "deferMass": scaled[-1],
                "probs": dict(zip(slots, scaled)),
                "raw": dict(zip(slots, raw)),
                "letters": dict(zip(slots, LETTERS[: len(slots)])),
                "temperature": model.temperature,
                "renderSha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "model": model.name,
            }
        )
    return results


def harness_items(model, items):
    texts = [it["prompt"] for it in items]
    counts = [len(it["slots"]) for it in items]
    return [{"logits": lg} for lg in model.logits(texts, counts)]


# Jev request shapes this sidecar does not (yet) decide. Listed once so the
# 400 bodies and the module docstring stay honest about the same boundary.
JEV_SUPPORTED = "one 'choice' question over a string 'state', criteria as an id->description map"


def jev_to_decision(payload):
    """Map a Jev-shaped request onto this sidecar's decision shape, or raise
    ValueError naming the unsupported part. Only the subset this model was
    trained for is handled: see JEV_SUPPORTED."""
    state = payload.get("state")
    if not isinstance(state, str) or not state.strip():
        raise ValueError(f"jev: 'state' must be a non-empty string (not yet supported: {JEV_SUPPORTED})")
    questions = payload.get("questions")
    if not isinstance(questions, dict) or len(questions) != 1:
        raise ValueError(f"jev: exactly one question per call is supported (not yet supported: multi-question requests)")
    qid, q = next(iter(questions.items()))
    if not isinstance(q, dict) or q.get("type") != "choice":
        raise ValueError(f"jev: question type {q.get('type') if isinstance(q, dict) else q!r} is not yet supported ({JEV_SUPPORTED})")
    criteria = q.get("criteria")
    if not isinstance(criteria, dict) or not criteria:
        raise ValueError("jev: 'choice' question needs a non-empty 'criteria' id->description map")
    # This model always adds its own 'defer' choice (decision_record reserves
    # the id); a caller's own 'defer' entry, if any, is dropped rather than
    # colliding with it — the two mean the same thing here.
    caps = [{"id": oid, "name": oid, "description": desc} for oid, desc in criteria.items() if oid != "defer"]
    if not caps:
        raise ValueError("jev: 'criteria' needs at least one option besides 'defer' (this model always adds its own)")
    decision = {"message": {"text": state, "senderRole": "customer"}, "capabilities": caps}
    return qid, decision


def jev_decide(model, payload):
    qid, decision = jev_to_decision(payload)
    result = decide(model, [decision])[0]
    return {
        "model": model.name,
        "answers": {
            qid: {
                "type": "choice",
                "choice": result["choice"],
                "confidence": result["confidence"],
                "probabilities": result["probs"],
            }
        },
        "usage": {"input_tokens": None, "output_tokens": 0},
    }


def make_handler(model, log):
    class Handler(BaseHTTPRequestHandler):
        def _json(self, code, body):
            data = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.rstrip("/") in ("/health", ""):
                return self._json(200, {"ok": True, "model": model.name, "base": model.manifest.get("base"), "temperature": model.temperature, "device": model.device, "shape": model.manifest.get("shape", "choose")})
            self._json(404, {"error": "not_found"})

        def do_POST(self):
            path = self.path.rstrip("/")
            if path not in ("/decide", "/v1/decisions", "/v1/systemone"):
                return self._json(404, {"error": "not_found"})
            t0 = time.time()
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                if path in ("/v1/decisions", "/v1/systemone"):
                    body = jev_decide(model, payload)
                elif isinstance(payload.get("items"), list):
                    body = {"results": harness_items(model, payload["items"])}
                elif isinstance(payload.get("decisions"), list):
                    body = {"results": decide(model, payload["decisions"])}
                elif isinstance(payload.get("decision"), dict):
                    body = {"result": decide(model, [payload["decision"]])[0]}
                else:
                    return self._json(400, {"error": "body needs 'decision', 'decisions' or 'items'"})
                body["ms"] = round((time.time() - t0) * 1000, 1)
                self._json(200, body)
            except ValueError as err:
                self._json(400, {"error": str(err)})
            except Exception as err:  # noqa: BLE001
                self._json(500, {"error": f"{type(err).__name__}: {err}"})

        def log_message(self, fmt, *args):
            if log:
                sys.stderr.write(f"{self.address_string()} {fmt % args}\n")

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="exported model dir (train/export_model.py)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    model = Model(args.model, args.device, args.max_len)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(model, not args.quiet))
    print(f"decision model {model.name} ({model.manifest.get('base')}) on {model.device}, T={model.temperature}: http://{args.host}:{args.port}/decide", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
