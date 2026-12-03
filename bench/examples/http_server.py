#!/usr/bin/env python3
"""Minimal HTTP endpoint implementing the harness contract (stdlib only).

    python bench/examples/http_server.py --port 8080
    python -m bench score --benchmark data/benchmark/v1 --adapter http \
        --url http://127.0.0.1:8080/decide --out-dir results/keyword-baseline

Request:  {"items": [{"scenarioId", "constructionClass", "prompt", "slots", "letters"}, ...],
           "benchmark": "v1", "variant": "shuffled"}
Response: {"results": [{"probs": [...]} | {"logits": [...]}, ...]}  (one per item, slot order)

The model behind it here is a keyword-overlap heuristic: each capability
slot scores the number of message words that appear in its roster line;
defer gets a constant. Replace `score_item` with a call into your model.
"""

import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, HTTPServer

WORD = re.compile(r"[a-zåäö0-9]+", re.IGNORECASE)


def roster_lines(prompt):
    out = {}
    for line in prompt.split("\n"):
        m = re.match(r"^- ([^:]+): (.*)$", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def message_text(prompt):
    m = re.search(r'Message \(from [^)]*\):\n"(.*?)"\n\nCapabilities:', prompt, re.S)
    return m.group(1) if m else prompt


def score_item(item):
    roster = roster_lines(item["prompt"])
    words = {w.lower() for w in WORD.findall(message_text(item["prompt"])) if len(w) > 3}
    logits = []
    for slot in item["slots"]:
        if slot == "defer":
            logits.append(1.0)
            continue
        line = {w.lower() for w in WORD.findall(roster.get(slot, ""))}
        logits.append(float(len(words & line)))
    return {"logits": logits}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        body = json.dumps({"results": [score_item(it) for it in payload["items"]]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


def serve(host="127.0.0.1", port=8080):
    server = HTTPServer((host, port), Handler)
    return server


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()
    s = serve(a.host, a.port)
    print(f"keyword baseline listening on http://{a.host}:{a.port}/decide")
    s.serve_forever()
