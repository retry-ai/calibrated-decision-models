"""HTTP contract of the sidecar with a stub model (no torch needed).
python serve/test_server.py"""

import json
import os
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from serve.decision_server import make_handler  # noqa: E402


class StubModel:
    """Scores each slot by keyword overlap with the message; defer gets 0."""

    name = "stub"
    manifest = {"base": "stub-base", "shape": "choose"}
    temperature = 2.0
    device = "cpu"

    def logits(self, texts, counts):
        out = []
        for text, count in zip(texts, counts):
            lines = text.split("\n")
            message = next((l for l in lines if l.startswith('"')), "").lower()
            options = [l for l in lines if len(l) > 2 and l[1] == ")" and l[0].isalpha()][:count]
            scores = []
            for opt in options:
                oid = opt[3:].strip()
                scores.append(0.0 if oid == "defer" else float(sum(1 for w in oid.split("-") if w and w in message)) * 3)
            out.append(scores)
        return out


def post(base, body):
    req = urllib.request.Request(f"{base}/decide", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def main():
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(StubModel(), False))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(f"{base}/health") as r:
            health = json.loads(r.read())
        assert health == {"ok": True, "model": "stub", "base": "stub-base", "temperature": 2.0, "device": "cpu", "shape": "choose"}, health

        decision = {"message": {"text": "please send the invoice copy", "senderRole": "customer"}, "capabilities": [
            {"id": "quote-request", "name": "Quote", "description": "Quotes."},
            {"id": "invoice-copy", "name": "Invoice copy", "description": "Sends invoices."},
        ]}
        code, body = post(base, {"decision": decision})
        assert code == 200, body
        res = body["result"]
        assert res["choice"] == "invoice-copy" and set(res["probs"]) == {"quote-request", "invoice-copy", "defer"}
        assert abs(sum(res["probs"].values()) - 1) < 1e-9 and res["deferMass"] == res["probs"]["defer"]
        assert res["temperature"] == 2.0 and res["letters"] == {"quote-request": "A", "invoice-copy": "B", "defer": "C"}
        assert res["raw"]["invoice-copy"] > res["probs"]["invoice-copy"], "temperature 2 must flatten"
        assert len(res["renderSha256"]) == 64

        code, body = post(base, {"decisions": [decision, decision]})
        assert code == 200 and len(body["results"]) == 2

        # Harness contract: rendered items in, logits out.
        code, body = post(base, {"items": [{"scenarioId": "x", "constructionClass": "clear", "prompt": "\"invoice copy\"\n\nOptions:\nA) invoice-copy\nB) defer\nAnswer:", "slots": ["invoice-copy", "defer"], "letters": ["A", "B"]}]})
        assert code == 200 and body["results"] == [{"logits": [6.0, 0.0]}], body

        for bad, msg in (
            ({"decision": {"message": {"text": ""}, "capabilities": [{"id": "a", "name": "A", "description": "d"}]}}, "message.text"),
            ({"decision": {"message": {"text": "hi"}, "capabilities": []}}, "non-empty capabilities"),
            ({"decision": {"message": {"text": "hi"}, "capabilities": [{"id": "defer", "name": "D", "description": "d"}]}}, "reserved"),
            ({}, "needs"),
        ):
            code, body = post(base, bad)
            assert code == 400 and msg in body["error"], (bad, body)
        # Jev compatibility: a single 'choice' question maps onto the same decide().
        jev_body = {"model": "jev-latest", "state": "please send the invoice copy", "questions": {
            "route": {"type": "choice", "instructions": "route this", "criteria": {
                "quote-request": "Quotes.", "invoice-copy": "Sends invoices.",
            }},
        }}
        for path in ("/v1/decisions", "/v1/systemone"):
            req = urllib.request.Request(f"{base}{path}", data=json.dumps(jev_body).encode(), headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req) as r:
                code, body = r.status, json.loads(r.read())
            assert code == 200, body
            ans = body["answers"]["route"]
            assert ans["type"] == "choice" and ans["choice"] == "invoice-copy", ans
            assert set(ans["probabilities"]) == {"quote-request", "invoice-copy", "defer"}
            assert abs(sum(ans["probabilities"].values()) - 1) < 1e-9
            assert body["model"] == "stub" and body["usage"] == {"input_tokens": None, "output_tokens": 0}

        # a caller's own 'defer' entry is dropped, not treated as a reserved-id collision
        with_own_defer = dict(jev_body, questions={"route": dict(jev_body["questions"]["route"], criteria={
            **jev_body["questions"]["route"]["criteria"], "defer": "none of these",
        })})
        req = urllib.request.Request(f"{base}/v1/decisions", data=json.dumps(with_own_defer).encode(), headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req) as r:
            code, body = r.status, json.loads(r.read())
        assert code == 200 and set(body["answers"]["route"]["probabilities"]) == {"quote-request", "invoice-copy", "defer"}, body

        for bad, msg in (
            ({"model": "jev-latest", "state": "", "questions": {"q": {"type": "choice", "criteria": {"a": "A"}}}}, "non-empty string"),
            ({"model": "jev-latest", "state": "hi", "questions": {}}, "exactly one question"),
            ({"model": "jev-latest", "state": "hi", "questions": {"q1": {"type": "choice", "criteria": {"a": "A"}}, "q2": {"type": "choice", "criteria": {"a": "A"}}}}, "exactly one question"),
            ({"model": "jev-latest", "state": "hi", "questions": {"q": {"type": "noul", "instructions": "urgent?"}}}, "not yet supported"),
            ({"model": "jev-latest", "state": "hi", "questions": {"q": {"type": "score", "criteria": ["lo", "hi"]}}}, "not yet supported"),
            ({"model": "jev-latest", "state": "hi", "questions": {"q": {"type": "choice", "criteria": {}}}}, "non-empty 'criteria'"),
            ({"model": "jev-latest", "state": "hi", "questions": {"q": {"type": "choice", "criteria": {"defer": "catch-all"}}}}, "at least one option besides 'defer'"),
        ):
            req = urllib.request.Request(f"{base}/v1/decisions", data=json.dumps(bad).encode(), headers={"Content-Type": "application/json"}, method="POST")
            try:
                urllib.request.urlopen(req)
                raise AssertionError(f"expected 400 for {bad}")
            except urllib.error.HTTPError as e:
                code, body = e.code, json.loads(e.read())
            assert code == 400 and msg in body["error"], (bad, body)

        print("sidecar contract: health, decision, decisions, harness items, jev compat, validation — ok")
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
