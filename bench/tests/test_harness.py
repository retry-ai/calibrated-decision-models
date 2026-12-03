"""python -m unittest discover -s bench/tests -t .   (from research/decision-lab)"""

import hashlib
import json
import math
import os
import random
import shutil
import sys
import tempfile
import threading
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from bench import __main__ as cli  # noqa: E402
from bench.adapters import JevAdapter, UniformAdapter, make_adapter, to_logits  # noqa: E402
from bench.loader import load_benchmark, permute_options, render_item, verify_benchmark  # noqa: E402
from bench.report import markdown  # noqa: E402
from bench.scorer import fit_temperature, score_rows  # noqa: E402

HEADER = (
    "You are the dispatcher of a company's AI assistant. An incoming message must be routed to "
    "exactly one capability, or deferred to a human when nothing fits or the right choice cannot "
    "be determined from the message alone.\n\n"
)
ROSTER = [
    ("quote-request-1", "Quote request — Prepares a price quote for a customer inquiry."),
    ("order-status-2", "Order status — Looks up the status of an existing order."),
    ("invoice-copy-3", "Invoice copy — Fetches a copy of an invoice for a customer."),
    ("complaint-intake-4", "Complaint intake — Registers a customer complaint for follow-up."),
]


def prompt_for(text):
    lines = "\n".join(f"- {oid}: {desc}" for oid, desc in ROSTER)
    return (
        HEADER
        + f'Message (from a customer):\n"{text}"\n\n'
        + f"Capabilities:\n{lines}\n- defer: none of the above fits, or the message is too vague or "
        + "ambiguous to choose confidently\n\nAnswer with the single best choice."
    )


def record(sid, cls, text, target):
    return {
        "scenarioId": sid,
        "orgId": sid.split("-s")[0],
        "constructionClass": cls,
        "prompt": prompt_for(text),
        "options": [oid for oid, _ in ROSTER] + ["defer"],
        "target": target,
    }


ROWS = [
    record("org-1-s1-clear", "clear", "Please send a copy of the invoice for order 42.", {"invoice-copy-3": 1}),
    record("org-1-s2-clear", "clear", "I want to register a complaint about the delivery.", {"complaint-intake-4": 1}),
    record("org-1-s3-ambiguous", "ambiguous", "Order 42: status and a quote for another one?", {"order-status-2": 0.5, "quote-request-1": 0.5}),
    record("org-2-s1-underspecified", "underspecified", "Can you look into my order?", {"order-status-2": 0.5, "defer": 0.5}),
    record("org-2-s2-out_of_scope", "out_of_scope", "Do you sell tractors?", {"defer": 1}),
]


def write_benchmark(dir_, rows, seed=7):
    os.makedirs(dir_, exist_ok=True)
    files = {}
    for name in ("original", "paraphrased"):
        p = os.path.join(dir_, f"{name}.jsonl")
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        files[name] = {"file": f"{name}.jsonl", "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest(), "records": len(rows)}
    by = {}
    for r in rows:
        by[r["constructionClass"]] = by.get(r["constructionClass"], 0) + 1
    manifest = {
        "benchmark": "vtest",
        "dataset": "test",
        "records": len(rows),
        "byClass": by,
        "variants": {"original": files["original"], "shuffled": {"derivedFrom": "original.jsonl", "shuffleSeed": seed}, "paraphrased": files["paraphrased"]},
    }
    with open(os.path.join(dir_, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return dir_


class OracleAdapter:
    """Sees the fixture targets by scenario id — a perfect model."""

    name = "oracle"

    def predict(self, items):
        by_id = {r["scenarioId"]: r for r in ROWS}
        return [{"probs": [by_id[it["scenarioId"]]["target"].get(s, 0.0) for s in it["slots"]]} for it in items]


class HarnessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.bench_dir = write_benchmark(os.path.join(self.tmp, "vtest"), ROWS)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_verify_accepts_intact_and_rejects_tampering(self):
        bench = load_benchmark(self.bench_dir)
        self.assertEqual(verify_benchmark(bench), [])
        with open(os.path.join(self.bench_dir, "original.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(ROWS[0]) + "\n")
        problems = verify_benchmark(load_benchmark(self.bench_dir, verify=False))
        self.assertTrue(any("sha256" in p for p in problems))
        with self.assertRaises(ValueError):
            load_benchmark(self.bench_dir)

    def test_render_matches_student_serialization(self):
        item, target = render_item(ROWS[0])
        self.assertTrue(item["prompt"].endswith("\nAnswer with the single letter of the best option.\nAnswer:"))
        self.assertIn("\n\nOptions:\nA) quote-request-1\nB) order-status-2\n", item["prompt"])
        self.assertEqual(item["slots"][-1], "defer")
        self.assertEqual(item["letters"], ["A", "B", "C", "D", "E"])
        self.assertEqual(target, [0, 0, 1.0, 0, 0])
        self.assertNotIn("target", item)

    def test_shuffle_keeps_defer_last_and_reorders_roster_block(self):
        rng = random.Random(7)
        options, prompt = permute_options(ROWS[0], rng)
        self.assertEqual(options[-1], "defer")
        self.assertEqual(sorted(options), sorted(ROWS[0]["options"]))
        roster_order = [l.split(":")[0][2:] for l in prompt.split("\n") if l.startswith("- ") and not l.startswith("- defer")]
        self.assertEqual(roster_order, options[:-1])
        # deterministic: same seed, same permutation
        self.assertEqual(permute_options(ROWS[0], random.Random(7))[0], options)
        # the seed advances row by row, so the benchmark's shuffled items are reproducible
        bench = load_benchmark(self.bench_dir)
        a = [it["slots"] for it, _ in bench.items("shuffled")]
        b = [it["slots"] for it, _ in bench.items("shuffled")]
        self.assertEqual(a, b)
        self.assertNotEqual(a, [it["slots"] for it, _ in bench.items("original")])

    def test_uniform_scores_log_n(self):
        bench = load_benchmark(self.bench_dir)
        pairs = bench.items("original")
        logits = cli.collect(UniformAdapter(), pairs, 2)
        rep = score_rows(logits, [t for _, t in pairs], [it["constructionClass"] for it, _ in pairs])
        self.assertAlmostEqual(rep["byClass"]["clear"]["meanKlToTarget"], math.log(5), places=4)
        self.assertAlmostEqual(rep["byClass"]["ambiguous"]["meanKlToTarget"], math.log(5) - math.log(2), places=4)
        self.assertAlmostEqual(rep["byClass"]["out_of_scope"]["meanDeferMass"], 0.2, places=4)
        self.assertEqual(rep["byClass"]["clear"]["meanConfidence"], 0.2)
        self.assertFalse(cli.ladder(rep["byClass"]))  # all equal: the strict ladder fails

    def test_oracle_scores_zero_kl_and_ladder(self):
        bench = load_benchmark(self.bench_dir)
        pairs = bench.items("shuffled")
        logits = cli.collect(OracleAdapter(), pairs, 8)
        rep = score_rows(logits, [t for _, t in pairs], [it["constructionClass"] for it, _ in pairs])
        self.assertEqual(rep["meanKlToTarget"], 0.0)
        self.assertEqual(rep["byClass"]["clear"]["accuracy"], 1.0)
        self.assertEqual(rep["byClass"]["ambiguous"]["meanConfidence"], 0.5)
        self.assertEqual(rep["byClass"]["underspecified"]["meanDeferMass"], 0.5)
        self.assertEqual(rep["byClass"]["out_of_scope"]["meanDeferMass"], 1.0)
        self.assertEqual(rep["eceClear"], 0.0)
        self.assertFalse(cli.ladder(rep["byClass"]))  # underspecified 0.5 == ambiguous 0.5: strict ladder fails by construction

    def test_to_logits_validation(self):
        self.assertEqual(len(to_logits({"probs": [0.5, 0.5]}, 2, "x")), 2)
        self.assertEqual(to_logits({"logits": [1, 2]}, 2, "x"), [1.0, 2.0])
        for bad in ({"probs": [1, 0, 0]}, {"probs": [0.5], "logits": [0.5]}, {"probs": [-1, 2]}, {"logits": [float("nan"), 0]}, {}):
            with self.assertRaises(ValueError):
                to_logits(bad, 2, "x")

    def test_temperature_fit_recovers_scale(self):
        rng = random.Random(1)
        targets, logits = [], []
        for _ in range(200):
            k = rng.randrange(4)
            t = [0.85 if i == k else 0.05 for i in range(4)]
            # logits are the target log-probs times 3 (over-confident) → optimum T = 3
            logits.append([3.0 * math.log(ti) for ti in t])
            targets.append(t)
        T = fit_temperature(logits, targets)
        self.assertAlmostEqual(T, 3.0, places=2)

    def test_cli_score_verify_report_with_http_adapter(self):
        sys.path.insert(0, os.path.join(ROOT, "bench", "examples"))
        import http_server

        server = http_server.serve("127.0.0.1", 0)
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            out = os.path.join(self.tmp, "results", "keyword")
            rc = cli.main(["score", "--benchmark", self.bench_dir, "--adapter", "http", "--url", f"http://127.0.0.1:{port}/decide", "--out-dir", out, "--batch", "2"])
            self.assertFalse(rc)
            for variant in ("original", "shuffled", "paraphrased"):
                with open(os.path.join(out, f"{variant}.json"), encoding="utf-8") as f:
                    rep = json.load(f)
                self.assertEqual(rep["benchmark"], {"version": "vtest", "variant": variant, "dataset": "test"})
                self.assertEqual(rep["records"], 5)
                self.assertEqual(rep["shuffleSeed"], None if variant == "original" else 7)
                self.assertIn("byClass", rep["raw"])
            # keyword heuristic gets the two clear rows (invoice / complaint) right
            self.assertEqual(rep["raw"]["byClass"]["clear"]["accuracy"], 1.0)
            self.assertEqual(cli.main(["verify", "--benchmark", self.bench_dir]), 0)
            uni = os.path.join(self.tmp, "results", "uniform")
            cli.main(["score", "--benchmark", self.bench_dir, "--adapter", "uniform", "--out-dir", uni, "--variants", "shuffled", "--fixed-temperature", "2"])
            table = markdown({"keyword": cli.load_result_dir(out), "uniform": cli.load_result_dir(uni)})
            self.assertIn("| keyword | vtest/shuffled |", table)
            self.assertIn("| uniform | vtest/shuffled | 2.00 |", table)
        finally:
            server.shutdown()

    def test_jev_adapter_recovers_criteria_and_state_from_the_rendered_prompt(self):
        """A Jev-shaped endpoint (Clef, or this lab's own sidecar's /v1/decisions)
        never sees the harness's items directly — only `state` and `criteria`
        recovered from the rendered student prompt. Prove the recovery is
        faithful: the stub echoes back exactly what it was asked about."""
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        seen = []

        class JevStub(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                seen.append(payload)
                criteria = payload["questions"]["q"]["criteria"]
                words = {w.lower() for w in payload["state"].split()}
                probs = {}
                for oid, desc in criteria.items():
                    probs[oid] = 1.0 if oid != "defer" and words & {w.lower() for w in desc.split()} else 0.01
                total = sum(probs.values())
                body = json.dumps({"answers": {"q": {"type": "choice", "probabilities": {k: v / total for k, v in probs.items()}}}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), JevStub)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            port = server.server_address[1]
            adapter = JevAdapter(url=f"http://127.0.0.1:{port}/v1/decisions", model="jev-latest")
            items = [render_item(r)[0] for r in ROWS[:2]]  # the two "clear" rows
            results = adapter.predict(items)
            self.assertEqual(len(results), 2)
            for item, result in zip(items, results):
                self.assertEqual(len(result["probs"]), len(item["slots"]))
                self.assertAlmostEqual(sum(result["probs"]), 1.0, places=9)
            # the request actually carried this lab's rosters and message text, not a stub
            self.assertEqual(seen[0]["model"], "jev-latest")
            self.assertEqual(
                seen[0]["questions"]["q"]["criteria"],
                {"quote-request-1": "Prepares a price quote for a customer inquiry.",
                 "order-status-2": "Looks up the status of an existing order.",
                 "invoice-copy-3": "Fetches a copy of an invoice for a customer.",
                 "complaint-intake-4": "Registers a customer complaint for follow-up.",
                 "defer": JevAdapter.DEFER},
            )
            self.assertIn("invoice", seen[0]["state"])
            self.assertIn("complaint", seen[1]["state"])
            # logits (log-probs recovered via to_logits) round-trip through the scorer unchanged
            logits = to_logits(results[0], len(items[0]["slots"]), items[0]["scenarioId"])
            self.assertEqual(len(logits), len(items[0]["slots"]))
        finally:
            server.shutdown()

    def test_fit_temperature_via_cli_uses_val_file(self):
        val = os.path.join(self.tmp, "val.jsonl")
        with open(val, "w", encoding="utf-8") as f:
            for r in ROWS:
                f.write(json.dumps(r) + "\n")
        out = os.path.join(self.tmp, "results", "fit")
        cli.main(["score", "--benchmark", self.bench_dir, "--adapter", "python", "--target", "bench.tests.test_harness:OracleAdapter", "--out-dir", out, "--variants", "original", "--fit-temperature", val])
        with open(os.path.join(out, "original.json"), encoding="utf-8") as f:
            rep = json.load(f)
        self.assertEqual(rep["harness"]["adapter"], "python")
        self.assertGreater(rep["temperature"], 0)
        self.assertIsNotNone(rep["temperatureScaled"])
        self.assertEqual(rep["temperatureScaled"]["meanKlToTarget"], 0.0)  # zero-KL stays zero at any T


if __name__ == "__main__":
    unittest.main()
