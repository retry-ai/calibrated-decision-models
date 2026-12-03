"""Adapters — the model side of the harness.

An adapter is any object with

    predict(items: list[dict]) -> list[dict]

where each input item is what `bench.loader.render_item` builds
(`scenarioId`, `constructionClass`, `prompt`, `slots`, `letters`) and each
output is `{"probs": [...]}` or `{"logits": [...]}` with exactly one value
per slot, in slot order (defer last). Probabilities are normalised; logits
go through a softmax. Temperature scaling is applied on the harness side.

Built-ins: `uniform` (the floor every model must beat), `http` (POST the
batch to an endpoint), `jev` (one POST per item to a Typesafe Jev-shaped
decision API — Cloudflare's Clef included, this lab's own sidecar's
`/v1/decisions` too), `python` (a callable `module:attr` on the path).
Register others in ADAPTERS or pass `--adapter python --target mod:fn`.
"""

import importlib
import json
import math
import re
import urllib.request


class UniformAdapter:
    """Equal mass on every slot. KL to a clear target is log(n)."""

    name = "uniform"

    def __init__(self, **_):
        pass

    def predict(self, items):
        return [{"probs": [1.0 / len(it["slots"])] * len(it["slots"])} for it in items]


class HttpAdapter:
    """POST {"items": [...], "benchmark": ..., "variant": ...} as JSON and
    read {"results": [{"probs": [...]} | {"logits": [...]}, ...]} back, one
    result per item in order. Any HTTP endpoint that scores the lab's
    prompt (or its own rendering of `slots`) plugs in this way — the
    examples/ server is a minimal implementation."""

    name = "http"

    def __init__(self, url=None, timeout=120.0, headers=None, **_):
        if not url:
            raise ValueError("http adapter needs --url")
        self.url = url
        self.timeout = float(timeout)
        self.headers = {"Content-Type": "application/json", **(headers or {})}
        self.context = {}

    def predict(self, items):
        body = json.dumps({"items": items, **self.context}).encode("utf-8")
        req = urllib.request.Request(self.url, data=body, headers=self.headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        results = payload.get("results")
        if not isinstance(results, list) or len(results) != len(items):
            raise ValueError(f"endpoint returned {len(results) if isinstance(results, list) else 'no'} results for {len(items)} items")
        return results


class JevAdapter:
    """One POST per item to an endpoint speaking Typesafe's Jev decision
    shape (`{"state", "questions": {q: {"type": "choice", "criteria"}}}` ->
    `{"answers": {q: {"probabilities": {...}}}}`) — an external baseline
    for a model this lab didn't train, Cloudflare's Clef or another
    Jev-compatible service, or a smoke test against this lab's own sidecar
    at `/v1/decisions`. The harness's items don't carry raw capability
    descriptions (only the rendered student prompt), so `criteria` and the
    message text are recovered from that prompt's fixed layout — the same
    layout `scripts/lib/student-prompt.mjs` and the sidecar's
    `student_prompt()` both produce; a prompt in a different layout fails
    loudly rather than mis-scoring. No batching: the Jev schema is one
    `state` per call, so N items means N requests."""

    name = "jev"
    MESSAGE = re.compile(r'Message \(from [^)]*\):\n"(.*?)"\n\nCapabilities:', re.S)
    CAPABILITY = re.compile(r"^- ([^:\n]+): .*? — (.*)$", re.M)
    DEFER = "none of the above fits, or the message is too vague or ambiguous to choose confidently"

    def __init__(self, url=None, timeout=30.0, model=None, headers=None, **_):
        if not url:
            raise ValueError("jev adapter needs --url")
        self.url = url
        self.timeout = float(timeout)
        self.model = model
        self.headers = {"Content-Type": "application/json", **(headers or {})}

    def _request(self, item):
        state = self.MESSAGE.search(item["prompt"])
        if not state:
            raise ValueError(f"{item['scenarioId']}: could not recover 'state' from the rendered prompt")
        criteria = dict(self.CAPABILITY.findall(item["prompt"]))
        missing = [s for s in item["slots"] if s != "defer" and s not in criteria]
        if missing:
            raise ValueError(f"{item['scenarioId']}: could not recover criteria for {missing} from the rendered prompt")
        if "defer" in item["slots"]:
            criteria["defer"] = self.DEFER
        body = {"state": state.group(1), "questions": {"q": {"type": "choice", "criteria": criteria}}}
        if self.model:
            body["model"] = self.model
        return body

    def predict(self, items):
        results = []
        for item in items:
            req = urllib.request.Request(
                self.url, data=json.dumps(self._request(item)).encode("utf-8"), headers=self.headers, method="POST"
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            probs = payload.get("answers", {}).get("q", {}).get("probabilities")
            if not isinstance(probs, dict):
                raise ValueError(f"{item['scenarioId']}: endpoint returned no answers.q.probabilities")
            results.append({"probs": [float(probs.get(s, 0.0)) for s in item["slots"]]})
        return results


class PythonAdapter:
    """`--target package.module:callable`; the callable takes the item list
    and returns the result list, or is a class whose instances do."""

    name = "python"

    def __init__(self, target=None, **kwargs):
        if not target or ":" not in target:
            raise ValueError("python adapter needs --target module:attr")
        mod, attr = target.split(":", 1)
        obj = getattr(importlib.import_module(mod), attr)
        if isinstance(obj, type):
            obj = obj(**kwargs)
        self.fn = obj.predict if hasattr(obj, "predict") else obj

    def predict(self, items):
        return self.fn(items)


ADAPTERS = {a.name: a for a in (UniformAdapter, HttpAdapter, JevAdapter, PythonAdapter)}


def make_adapter(name, **options):
    if name not in ADAPTERS:
        raise ValueError(f"unknown adapter {name!r}; known: {sorted(ADAPTERS)}")
    return ADAPTERS[name](**options)


def to_logits(result, slot_count, scenario_id):
    """Validate one adapter result and return logits over the slots."""
    if not isinstance(result, dict) or ("probs" in result) == ("logits" in result):
        raise ValueError(f"{scenario_id}: result must carry exactly one of 'probs' or 'logits'")
    key = "probs" if "probs" in result else "logits"
    values = result[key]
    if not isinstance(values, list) or len(values) != slot_count:
        raise ValueError(f"{scenario_id}: {key} has {len(values) if isinstance(values, list) else 'no'} entries for {slot_count} slots")
    values = [float(v) for v in values]
    if any(math.isnan(v) or math.isinf(v) for v in values):
        raise ValueError(f"{scenario_id}: {key} contains NaN/inf")
    if key == "logits":
        return values
    if any(v < 0 for v in values) or sum(values) <= 0:
        raise ValueError(f"{scenario_id}: probs must be non-negative with positive mass")
    s = sum(values)
    return [math.log(max(v / s, 1e-12)) for v in values]
