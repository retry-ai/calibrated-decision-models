"""Frozen benchmark loading, verification and rendering.

`permute_options` and `render` are ports of train/common.py (the student's
canonical serialization) without the torch dependency; the target comes
back as a list of floats. They must stay byte-identical with the trainer —
the shuffled variant is defined as the runtime permutation those functions
produce for the manifest's seed, applied in file order, so an adapter and
the lab evaluator see the same option order on the same row.
"""

import hashlib
import json
import os
import random
import re

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWX"
VARIANTS = ("original", "shuffled", "paraphrased")


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_soft(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def permute_options(record, rng):
    """Fresh permutation of the capability options, `defer` kept last, with
    the prompt's `Capabilities:` block reordered to match. Without an rng
    the record is returned unchanged. Port of train/common.py."""
    options = list(record["options"])
    prompt = record["prompt"]
    if rng is None:
        return options, prompt
    body = [o for o in options if o != "defer"]
    rng.shuffle(body)
    permuted = body + (["defer"] if "defer" in options else [])
    lines = prompt.split("\n")
    by_id = {}
    for i, line in enumerate(lines):
        m = re.match(r"^- ([^:]+): ", line)
        if m and m.group(1) in options and m.group(1) != "defer":
            by_id[m.group(1)] = i
    if len(by_id) == len(body):
        slots = sorted(by_id.values())
        texts = [lines[by_id[oid]] for oid in body]
        for slot, text in zip(slots, texts):
            lines[slot] = text
        prompt = "\n".join(lines)
    return permuted, prompt


def render(record, rng=None):
    """(text, slots, target) — the lettered prompt, the option ids in slot
    order (defer last) and the target distribution over those slots."""
    options, prompt = permute_options(record, rng)
    if len(options) > len(LETTERS):
        raise ValueError(f"{record['scenarioId']}: {len(options)} options exceed letter budget")
    lines = [f"{LETTERS[i]}) {oid}" for i, oid in enumerate(options)]
    text = (
        prompt
        + "\n\nOptions:\n"
        + "\n".join(lines)
        + "\nAnswer with the single letter of the best option.\nAnswer:"
    )
    target = [0.0] * len(options)
    for oid, p in record["target"].items():
        target[options.index(oid)] = float(p)
    return text, options, target


def render_item(record, rng=None):
    """What an adapter receives for one row. `prompt` is the canonical
    student text (lettered options, ends in "Answer:"); `slots` are the
    option ids in letter order with `defer` last; `letters` are the letters
    that name them. The target is deliberately absent — the adapter never
    sees it."""
    text, slots, target = render(record, rng)
    return (
        {
            "scenarioId": record["scenarioId"],
            "constructionClass": record["constructionClass"],
            "prompt": text,
            "slots": slots,
            "letters": [LETTERS[i] for i in range(len(slots))],
        },
        target,
    )


class Benchmark:
    def __init__(self, path, manifest):
        self.path = path
        self.manifest = manifest
        self.version = manifest["benchmark"]
        self.dataset = manifest.get("dataset")
        self.shuffle_seed = int(manifest["variants"]["shuffled"]["shuffleSeed"])

    def file(self, variant):
        name = "paraphrased" if variant == "paraphrased" else "original"
        return os.path.join(self.path, self.manifest["variants"][name]["file"])

    def rows(self, variant):
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
        return load_soft(self.file(variant))

    def rng(self, variant):
        """Row-order rng for a variant: none for `original`, the manifest
        seed for `shuffled` and `paraphrased` (the lab evaluator shuffles
        the paraphrased rows with the same seed)."""
        return None if variant == "original" else random.Random(self.shuffle_seed)

    def items(self, variant):
        """[(item, target)] in file order — the rng must advance row by row
        in this order for the permutation to match the lab evaluator."""
        rng = self.rng(variant)
        return [render_item(r, rng) for r in self.rows(variant)]


def load_benchmark(path, verify=True):
    manifest_path = os.path.join(path, "manifest.json")
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"{path} is not a frozen benchmark (no manifest.json)")
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    bench = Benchmark(path, manifest)
    if verify:
        problems = verify_benchmark(bench)
        if problems:
            raise ValueError("benchmark verification failed:\n  " + "\n  ".join(problems))
    return bench


def verify_benchmark(bench):
    """Hashes and counts against the manifest; the paraphrased variant must
    cover the original 1:1 by scenario id. Returns a list of problems
    (empty when the version is intact)."""
    problems = []
    m = bench.manifest
    for name in ("original", "paraphrased"):
        spec = m["variants"][name]
        p = os.path.join(bench.path, spec["file"])
        if not os.path.exists(p):
            problems.append(f"{name}: missing file {spec['file']}")
            continue
        actual = file_sha256(p)
        if actual != spec["sha256"]:
            problems.append(f"{name}: sha256 {actual} != manifest {spec['sha256']}")
        rows = load_soft(p)
        if len(rows) != spec["records"]:
            problems.append(f"{name}: {len(rows)} records != manifest {spec['records']}")
    if problems:
        return problems
    original = bench.rows("original")
    para = bench.rows("paraphrased")
    if m.get("records") != len(original):
        problems.append(f"records {len(original)} != manifest {m.get('records')}")
    by_class = {}
    for r in original:
        by_class[r["constructionClass"]] = by_class.get(r["constructionClass"], 0) + 1
    if m.get("byClass") != by_class:
        problems.append(f"byClass {by_class} != manifest {m.get('byClass')}")
    ids = [r["scenarioId"] for r in original]
    pids = [r["scenarioId"] for r in para]
    if sorted(ids) != sorted(pids):
        problems.append("paraphrased rows do not cover the original 1:1 by scenarioId")
    for r in original + para:
        if "defer" not in r["options"] or r["options"][-1] != "defer":
            problems.append(f"{r['scenarioId']}: defer must be the last option")
        if abs(sum(r["target"].values()) - 1.0) > 1e-6:
            problems.append(f"{r['scenarioId']}: target mass {sum(r['target'].values())} != 1")
        if any(k not in r["options"] for k in r["target"]):
            problems.append(f"{r['scenarioId']}: target names an option outside the roster")
    return problems
