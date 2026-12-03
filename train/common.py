"""Shared pieces: rendering, letter-logit scoring, data loading.

The rendering here is the student's canonical serialization — it must stay
byte-identical between training and evaluation (and, later, the harness
replay that serves the model in production).
"""

import hashlib
import json
import re

import torch

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWX"


def load_soft(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def permute_options(record, rng):
    """Option-order randomisation (decision-lab v2 §2.1): a fresh permutation
    of the capability options, `defer` kept last. Returns the option id list
    and the prompt with its `Capabilities:` block reordered to match, so the
    letter a capability gets and its position in the prompt both move and a
    small decoder cannot learn letter priors or positions instead of
    capabilities. Without an rng the record is returned unchanged."""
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
    """Prompt with lettered options; returns (text, option_ids, target tensor).
    With `rng` (a random.Random) the option order is permuted, see permute_options."""
    options, prompt = permute_options(record, rng)  # capability ids, 'defer' last
    if len(options) > len(LETTERS):
        raise ValueError(f"{record['scenarioId']}: {len(options)} options exceed letter budget")
    lines = [f"{LETTERS[i]}) {oid}" for i, oid in enumerate(options)]
    text = (
        prompt
        + "\n\nOptions:\n"
        + "\n".join(lines)
        + "\nAnswer with the single letter of the best option.\nAnswer:"
    )
    target = torch.zeros(len(options))
    for oid, p in record["target"].items():
        target[options.index(oid)] = p
    return text, options, target


def hash32(s, salt):
    """Port of scripts/06-export-training.mjs hash32: the deterministic
    tie-break the SFT export uses for split targets. Same bits, same
    result in [0, 1)."""
    M = 0xFFFFFFFF
    h = salt & M
    for ch in s:
        h = ((h ^ ord(ch)) * 2654435761) & M
        h = ((h << 13) | (h >> 19)) & M
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & M
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & M
    h ^= h >> 16
    return h / 4294967296


def collapse_hard(record, seed=42):
    """Hard-label view of a soft record: the target becomes one-hot on the
    deterministic choice stage 06 uses for the SFT export — the labelled
    option; the area capability for option_or_defer (the dispatcher's
    semantics); for a split, optionIds[0] if hash32(scenarioId, seed) < 0.5
    else optionIds[1]; defer otherwise. Never depends on a model."""
    target = record["target"]
    support = [o for o, p in target.items() if p > 0]
    if len(support) == 1:
        choice = support[0]
    elif "defer" in support:
        choice = next(o for o in support if o != "defer")  # option_or_defer → area capability
    else:
        # target keys keep the label's optionIds order (JSON object order is
        # insertion order in both the exporter and json.loads).
        choice = support[0] if hash32(record["scenarioId"], seed) < 0.5 else support[1]
    return {**record, "target": {choice: 1.0}, "softTarget": target}


def letter_token_ids(tokenizer, count):
    """Token ids for ' A', ' B', ... — the first generated token after 'Answer:'."""
    ids = []
    for i in range(count):
        toks = tokenizer.encode(" " + LETTERS[i], add_special_tokens=False)
        if len(toks) != 1:
            # Some tokenizers split ' X'; fall back to the bare letter.
            toks = tokenizer.encode(LETTERS[i], add_special_tokens=False)
        if len(toks) != 1:
            raise ValueError(f"Tokenizer cannot represent option letter {LETTERS[i]} as one token")
        ids.append(toks[0])
    return ids


@torch.no_grad()
def option_logits(model, tokenizer, texts, option_counts, device, max_len=2048):
    """Compatibility shim: the v1 entry point, now served by heads.DecoderLetterHead."""
    from heads import DecoderLetterHead

    return DecoderLetterHead(model, tokenizer, device, max_len).logits(texts, option_counts)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
