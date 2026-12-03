"""Scoring — a port of train/eval_calibration.py `metrics` and the
temperature fit, on plain floats.

Per construction class: mean confidence (max slot probability), accuracy
against the label support (predicted slot carries target mass), defer
mass (last slot), KL(target || p) on the support; overall ECE (10 equal
bins) and ECE on the clear class alone. Same keys and rounding as the lab
evaluator, so a harness report drops into compare_reports.py and the
paper's tables unchanged. Float64 here versus float32 there: differences
show up at the fourth decimal at most.
"""

import math

EPS = 1e-9


def softmax(values):
    m = max(values)
    exps = [math.exp(v - m) for v in values]
    s = sum(exps)
    return [e / s for e in exps]


def normalise(probs):
    s = sum(probs)
    if s <= 0:
        raise ValueError("probabilities must have positive mass")
    return [max(p, 0.0) / s for p in probs]


def decode(probs, target):
    conf = max(probs)
    pred = probs.index(conf)
    support = [i for i, t in enumerate(target) if t > 0]
    kl = sum(t * (math.log(t) - math.log(max(p, EPS))) for t, p in zip(target, probs) if t > 0)
    return {
        "pred": pred,
        "confidence": conf,
        "correct": int(pred in support),
        "deferMass": probs[-1],
        "kl": kl,
    }


def score_rows(logits_list, targets, classes, temperature=1.0):
    """`logits_list`: per row, logits over its slots (probabilities are
    accepted too — softmax of log p at temperature 1 is p). Temperature
    divides the logits before the softmax."""
    per_class = {}
    bins = [[0, 0.0, 0.0] for _ in range(10)]
    clear_bins = [[0, 0.0, 0.0] for _ in range(10)]
    for logits, target, cls in zip(logits_list, targets, classes):
        p = softmax([l / temperature for l in logits])
        d = decode(p, target)
        c = per_class.setdefault(cls, {"n": 0, "conf": 0.0, "acc": 0.0, "defer": 0.0, "kl": 0.0})
        c["n"] += 1
        c["conf"] += d["confidence"]
        c["acc"] += d["correct"]
        c["defer"] += d["deferMass"]
        c["kl"] += d["kl"]
        b = min(int(d["confidence"] * 10), 9)
        for bucket in (bins, clear_bins) if cls == "clear" else (bins,):
            bucket[b][0] += 1
            bucket[b][1] += d["confidence"]
            bucket[b][2] += d["correct"]
    total = sum(c["n"] for c in per_class.values())
    if total == 0:
        raise ValueError("nothing to score")
    ece = sum((n / total) * abs(cs / n - as_ / n) for n, cs, as_ in bins if n > 0)
    clear_total = sum(n for n, _, _ in clear_bins)
    ece_clear = (
        sum((n / clear_total) * abs(cs / n - as_ / n) for n, cs, as_ in clear_bins if n > 0)
        if clear_total
        else None
    )
    out = {}
    for k, c in per_class.items():
        out[k] = {
            "n": c["n"],
            "meanConfidence": round(c["conf"] / c["n"], 4),
            "accuracy": round(c["acc"] / c["n"], 4),
            "meanDeferMass": round(c["defer"] / c["n"], 4),
            "meanKlToTarget": round(c["kl"] / c["n"], 4),
        }
    return {
        "byClass": out,
        "meanKlToTarget": round(sum(c["kl"] for c in per_class.values()) / total, 4),
        "eceClear": round(ece_clear, 4) if ece_clear is not None else None,
        "ece": round(ece, 4),
    }


def nll(logits_list, targets, temperature):
    total = 0.0
    for logits, target in zip(logits_list, targets):
        p = softmax([l / temperature for l in logits])
        total += -sum(t * math.log(max(q, EPS)) for t, q in zip(target, p) if t > 0)
    return total / len(logits_list)


def fit_temperature(logits_list, targets, lo=0.05, hi=20.0, iters=60):
    """Scalar temperature minimising the cross-entropy to the targets
    (golden-section search on log T; the loss is unimodal in log T). The
    lab evaluator fits the same objective with LBFGS — the two agree to
    about three decimals."""
    a, b = math.log(lo), math.log(hi)
    phi = (math.sqrt(5) - 1) / 2
    c, d = b - phi * (b - a), a + phi * (b - a)
    fc, fd = nll(logits_list, targets, math.exp(c)), nll(logits_list, targets, math.exp(d))
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = nll(logits_list, targets, math.exp(c))
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = nll(logits_list, targets, math.exp(d))
    return math.exp((a + b) / 2)


def ladder(by_class):
    if all(k in by_class for k in ("clear", "underspecified", "ambiguous")):
        return (
            by_class["clear"]["meanConfidence"]
            > by_class["underspecified"]["meanConfidence"]
            > by_class["ambiguous"]["meanConfidence"]
        )
    return None
