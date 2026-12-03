"""Decision shapes (decision-lab v2 §3, §10). A shape owns the data-side
contract of a primitive: how a record renders, what its slots are, what
its target looks like, which target shape (and therefore which loss)
applies, and how a probability vector is decoded for metrics. Heads
(heads.py) are the model side; the two meet only through
`(texts, slot_counts) -> logits` and `logits -> log-probs over slots`.

`choose` is the v1 primitive: options as lettered slots, `defer` last,
categorical target, KL loss. `noul`, `score` and `compare` register here
later without touching the trainer or the evaluator."""

import torch
import torch.nn.functional as F

from common import render
from losses import LOSSES


class Choose:
    name = "choose"
    target_shape = "categorical"

    @staticmethod
    def render(record, rng=None):
        """(text, slots, target) — slots are option ids with defer last;
        rng permutes the options (common.permute_options)."""
        return render(record, rng)

    @staticmethod
    def log_probs(logits):
        """Restricted softmax over the row's slots → log-probabilities (loss path)."""
        return F.log_softmax(logits, dim=-1)

    @staticmethod
    def probs(logits):
        """Restricted softmax → probabilities (metrics path). Kept as a
        direct softmax, not exp(log_softmax), so evaluation numbers stay
        bit-identical to the v1 evaluator."""
        return F.softmax(logits, dim=-1)

    @classmethod
    def loss(cls, logp, target):
        return LOSSES[cls.target_shape](logp, target)

    @staticmethod
    def decode(probs, target):
        """What the metrics need from one row: predicted slot, confidence,
        whether the prediction lies in the label support, the defer mass
        (defer is the last slot), and KL(target || p) on the support."""
        conf, pred = probs.max(dim=-1)
        support = (target > 0).nonzero().flatten().tolist()
        mask = target > 0
        kl = float((target[mask] * (target[mask].log() - probs[mask].clamp_min(1e-9).log())).sum())
        return {
            "pred": int(pred.item()),
            "confidence": float(conf.item()),
            "correct": int(pred.item() in support),
            "deferMass": float(probs[-1].item()),
            "kl": kl,
        }


SHAPES = {Choose.name: Choose}


def batch_log_probs(shape, head, records, rng=None):
    """Render a batch through the shape, run the head once, return
    (list of log-prob tensors, list of targets on the head's device)."""
    texts, targets, counts = [], [], []
    for r in records:
        text, slots, target = shape.render(r, rng)
        texts.append(text)
        targets.append(target)
        counts.append(len(slots))
    logits = head.logits(texts, counts)
    return [shape.log_probs(l) for l in logits], [t.to(head.device) for t in targets]
