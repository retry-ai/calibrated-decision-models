"""One loss per target shape (decision-lab v2 §3). The loss is keyed by
the shape's target representation, not by the primitive: every primitive
with a categorical target uses kl_categorical, every Bernoulli one will
use bce, and so on. Adding a primitive never adds a loss unless it adds a
target shape."""

import torch.nn.functional as F


def kl_categorical(logp, target):
    """KL(target || p) over one row's slots; logp are log-probabilities over
    the slots, target a probability vector on the same slots. Sum-reduced,
    exactly the v1 objective (F.kl_div with reduction="sum")."""
    return F.kl_div(logp, target, reduction="sum")


LOSSES = {"categorical": kl_categorical}
