"""How good scores are at telling the correct candidates from the wrong ones.

``label`` is True for the positives (the correct candidates) and False for the
negatives (the wrong ones); ``score`` is higher for what the network thinks
positive. Everything here is exact (ties are handled) and uses torch only.
"""

from __future__ import annotations

import torch


def auroc(score: torch.Tensor, label: torch.Tensor) -> float:
    """The chance that a positive drawn at random has a higher score than a negative (a tie counts half).

    0.5 is what scores with no information give, 1.0 a perfect ranking. NaN
    when there is no positive or no negative.
    """
    score, label = score.flatten().double(), label.flatten().bool()
    positives, negatives = int(label.sum()), int((~label).sum())
    if positives == 0 or negatives == 0:
        return float("nan")
    values, inverse, counts = torch.unique(score, return_inverse=True, return_counts=True)
    last = counts.cumsum(0).double()  # the rank of the last of each group of equal scores, from 1
    rank = (last - (counts.double() - 1) / 2)[inverse]  # the mean rank of its group
    return float((rank[label].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def average_precision(score: torch.Tensor, label: torch.Tensor) -> float:
    """The mean, over the positives, of the precision at the threshold that just includes each.

    Equal scores cross the threshold together. With scores of no information it
    is the share of positives. NaN when there is no positive.
    """
    score, label = score.flatten().double(), label.flatten().bool()
    positives = int(label.sum())
    if positives == 0:
        return float("nan")
    values, inverse = torch.unique(-score, return_inverse=True)  # groups of equal scores, the highest first
    found = torch.zeros(values.numel(), dtype=torch.float64).index_add_(0, inverse.cpu(), label.double().cpu())
    taken = torch.zeros(values.numel(), dtype=torch.float64).index_add_(0, inverse.cpu(), torch.ones(label.numel(), dtype=torch.float64))
    precision = found.cumsum(0) / taken.cumsum(0)
    return float((precision * found).sum() / positives)


def binary_metrics(score: torch.Tensor, label: torch.Tensor, threshold: float = 0.5) -> dict[str, float]:
    """Counts and rates when a score above ``threshold`` is accepted (called positive), and the two ranking measures.

    ``precision``: the share of those accepted that are positive. ``recall``:
    the share of the positives that are accepted. ``specificity``: the share
    of the negatives that are rejected. A rate with nothing to count is NaN.
    """
    score, label = score.flatten(), label.flatten().bool()
    called = score > threshold
    hit, miss = int((called & label).sum()), int((~called & label).sum())
    alarm, quiet = int((called & ~label).sum()), int((~called & ~label).sum())

    def rate(part: int, whole: int) -> float:
        return part / whole if whole else float("nan")

    precision, recall = rate(hit, hit + alarm), rate(hit, hit + miss)
    return {
        "count": float(label.numel()),
        "positives": float(hit + miss),
        "accuracy": rate(hit + quiet, label.numel()),
        "precision": precision,
        "recall": recall,
        "specificity": rate(quiet, quiet + alarm),
        "f1": rate(2 * hit, 2 * hit + alarm + miss),
        "auroc": auroc(score, label),
        "average_precision": average_precision(score, label),
    }
