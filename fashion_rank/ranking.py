"""Rank the two branches separately, then combine ordinal evidence."""

from collections import defaultdict
import math
from numbers import Integral

import numpy as np

from .repeat import adjust


def _ids(items):
    ids = list(items)
    if any(isinstance(i, bool) or not isinstance(i, Integral) or i <= 0 for i in ids):
        raise ValueError("Use positive integer item IDs, without padding")
    if len(set(ids)) != len(ids):
        raise ValueError("A ranking must contain distinct items")
    return [int(i) for i in ids]


def fuse(tree, visual, *, k=20, visual_weight=0.45, offset=8):
    """Return (item, fused score) pairs. Both lists are already filtered and ranked."""
    if k < 1 or offset < 0 or visual_weight < 0 or not all(
        math.isfinite(x) for x in (visual_weight, offset)
    ):
        raise ValueError("Invalid rank fusion parameters")
    scores = defaultdict(float)
    for source, weight in ((tree, 1.0), (visual, visual_weight)):
        if weight:
            for rank, item in enumerate(_ids(source), 1):
                scores[item] += weight / (offset + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:k]


def ablate(history, candidates, margins, visual, prior, beta, *, exclude=()):
    """Run the 2x2 comparison on unpadded tree candidates and a visual ranking.

    Exclude ineligible IDs before assigning ranks. For exact top-100 coverage,
    provide enough visual items to replace all exclusions.
    """
    ids = np.array(_ids(candidates), dtype=np.int64)
    scores = np.asarray(margins, dtype=float)
    blocked = set(exclude)
    if scores.shape != ids.shape or not np.isfinite(scores).all():
        raise ValueError("Each candidate needs one finite base score")
    if len(ids) and ids.max() >= len(prior):
        raise ValueError("Candidate missing from prior table")
    keep = ~np.isin(ids, list(blocked))
    ids, scores = ids[keep], scores[keep]
    if len(ids) < 20:
        raise ValueError("Provide at least 20 eligible tree candidates")
    neural = [item for item in _ids(visual) if item not in blocked][:100]

    def top(values):
        return ids[np.lexsort((ids, -values))[:20]].tolist()

    base = top(scores)
    corrected = top(adjust(history, ids, scores, prior, beta))
    return {
        "base": base,
        "repeat": corrected,
        "visual": [i for i, _ in fuse(base, neural)],
        "both": [i for i, _ in fuse(corrected, neural)],
    }


def evaluate(ranking, targets, tail=()):
    """Return NDCG@20, recall@20, and tail recall (None if ineligible)."""
    ranked = _ids(ranking)[:20]
    relevant = set(targets)
    if not relevant or any(i <= 0 for i in relevant):
        raise ValueError("Supply at least one valid target")
    tail_targets = relevant.intersection(tail)
    hits = relevant.intersection(ranked)
    dcg = sum(1 / math.log2(r + 1) for r, i in enumerate(ranked, 1) if i in hits)
    ideal = sum(1 / math.log2(r + 1) for r in range(1, min(20, len(relevant)) + 1))
    return {
        "ndcg20": dcg / ideal,
        "recall20": len(hits) / len(relevant),
        "tail_recall20": (len(hits & tail_targets) / len(tail_targets)
                          if tail_targets else None),
    }
