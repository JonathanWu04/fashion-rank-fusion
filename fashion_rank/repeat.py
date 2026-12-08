"""Item-level repeat calibration. Positive IDs index the catalog, with 0 reserved for padding."""

from operator import index

import numpy as np


def _ids(values, ndim, label):
    result = np.asarray(values)
    if result.ndim != ndim or (result.size and result.dtype.kind not in "iu"):
        raise ValueError(f"{label} must be a {ndim}D array of integer IDs")
    if result.size and (result.min() < 0 or result.max() > np.iinfo(np.int64).max):
        raise ValueError(f"Invalid ID in {label}")
    return result.astype(np.int64, copy=False)


def count_repeats(histories, vocab_size, excluded=()):
    """Return hits and exposures per item for a three-event prediction horizon.

    Histories are chronological rows of item IDs in 1..vocab_size. Padding zeros
    do not count as events. The excluded indices identify zero-based user rows
    held out for fitting or evaluation. Every prefix with three future events
    contributes one exposure per distinct item seen so far and at most one hit
    per item. Counting intervals between occurrences avoids expanding prefixes.
    """
    vocab_size = index(vocab_size)
    if vocab_size < 1:
        raise ValueError("vocab_size must be positive")
    blocked = set(_ids(list(excluded), 1, "excluded").tolist())
    hits = np.zeros(vocab_size + 1, dtype=np.int64)
    exposures = np.zeros_like(hits)
    for user, row in enumerate(histories):
        if user in blocked:
            blocked.remove(user)
            continue
        items = _ids(row, 1, "history")
        if np.any(items > vocab_size):
            raise ValueError("History item exceeds vocab_size")
        items = items[items != 0].tolist()
        # The last legal prefix ends at position len(items) - 4, inclusive.
        end = len(items) - 3
        following = {}
        for pos in range(len(items) - 1, -1, -1):
            item = items[pos]
            nxt = following.get(item, len(items))
            following[item] = pos
            stop = min(nxt, end)
            if stop > pos:
                exposures[item] += stop - pos
                hits[item] += max(0, stop - max(pos, nxt - 3))
    if blocked:
        raise ValueError("Excluded index outside histories")
    return hits, exposures


def fit_prior(hits, exposures):
    """Shrink repeat rates towards the pooled rate with 150 pseudo-exposures.

    The returned vector contains log-odds offsets. Unobserved items and padding
    receive zero. Estimate this vector using only the donor split.
    """
    h, n = (np.asarray(v, dtype=np.float64) for v in (hits, exposures))
    if (h.ndim != 1 or h.shape != n.shape or not np.isfinite(h).all()
            or not np.isfinite(n).all() or np.any(h < 0) or np.any(h > n)
            or n.sum() <= 0 or n[0] != 0):
        raise ValueError("Expected valid hit and exposure counts with index 0 unused")
    pooled = (h.sum() + 1.0) / (n.sum() + 2.0)
    rates = np.clip((h + 150.0 * pooled) / (n + 150.0), 1e-7, 1 - 1e-7)
    offsets = np.log(rates) - np.log1p(-rates) - np.log(pooled) + np.log1p(-pooled)
    offsets[n == 0] = 0.0
    return offsets


def fit_beta(ids, truth, margin, seen, prior):
    """Fit an intercept and prior slope on a separate calibration panel.

    ids, margin, and seen are [queries, candidates]. truth is [queries, targets].
    Each retained query distributes one unit of mass over its distinct matching
    candidates. Queries with no in-pool positive are skipped. The objective is
    mean softmax cross-entropy plus 0.015 times the squared coefficient norm.
    """
    ids = _ids(ids, 2, "ids")
    truth = _ids(truth, 2, "truth")
    margin = np.asarray(margin, dtype=float)
    seen = np.asarray(seen, dtype=bool)
    prior = np.asarray(prior, dtype=float)
    if (ids.shape != margin.shape or ids.shape != seen.shape
            or truth.shape[0] != ids.shape[0] or prior.ndim != 1
            or np.any(ids >= prior.size) or not np.isfinite(prior).all()):
        raise ValueError("Misaligned calibration arrays or invalid prior")
    valid = ids > 0
    if not np.isfinite(margin[valid]).all():
        raise ValueError("Valid candidates require finite margins")
    ordered = np.sort(ids, axis=1)
    if np.any((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] > 0)):
        raise ValueError("Candidate IDs must be distinct within a query")
    match = valid & (ids[:, :, None] == truth[:, None, :]).any(axis=2)
    keep = match.any(axis=1)
    if not keep.any():
        raise ValueError("No targets found in candidate pool")
    target = match[keep] / match[keep].sum(axis=1, keepdims=True)
    base = np.where(valid[keep], margin[keep], -np.inf)
    active = seen[keep] & valid[keep]
    x = np.stack((active, active * prior[ids[keep]]), axis=-1)
    count = len(x)

    def objective(b):
        scores = base + x @ b
        shifted = scores - scores.max(axis=1, keepdims=True)
        prob = np.exp(shifted)
        z = prob.sum(axis=1, keepdims=True)
        positive = np.where(target > 0, shifted, 0.0)
        loss = np.log(z).mean() - (target * positive).sum() / count + 0.015 * (b @ b)
        return loss, prob / z

    beta = np.zeros(2)
    for _ in range(60):
        loss, prob = objective(beta)
        grad = np.einsum("ij,ijk->k", prob - target, x) / count + 0.03 * beta
        if np.max(np.abs(grad)) < 1e-8:
            return beta
        # The Hessian of log-sum-exp is the weighted feature covariance.
        centered = x - np.einsum("ij,ijk->ik", prob, x)[:, None, :]
        hess = np.einsum("ij,ijk,ijl->kl", prob, centered, centered) / count
        direction = np.linalg.solve(hess + 0.03 * np.eye(2), grad)
        step = 1.0
        while step > 1e-12:
            trial = beta - step * direction
            if objective(trial)[0] <= loss - 1e-4 * step * (grad @ direction):
                beta = trial
                break
            step *= 0.5
        else:
            raise RuntimeError("Repeat calibration line search stalled")
    raise RuntimeError("Repeat calibration did not converge")


def adjust(history, ids, margin, prior, beta):
    """Return a copy of one score row with only previously seen items adjusted."""
    history = _ids(history, 1, "history")
    ids = _ids(ids, 1, "ids")
    scores = np.array(margin, dtype=float, copy=True)
    prior = np.asarray(prior, dtype=float)
    beta = np.asarray(beta, dtype=float)
    if (ids.shape != scores.shape or prior.ndim != 1 or np.any(ids >= prior.size)
            or beta.shape != (2,) or not np.isfinite(beta).all()
            or not np.isfinite(scores[ids > 0]).all() or not np.isfinite(prior[ids]).all()):
        raise ValueError("Invalid candidate scores, prior, or coefficients")
    mask = (ids > 0) & np.isin(ids, history)
    scores[mask] += beta[0] + beta[1] * prior[ids[mask]]
    return scores
