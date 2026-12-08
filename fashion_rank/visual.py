"""Visual scoring for externally supplied features and model parameters.

The competition GRU used a fixed 48-D table compressed from course-supplied
512-D image embeddings. The public demo generates its own 8-D feature table.
See the README for provenance and the distinction between the two pipelines.
"""

import numpy as np


def _array(value, ndim):
    a = np.asarray(value, dtype=float)
    if a.ndim != ndim or not np.isfinite(a).all():
        raise ValueError(f"Expected a finite {ndim}-dimensional array")
    return a


def mixed_items(identity, visual, projection):
    """One row per item. Pass separate ID and projection weights for each side.

    The caller supplies visual features already compressed to the model width.
    Weights follow the PyTorch Linear convention (output width, input width).
    """
    identity, visual, projection = (_array(x, 2) for x in (identity, visual, projection))
    if (identity.shape[0] != visual.shape[0] or
            projection.shape != (identity.shape[1], visual.shape[1])):
        raise ValueError("Misaligned catalog or projection dimensions")
    return identity + visual @ projection.T


def _softmax(x):
    w = np.exp(x - x.max())
    return w / w.sum()


def routed_scores(state, output, bias, repeat_logits, repeat_probability, supported=None):
    """Mix two conditional distributions, returning one probability per real ID.

    Row zero maps to ID 1. repeat_logits maps positive historical IDs to
    unnormalized scores. The gate and repeat logits come from an upstream model.
    In a one-branch catalog all mass goes to the available branch.
    """
    state, output, bias = _array(state, 1), _array(output, 2), _array(bias, 1)
    if output.shape != (len(bias), len(state)) or not 0 <= repeat_probability <= 1:
        raise ValueError("Incompatible state, output or gate")
    allowed = np.ones(len(bias), dtype=bool) if supported is None else np.asarray(supported, bool)
    if allowed.shape != bias.shape:
        raise ValueError("Invalid exploration mask")
    if any(isinstance(i, bool) or not isinstance(i, (int, np.integer))
           or not 1 <= i <= len(bias) for i in repeat_logits):
        raise ValueError("History item is outside the catalog")
    repeated = np.array(list(repeat_logits), dtype=int) - 1
    explore = allowed.copy()
    explore[repeated] = False
    if not len(repeated) and not explore.any():
        raise ValueError("Neither branch has an eligible item")
    prob = np.zeros_like(bias)
    gate = repeat_probability if len(repeated) else 0.0
    if not explore.any():
        gate = 1.0
    if len(repeated):
        prob[repeated] = gate * _softmax(_array(list(repeat_logits.values()), 1))
    if explore.any():
        prob[explore] = (1 - gate) * _softmax(output[explore] @ state + bias[explore])
    return prob
