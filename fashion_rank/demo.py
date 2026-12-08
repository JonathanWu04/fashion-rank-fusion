"""A deterministic smoke test with synthetic products, scores and user states."""

import json

import numpy as np

from .ranking import ablate, evaluate
from .repeat import count_repeats, fit_beta, fit_prior
from .visual import mixed_items, routed_scores


def run(seed=53):
    rng = np.random.default_rng(seed)
    catalog = np.arange(1, 129)

    # Only donors contribute to the product-level prior.
    donors = rng.integers(1, 129, size=(120, 18))
    donors[::2, 1::2] = 31
    prior = fit_prior(*count_repeats(donors, len(catalog)))

    # A different panel fits the two coefficients. The scores are fixtures.
    ids = np.array([rng.choice(catalog, 30, replace=False) for _ in range(60)])
    seen = rng.random(ids.shape) < 0.18
    truth = ids[:, :3].copy()
    seen[::2, 0] = True
    beta = fit_beta(ids, truth, rng.normal(size=ids.shape), seen, prior)

    # Toy catalog with two independent projections of one fixed image table.
    # The mean of the last three mixed items stands in for a GRU history state.
    history = [31, 15, 64, 31, 7, 29]
    images = rng.normal(size=(len(catalog), 8))
    images[111] = 0  # Missing image. The ID embedding still contributes.

    def table():
        return mixed_items(rng.normal(size=images.shape), images, rng.normal(size=(8, 8)) / 4)

    inputs, output = table(), table()
    state = inputs[np.array(history[-3:]) - 1].mean(axis=0)
    repeat_logits = {item: float(np.log(history.count(item))) for item in history}
    probs = routed_scores(state, output, np.zeros(len(output)), repeat_logits, 0.38)
    visual = catalog[np.lexsort((catalog, -probs))]
    margins = np.linspace(1.0, -1.0, 40)
    variants = ablate(history, catalog[:40], margins, visual, prior, beta, exclude=[2])
    targets = [7, 15, 31]
    result = {}
    for name, ranking in variants.items():
        result[name] = {
            "top20": ranking,
            "entered": sorted(set(ranking) - set(variants["base"])),
            "left": sorted(set(variants["base"]) - set(ranking)),
            **evaluate(ranking, targets, tail={15, 64}),
        }
    return {"data": "synthetic", "targets": targets, "beta": beta.tolist(), "runs": result}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
