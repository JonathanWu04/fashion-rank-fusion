# Repeat-aware ranking for fashion recommendation

A shopper might buy the same jeans again or try a new style. This project combines a product-level repeat correction with a shopper-level visual ranking, then measures which items enter and leave the top 20.

**Zijun Wu · NYU Shanghai · Recommendation Systems (CSCI-SHU 381)**

This repository contains the **NumPy ranking components** of my competition system (run 53). It includes repeat calibration, visual scoring, weighted rank fusion and evaluation. The original Visual SASRec and tree training pipelines, trained GRU and competition data are outside this release.

## Competition embedding provenance

**The NYU Shanghai course team supplied precomputed 512-dimensional image embeddings through Kiwi.** I used them as inputs to the recommender. The available course documentation does not identify the image encoder, its checkpoint or whether it was fine-tuned.

| Stage | Source and processing |
|---|---|
| Product photographs | The [original H&M dataset](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data) provides product photographs and tabular records. The 512-dimensional vectors came from the course distribution. |
| Competition inputs | `image_features.npy` held the 512-dimensional features. I checked the catalog order against `item_ids.json` and used `image_available.npy` to identify the 105,100 products with features out of 105,542. |
| My visual GRU branch | I compressed the visual features to a frozen 48-dimensional table. The history encoder and catalog scorer shared this table. Each learned its own 48 × 48 projection and item-ID embeddings. |
| Public demo | [demo.py](fashion_rank/demo.py) generates eight-dimensional synthetic vectors and synthetic weights locally. It uses a pooled history state, count-based repeat logits and a fixed gate to exercise the scoring interface. |

The public example needs no data downloads. It cannot reproduce the competition scores. To use your own catalog, align rows by item ID and supply your own preprocessed features and weights to [mixed_items](fashion_rank/visual.py).

## Run it locally

Use Python 3.10 or newer with NumPy. From the project root, run

```bash
python -m pip install -r requirements.txt
python -m fashion_rank.demo
python -m unittest discover -s tests -v
```

The demo prints all four top-20 lists, items entering and leaving each list, and three metrics. In the fixture, item 31 is a repeat target ranked outside the first 20 by the base model. The visual branch recovers it. The combined model admits items 29 and 31 and displaces 19 and 21. The example shows how a change in list membership affects recall.

## Competition architecture

```mermaid
flowchart TD
  A[Purchase history] --> B["Sequence, transition and history candidates"]
  B --> C[Tree margins]
  D[Disjoint donor histories] --> E[Smoothed item repeat rates]
  E --> F[Calibrate previously purchased items]
  C --> F
  A --> G[Recurrent shopper state]
  I["Frozen image features + learned ID embeddings"] --> G
  I --> H[Repeat and explore distributions]
  G --> H
  F -->|Top 20| J[Weighted reciprocal rank fusion]
  H -->|Top 100| J
  J --> K[20 distinct items]
```

**Product calibration.** Each observed prefix gives one opportunity per distinct historical product when three subsequent purchases are available. A hit means that product recurs at least once in the next three events. The pooled probability is `q = (sum(hits) + 1) / (sum(exposures) + 2)`. Product rates shrink toward it with 150 pseudo-exposures. Only previously purchased candidates receive a learned intercept plus a learned slope times the product's log-odds offset from the pooled rate. The two coefficients are fitted on separate calibration users using a regularized listwise objective. This port uses a two-variable Newton solver.

**Visual scoring.** Two learned mappings combine the same visual vector $v_i$ with distinct item-ID embeddings.

$$
x_i = e_i^{\mathrm{in}} + W_{\mathrm{in}}v_i,
\qquad
k_i = e_i^{\mathrm{out}} + W_{\mathrm{out}}v_i
$$

The GRU reads the history vectors $x_i$. The catalog scorer uses $k_i$ to rank products the shopper has yet to buy. A learned gate divides probability between familiar products and new ones.

**Fusion.** Each item receives `1/(8 + tree_rank)` and `0.45/(8 + visual_rank)` where present. Ranks start at one. Absent items receive zero from that branch. Ties break by ascending integer ID. Fusion can admit a product outside the original tree list, so log displaced hits as well as recovered ones.

## Competition results

These are historical public validation scores on the course-specific H&M split. All metrics use cutoff 20.

| System | Warm NDCG | Warm recall | Long-tail recall |
|---|---:|---:|---:|
| Course Visual SASRec | 0.012264 | 0.021510 | 0.007765 |
| 50 · Enhanced tree ranker | 0.024519 | 0.044797 | **0.018303** |
| 51 · Tree + product correction | 0.025085 | **0.045160** | 0.017739 |
| 52 · Tree + visual GRU fusion | 0.025760 | 0.044859 | 0.018115 |
| 53 · Both additions | **0.026125** | **0.045160** | 0.017567 |

Relative to the enhanced tree ranker, both additions together raised warm NDCG by 6.55% and lowered long-tail recall by 4.02%. The tree branch already used Visual SASRec. The GRU comparison changes both the scoring model and candidate pool, so this experiment cannot isolate the effect of images alone.

## Use your own scores

| Module | Contract |
|---|---|
| [Repeat calibration](fashion_rank/repeat.py) | Use chronological donor histories and separate fitting queries. Never use development or test futures for calibration. |
| [Visual scoring](fashion_rank/visual.py) | Supply aligned item tables, trained projections, a user state, output bias, per-item repeat logits and gate probability. Row zero denotes item 1 in the dense visual tables. |
| [Ablations and metrics](fashion_rank/ranking.py) | Supply positive integer candidate IDs, base margins, an ordered visual ranking, the prior and fitted coefficients. Use 0 only for padding in calibration arrays. Prior index 0 is reserved. |
| [Example](fashion_rank/demo.py) | Shows the exact input shapes and exclusion handling. The tail metric returns null for users without tail targets. |

When adapting the code, align IDs explicitly, use only training statistics to define the tail, and exclude blocked items before truncating either list. Evaluate on the same users across configurations. A missing image can use a zero row after preprocessing so its projection vanishes.

## Attribution

The repeat/explore architecture builds on [RepeatNet](https://arxiv.org/abs/1812.02646). The original baseline used a visual extension of [SASRec](https://arxiv.org/abs/1808.09781). The portable implementation, tests and documentation were prepared with AI assistance.
