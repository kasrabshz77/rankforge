# RankForge

**From classical retrieval to learned relevance.**

A comparative search-ranking project combining classical information retrieval, feature engineering, and machine-learned ranking. Originating from a university information retrieval project, RankForge ranks supplied candidate documents rather than crawling the live web.

![Python](https://img.shields.io/badge/Python-3.11-3776AB)
![XGBoost](https://img.shields.io/badge/XGBoost-Learning_to_Rank-2563EB)
![NDCG](https://img.shields.io/badge/Dev_NDCG-0.8498-15803D)

| Query–document pairs | Ranking approaches | Final features | Best development NDCG |
|:---:|:---:|:---:|:---:|
| 8,213 | 6 | 15 | 0.849755 |

## Architecture

```mermaid
flowchart TD
    A[Query and candidate documents] --> B[Field parsing and term frequencies]
    B --> C[Classical ranking]
    B --> D[Feature extraction]
    C --> E[Cosine / BM25F / proximity]
    C --> D
    D --> F[Linear regression / pairwise GBDT]
    F --> G[Ranked candidates]
    E --> G
    G --> H[NDCG evaluation and error analysis]
```

## Performance

![Development NDCG comparison](assets/benchmark.svg)

| Ranking approach | Train NDCG | Development NDCG |
|---|---:|---:|
| Cosine-style scorer | 0.835134 | 0.809712 |
| BM25F | 0.861454 | 0.844227 |
| BM25F + smallest window | 0.862110 | 0.844410 |
| Linear regression | 0.843992 | 0.827423 |
| Five-feature XGBoost | 0.856110 | 0.832762 |
| **Optimized 15-feature ranker** | **0.877572** | **0.849755** |

The final ranker improves development NDCG by 0.040043 over the cosine baseline and 0.016993 over the five-feature XGBoost ranker.

Training: 7,026 pairs across 731 queries. Development: 1,187 pairs across 124 queries. Development results were used for model selection, so they are not independent test estimates.

## Technical highlights

- Smoothed inverse document frequency and field-specific term weighting.
- BM25F with field-length normalization, saturation, and PageRank.
- Sliding-window algorithm for the shortest span covering every unique query term.
- Pointwise linear regression and query-grouped pairwise XGBoost ranking.
- Fifteen-feature ranker: five field scores, BM25F, proximity, PageRank, five coverage features, and two length features.
- Hyperparameter search, early stopping experiments, ablation, and query-level error analysis.

## Feature ablation

![Development NDCG loss when removing feature groups](assets/ablation.svg)

Removing any of the six feature groups reduced development performance under the final configuration. Removing length features caused the largest drop (0.016335), followed by BM25F (0.013130) and the basic field scores (0.012889).

The final model uses `rank:pairwise`, learning rate 0.1, depth 3, subsampling 0.8, gamma 0, seed 42, and 25 boosting rounds.

The [results directory](results/) contains aggregate experimental results, including feature-selection and ablation comparisons.

## Reproducibility

Python 3.11, NumPy, scikit-learn, XGBoost, and Matplotlib were used in the original experiments.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On macOS, pip-installed XGBoost may also require OpenMP (`brew install libomp`).

The original ranking modules retain their original interfaces and use supplied helper classes and dataset files. Full benchmark reproduction requires the original local `base_classes/`, `pa3-data/` and experiment notebooks. Those materials are not distributed in this repository. Aggregate benchmark results can be inspected without the dataset.

No live web crawling or production deployment is claimed.
