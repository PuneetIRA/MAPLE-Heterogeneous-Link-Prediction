# Dataset preparation and target-link definitions

## Current availability

The current `MAPLE_Experiments.ipynb` includes **DBLP** and **LastFM**. Data files are not uploaded to this repository; users must obtain dataset files under the applicable dataset terms.

### DBLP

- Heterogeneous node types: author, paper, term, conference.
- Prediction target: **Author → Paper**.
- The source dataset is loaded using `torch_geometric.datasets.DBLP`.
- The selected target forward relation in the notebook is `("author", "to", "paper")`.
- The notebook expects the correct processed PyG data under a directory containing `processed/data.pt`.
- Manuscript counts: **26,128 nodes**, **239,566 edges**, **19,645 target positives**.

Example directory layout:

```text
dataset/
└── DBLP/
    └── processed/
        └── data.pt
```

Set the data root if it is elsewhere:

```bash
export MAPLE_DBLP_ROOT="/path/to/DBLP"
```

### LastFM

- Heterogeneous node types: user, artist, tag.
- Prediction target: **User → Artist**.
- Loaded using `torch_geometric.datasets.LastFM`.
- The selected target relation is `("user", "to", "artist")`.
- Manuscript counts: **20,612 nodes**, **201,908 edges**, **64,984 target positives**.

Example:

```text
dataset/
└── LastFM/
    └── processed/
        └── data.pt
```

Override its root:

```bash
export MAPLE_LASTFM_ROOT="/path/to/LastFM"
```

## Dataset identity checks

The notebook checks total node count and target-positive edge count against the manuscript metadata before running its training routine. It also checks that the expected target relation and its exact reverse can be identified.

A dataset with a different preprocessing procedure, graph release, or edge schema may not pass those checks. That is a signal to inspect the data provenance, **not** to suppress an assertion.

## Other manuscript datasets — not yet implemented here

| Dataset | Manuscript target | Publication-code status |
|---|---|---|
| IMDb | Movie → Actor | To be added |
| MovieLens | User → Movie where rating ≥ 3.5 | To be added |
| HGB-Freebase | Music → Music, excluding self-loops | To be added |

These targets are documented to keep the repository terminology aligned with the manuscript; there is currently no claim that the published Stage 1 notebook loads or evaluates them.

## Privacy and redistribution

Do not upload `data.pt`, downloaded archives, raw personal user data, private filesystem paths, passwords or access tokens. Keep dataset acquisition instructions separate from model code. Verify redistributability before publishing any processed data artifacts.
