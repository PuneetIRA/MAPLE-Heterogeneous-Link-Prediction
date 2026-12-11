# MAPLE — Meta-Path Algebraic Path-Lifted Evaluator

### Link Prediction in Heterogeneous Complex Networks

MAPLE is a decoder-side approach to heterogeneous graph link prediction. It combines representations learned by a relational graph encoder with **schema-valid meta-path evidence computed at prediction time**. Instead of assigning one fixed importance to a path for every prediction, MAPLE selects templates for each source–relation query and uses candidate-tail-conditioned attention to combine the resulting structural evidence.

This repository accompanies the manuscript:

**“Meta-Path Algebraic Path-Lifted Evaluator (MAPLE) for Link Prediction in Heterogeneous Complex Networks.”**

**Repository status:** Initial public code release. The available experiment notebook supports **DBLP** and **LastFM**. Code for the other manuscript datasets, baselines, and additional analyses is being prepared separately. See [RELEASE_STATUS.md](RELEASE_STATUS.md). The current notebook has passed static checks; end-to-end reproduction of the manuscript tables has **not** yet been independently verified from this release.

---

## 1. Overview

Heterogeneous networks represent different kinds of entities and relations. In a bibliographic network, for example, an author can be connected to papers, papers to topics, and papers to conferences. The evidence connecting a proposed author–paper link may include several alternative relation sequences.

MAPLE combines:

1. **Relational encoding** — a two-layer R-GCN provides representations of the nodes.
2. **Algebraic path supports** — sparse relation adjacency products quantify support for schema-valid meta-paths.
3. **Query-conditioned template selection** — a learned controller retains the Top-$K$ templates for a source–relation query.
4. **Tail-conditioned attention** — the candidate destination affects the weighting and fusion of the selected structural signals.
5. **Link scoring** — fused structural context is combined with source, destination, and relation embeddings in an MLP-based predictor.

```text
Heterogeneous graph
       |
       v
Relational encoder (2-layer R-GCN)
       |
       +----> source / candidate-tail embeddings
       |
Schema-valid relation templates
       |
       v
Source + relation ---> Query controller ---> Top-K templates
                                                 |
                                 Sparse algebraic path supports
                                                 |
                                      Support lifting + weights
                                                 |
                    Candidate tail ------------> Attention fusion
                                                 |
                                                 v
                                  MLP link-prediction score
```

The key idea is to incorporate higher-order relational structure **during decoding**, rather than relying exclusively on precomputed path features or a single shared set of path weights.

For the method and equations, see [METHOD.md](METHOD.md).

## 2. Code included

| Dataset | Prediction relation | Status |
|---|---|---|
| **DBLP** | Author → Paper | MAPLE training and evaluation code included |
| **LastFM** | User → Artist | MAPLE training and evaluation code included |
| IMDb | Movie → Actor | Training code not yet included |
| MovieLens | User → Movie (rating ≥ 3.5) | Training code not yet included |
| HGB-Freebase | Music → Music (non-self links) | Training code not yet included |

**Main notebook:** [`MAPLE_Experiments.ipynb`](MAPLE_Experiments.ipynb)

The code is organized into sequential cells for data selection, graph construction, template enumeration, the R-GCN encoder, MAPLE decoder, negative sampling, leakage auditing, training, and evaluation. Only one dataset is run at a time.

## 3. Quick start

Use a Python 3.10 environment with compatible PyTorch, PyTorch Geometric, and `torch_sparse` installations. Consult [RUNNING_EXPERIMENTS.md](RUNNING_EXPERIMENTS.md) and [requirements.txt](requirements.txt) before installing GPU dependencies.

1. Obtain the appropriate processed PyG dataset locally; datasets are **not** distributed here.
2. Set `MAPLE_DBLP_ROOT` or `MAPLE_LASTFM_ROOT` if the default dataset location is different.
3. Open `MAPLE_Experiments.ipynb` in Jupyter.
4. Set `DATASET = "DBLP"` or `DATASET = "LastFM"` in its configuration cell.
5. Restart the kernel and execute the cells in order.
6. Review the dataset checks and leakage audits before interpreting the exported results.

```python
# Notebook dataset selector
DATASET = "DBLP"   # or "LastFM"
```

The execution cell launches **five seeded training runs** and can require substantial compute. The public package provides neither the original trained model weights nor the datasets.

## 4. Experimental design

The current notebook follows the central DBLP/LastFM settings documented in the revised manuscript:

| Setting | DBLP | LastFM |
|---|---:|---:|
| Target relation | Author → Paper | User → Artist |
| Node representation dimension | 128 | 128 |
| R-GCN layers | 2 | 2 |
| Maximum template length | 3 | 3 |
| Template library cap | 12 | 12 |
| Selected templates $K$ | 3 | 3 |
| Learning rate | 0.0008 | 0.0005 |
| Weight decay | 0.0001 | 0.0001 |
| Maximum epochs | 200 | 200 |
| Early-stopping patience | 20 | 20 |
| Training group size | 24 | 24 |

Both experiments use the five seeds `42, 123, 456, 789, 2024` and an 80/10/10 target-link split. The training objective is BCE + 0.5 × grouped cross-entropy. The notebook uses validation AUC to select checkpoints and applies the validation-derived decision threshold when reporting test F1.

**Ranking scope:** Reported MRR refers to **sampled filtered-tail ranking with 100 candidates** (1 positive and 99 filtered negatives), not exhaustive ranking over every eligible destination.

See [EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md) for the complete protocol and [DATASETS.md](DATASETS.md) for the dataset requirements.

## 5. Train/test isolation and leakage controls

A central reproducibility requirement is that a prediction cannot rely on the target test edge already being present in the graph used for inference.

The implementation follows these rules:

- The prediction target and its exact reverse are assigned consistently to train, validation, and test partitions.
- The **training and validation** graph uses training links.
- The **test** graph adds validation links but excludes test links and their reverse counterparts.
- The R-GCN encoder and the algebraic support computation use the same permitted graph.
- During training, the positive pairs being scored and their reverse copies are masked from the current message-passing and support graph.
- Test positives may be used to filter negative **evaluation candidates**, but are not inserted into the encoder/support graph.

The notebook includes checks for split overlap, reverse-edge consistency, and forbidden-edge visibility. These checks are part of the implementation, not a substitute for executing it on the final dataset files.

See [LEAKAGE_AND_EVALUATION.md](LEAKAGE_AND_EVALUATION.md).

## 6. Documentation

| File | Contents |
|---|---|
| [METHOD.md](METHOD.md) | MAPLE architecture, mathematical notation, and decoder flow |
| [EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md) | Training settings, seeds, checkpointing, sampling, evaluation |
| [DATASETS.md](DATASETS.md) | Dataset descriptions and local data preparation |
| [LEAKAGE_AND_EVALUATION.md](LEAKAGE_AND_EVALUATION.md) | Split rules, masking, negative filtering, ranking definition |
| [RUNNING_EXPERIMENTS.md](RUNNING_EXPERIMENTS.md) | Notebook instructions, output files, troubleshooting |
| [RELEASE_STATUS.md](RELEASE_STATUS.md) | Present implementation coverage and validation status |
| [CHANGELOG.md](CHANGELOG.md) | Changes in the public code package |
| [CITATION.md](CITATION.md) | Manuscript citation information |

## 7. Reproducibility and ongoing release

This repository is intended as a **research-code companion** to the manuscript. The original implementation is being organized and documented dataset by dataset.

At present, source-level checks establish that the included notebook is syntactically valid and exposes important protocol controls. They do **not** establish that the currently published code reproduces each number in the manuscript. Additional datasets, matched baseline implementations, and ablation code are not implied by this initial release.

Scientific settings, dataset names, and leakage controls are retained for transparency. Private absolute paths, credentials, large dataset files, and intermediate results are intentionally excluded.

See [RELEASE_STATUS.md](RELEASE_STATUS.md) for a precise inventory.
