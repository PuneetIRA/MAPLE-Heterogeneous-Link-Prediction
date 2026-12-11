# Experimental protocol

This file records the **reported manuscript protocol** and distinguishes it from the code currently included in this repository.

## 1. Benchmarks

The revised paper discusses DBLP, IMDb, LastFM, HGB-Freebase, and MovieLens. The current code release contains training and evaluation routines for **DBLP and LastFM only**.

| Dataset | Reported target | $T$ | $p_{\max}$ | $K$ | Current code |
|---|---|---:|---:|---:|---|
| DBLP | Author → Paper | 12 | 3 | 3 | Included |
| IMDb | Movie → Actor | 7 | 5 | 3 | Pending |
| LastFM | User → Artist | 12 | 3 | 3 | Included |
| HGB-Freebase | Music → Music, excluding self-links | 12 | 3 | 3 | Pending |
| MovieLens | User → Movie, observed rating ≥ 3.5 | 3 | 5 | 3 | Pending |

These values describe the manuscript and should not be confused with verified execution coverage.

## 2. Dataset partitioning

- Target positives: 80% train / 10% validation / 10% test.
- Reverse edges are grouped or synchronized with their corresponding forward target edges.
- Training and validation use the graph induced by training target edges plus permitted non-target structure.
- Test evaluation uses the train-plus-validation graph, without test target edges or their reverses.
- During minibatch optimization, scored positive target edges and their reverses are removed from the message-passing and algebraic support graph.

The notebook checks these properties at runtime. Split and candidate archives are saved per seed for subsequent comparisons.

## 3. Random seeds and model settings

The paper reports five seeds: `42, 123, 456, 789, 2024`.

| Hyperparameter | DBLP | IMDb | MovieLens | LastFM | HGB-Freebase |
|---|---:|---:|---:|---:|---:|
| Embedding dimension | 128 | 128 | 128 | 128 | 128 |
| R-GCN layers | 2 | 2 | 2 | 2 | 2 |
| Selected templates | 3 | 3 | 3 | 3 | 3 |
| Training group size | 24 | 24 | 24 | 24 | 24 |
| Learning rate | 0.0008 | 0.0005 | 0.0003 | 0.0005 | 0.0008 |
| Weight decay | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0001 |
| BCE weight | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| Grouped CE weight | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |

The paper describes Adam optimization. DBLP, LastFM, and IMDb use up to 200 epochs with patience 20; MovieLens and HGB-Freebase use up to 100 epochs with patience 12.

The included DBLP/LastFM notebook sets its learning rates and listed loss weights to these manuscript values. It also has additional script parameters, such as dropout, training steps per epoch, candidate caps, and support transform, that must be compared with archived final run configurations before claiming exact numeric reproduction.

## 4. Model selection and thresholds

The paper states that the checkpoint with the highest **validation AUC** is retained. At that selected checkpoint, a threshold is derived from the **validation ROC curve using Youden's index**. The threshold is then held fixed for test Micro-F1 and Macro-F1 calculations.

Neither checkpoint selection nor parameter tuning should use the test partition.

## 5. Negative candidates

### Training

Each positive is grouped with 23 sampled negative tails of the appropriate destination type; training group size $G=24$.

### Classification evaluation

A positive test link is compared with one filtered negative link. The resulting scores support AUC, Micro-F1 and Macro-F1.

### Ranking evaluation

Each positive query is compared with 99 filtered negative tails. The positive tail has its candidate rank computed from **raw decoder logits**. MRR and Hits@K from these groups are **sampled, filtered-tail ranking metrics**. They are not exhaustive 1-versus-all ranks.

Full positive-link information may be used to remove true links from the **test negative-candidate pool**. This information must not be fed to the encoder or structural-support matrices.

## 6. Model comparisons and ablations

The manuscript discusses R-GCN, HGT, HAN, SeHGNN and a Paths2Pair adaptation, as well as structural scorers and component/controller controls. These scripts are **not bundled in the current Stage 1 release**. Merely listing the baseline protocol here does not imply that the public notebook executes them.

## 7. Verification standard

To describe this repository as reproducing a specific result, check the actual dataset identity and versions, per-seed split and candidate archives, template sequence enumeration, configuration metadata, selected checkpoints, and per-seed test scores against the original final run.

Current status: manuscript-aligned main settings and static notebook checks, with independent end-to-end result verification still outstanding.
