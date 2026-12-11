# MAPLE method and implementation notes

## 1. Purpose

MAPLE (Meta-Path Algebraic Path-Lifted Evaluator) addresses heterogeneous graph link prediction by combining learned node representations with structural evidence available through typed relation sequences. The relational encoder supplies local graph representations; the decoder evaluates candidate edges using a bounded library of schema-valid meta-path templates.

The main conceptual distinction is **query- and candidate-sensitive use of relational structure**. A template's relevance can change with the source–relation query, and its influence on the final decision can further change with the candidate tail.

## 2. Relational encoding

Let $G=(V,E,\mathcal R)$ denote a graph whose edges are labeled by relation types from $\mathcal R$. The implementation uses trainable node embeddings and a two-layer relational graph convolutional network (R-GCN). In the manuscript's notation, the encoder produces $H$ from node embeddings and the permitted relation-specific adjacency matrices.

```text
Trainable node embeddings
          |
       R-GCN 1
          |
       activation
          |
       R-GCN 2
          |
  node representations H
```

The relation-aware structure is supplied through relation-specific adjacencies and R-GCN transforms. Relation embeddings also participate in decoder conditioning.

## 3. Meta-path template library

A meta-path template $\tau = (r_1, \ldots, r_k)$ is a sequence of typed relations. A template is valid for a prediction relation when its first node type equals the query source type, its last type equals the candidate destination type, and each consecutive relation is type compatible.

The manuscript specifies:

- Automatic breadth-first enumeration of schema-valid relation sequences.
- Direct target-relation template explicitly included.
- Duplicate relation sequences removed.
- A maximum sequence length $p_{\max}$.
- A cap of 12 templates in the library; this is a **bounded library**, not necessarily every eligible path.
- No additional domain-specific manual filtering.

The DBLP/LastFM notebook configures $p_{\max}=3$ and `template_cap=12`.

## 4. Algebraic support

For each template, its path support from source $s$ to candidate $t$ is

$$
\pi_\tau(s,t) =
e_s^\top A_{r_1} A_{r_2}\cdots A_{r_k} e_t .
$$

The adjacency matrices represent directed relation instances. A support value counts typed walks matching the template under the permitted graph and adjacency convention.

The notebook uses `torch_sparse.SparseTensor` for sparse products. It caches intermediate prefix computations and extracts values at the candidate tails, rather than materializing an all-pairs support table.

**Graph isolation matters:** $A_r$ is built from the split-specific message-passing graph. Validation and test targets are not added to their own support graph.

## 5. Query-conditioned Top-K controller

For source–relation query $(s,r)$, the controller uses the source representation $H_s$ and relation embedding $E_r$ to produce $T$ template logits. A Top-$K$ operation selects the indices of the $K$ highest-scoring templates. The selected controller logits are normalized to obtain weights.

The indices themselves are discrete. Training updates the controller through the continuous weights of the selected templates and the downstream objective; no differentiability through the discrete index choice is claimed.

## 6. Support lifting and tail-conditioned attention

For each selected template, its scalar support is weighted by the controller and lifted to the node-embedding feature dimension. The query vector combines

$$
[H_s \; || \; H_t \; || \; E_r].
$$

A tail-conditioned attention mechanism uses this query vector and transformed template representations to assign weights over the selected templates for a particular $(s,r,t)$ candidate.

The weighted template features are aggregated to a fused structural context $\widetilde m_{s,r,t}$. This context can differ between two candidate tails even when they share the same source and relation.

## 7. Final link scorer

The final predictor receives the concatenated vector

$$
u_{s,r,t} =
[H_s \; || \; H_t \; || \; E_r \; || \; \widetilde m_{s,r,t}]
$$

and applies a small MLP. The public implementation returns the **raw output logit**, so training can use BCE-with-logits and ranking can avoid saturation-related ties. A sigmoid may be applied to interpret the output as a probability, but it is not required for ranking.

## 8. Training objective

Each training group contains one positive tail and 23 type-consistent negative tails ($G=24$). The manuscript gives

$$
\mathcal L = \mathcal L_{\mathrm{BCE}} + 0.5 \mathcal L_{\mathrm{GCE}}.
$$

BCE treats the individual candidate labels as binary outcomes. Grouped cross-entropy encourages the positive candidate to outrank the other tails within its sampled training group.

## 9. Implementation scope

`MAPLE_Experiments.ipynb` currently provides the DBLP and LastFM implementations from the shared experimental script. The IMDb, MovieLens, and HGB-Freebase implementations are not part of this stage. This document explains the manuscript method; it does not claim a single notebook has reproduced every reported experimental result.
