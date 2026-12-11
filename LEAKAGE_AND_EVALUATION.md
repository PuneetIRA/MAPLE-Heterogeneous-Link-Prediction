# Leakage prevention and evaluation audit

The interpretation of algebraic path supports depends on **which edges are permitted in each computation**. The graph used to evaluate a held-out link must not already contain that same link or its reverse.

## Graphs used at each stage

| Stage | Target edges available to graph encoder and path-support matrices |
|---|---|
| Train | Training target edges, with the scored training minibatch positives and corresponding reverse copies removed |
| Validation | Training target edges only |
| Test | Training + validation target edges only |

Non-target relations may remain as part of the permitted heterogeneous graph structure. Test target edges are excluded from both the R-GCN message-passing graph and the algebraic adjacency matrices.

## Exact reverse-edge control

For each target relation, the code looks for its exact reverse edge type. It verifies that the reverse edge set corresponds to the forward set, then uses a synchronized `RandomLinkSplit` configuration.

Why this matters: removing only the forward edge while leaving its reverse can reveal the same pair to a relation-aware model or a path-support computation.

## Training minibatch masking

A training edge is a legitimate positive label, but if the same edge remains in the message-passing graph during its own scoring step, the model could exploit the direct observed connection.

For a minibatch:

1. Record the positive source–tail pairs being scored.
2. Remove the scored pairs and their reverse counterparts from the current structural graph.
3. Build the R-GCN edge list and sparse relation adjacencies from the masked graph.
4. Compute the embeddings and meta-path supports from that shared masked graph.
5. Train the decoder using positive and sampled negative tails.

The notebook performs a forbidden-pair audit on the first batch and split-level audits for train, validation and test.

## Candidate filtering is not graph construction

Filtering negative examples from the **test candidate pool** may use knowledge of the positive-edge set to avoid labeling a known true link as negative. This is separate from constructing the model's encoder graph.

The full set of positives must not be inserted into the test encoder or algebraic path-support matrices. The published script records both filtering logic and the graph audit.

## Evaluation definitions

**AUC:** Area under ROC using one positive and one filtered negative candidate per query.

**Micro-F1 and Macro-F1:** Computed using a decision threshold selected from the retained validation checkpoint by Youden's index.

**MRR:** Sampled filtered-tail reciprocal rank over 1 positive and 99 negatives. The code calculates rank from **raw prediction logits**, avoiding float32 sigmoid saturation ties.

**Hits@K:** Fraction of sampled query groups whose positive candidate lies within the first K ranks.

These are candidate-sampled evaluation statistics, not full ranking against every possible tail.

## Checklist for a verified reproduction

- [ ] Dataset identities and edge counts match the archived experimental dataset.
- [ ] Forward and reverse target links are synchronized.
- [ ] No validation/test target edges or their reverse copies appear in the training graph.
- [ ] No test target edges or their reverses appear in the test graph.
- [ ] Training minibatch masking succeeds.
- [ ] Validation threshold is selected only from validation data.
- [ ] Test candidates are created after configuration and checkpoint selection.
- [ ] The sampled MRR candidate sets match those used for the final report.
- [ ] Per-seed metrics match the archived run outputs.

The notebook exposes several of these checks, but the present repository release has not been independently executed and audited end to end.
