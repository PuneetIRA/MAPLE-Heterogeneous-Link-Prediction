# Running the MAPLE DBLP/LastFM notebook

## 1. Environment

The revised manuscript reports a Linux/Python 3.10.14 environment with PyTorch 2.7.1+cu128, CUDA 12.8, cuDNN 9.7.1, and PyTorch Geometric 2.7.0. Running the code requires a mutually compatible installation of PyTorch, PyTorch Geometric and `torch_sparse`.

See `requirements.txt` for Python package targets. PyTorch/CUDA and `torch_sparse` binary compatibility is environment-specific: do not assume an unqualified `pip install torch-sparse` is sufficient for every GPU environment.

The notebook also uses NumPy, scikit-learn, SciPy, Matplotlib, and Jupyter.

## 2. Acquire processed dataset files

This repository does not include datasets. The notebook checks for:

```text
dataset/DBLP/processed/data.pt
dataset/LastFM/processed/data.pt
```

Or configure `MAPLE_DBLP_ROOT` / `MAPLE_LASTFM_ROOT` to point to each dataset root. Paths should be set before starting the notebook kernel.

**Offline behavior:** The notebook deliberately checks for locally existing `processed/data.pt`. If missing, it stops rather than silently downloading new files. This helps avoid inadvertently evaluating a different processed dataset.

## 3. Select a single experiment

Open `MAPLE_Experiments.ipynb`, find the section titled **Select dataset and manuscript-matched configuration**, and set:

```python
DATASET = "DBLP"
```

or

```python
DATASET = "LastFM"
```

Restart the kernel after changing the dataset so that the configuration and global data objects are reinitialized consistently. Run cells from top to bottom.

## 4. What the training notebook does

It performs the following sequence:

1. Read the processed heterogeneous graph.
2. Check dataset identity and target relation.
3. Locate and verify the exact reverse relation.
4. Generate seeded 80/10/10 splits.
5. Create train, validation and test graph structures with leakage checks.
6. Enumerate schema-valid path templates.
7. Construct a two-layer R-GCN and MAPLE decoder.
8. Train with batch target/reverse masking and a BCE-plus-GCE objective.
9. Retain the validation-AUC-selected checkpoint.
10. Evaluate AUC, F1 and sampled filtered-tail ranking from saved candidate sets.
11. Export per-seed audit records, summaries and figures.

The notebook uses `C.tune=False` by default to retain fixed main settings. Its optional tuning functions are present for reference; using them creates a different experimental configuration.

## 5. Generated outputs

The script saves records in a local run directory under `MAPLE_REVISED_5SEED/`, which is ignored by Git. Depending on the chosen configuration, each seed's directory may include:

```text
seed_<seed>/
├── split_and_eval_candidates.npz
├── protocol_metadata.json
├── validation_history.csv
├── test_scores_ROC.npz
└── mrr_per_query.npz
```

It also exports CSV/JSON aggregate metrics and ROC/convergence/loss plots. Optional model checkpoints are only written if checkpoint saving is enabled.

Do not publish output archives as verified manuscript results without comparing them to the final original runs.

## 6. Frequent issues

### `processed/data.pt` not found

Set the dataset-root environment variable to the correct local directory or prepare the expected PyG processed dataset using the original preprocessing pipeline. Do not bypass the dataset identity check.

### Missing `torch_sparse`

Install a binary compatible with the exact PyTorch and CUDA versions in the environment.

### Reverse relation not found / partial overlap

Inspect the dataset schema and preprocessing. The intended audit requires a full exact reverse relation; changing the code to accept a partial reverse set changes the protocol.

### Dataset counts do not match

Do not alter the asserted counts simply to make a different dataset pass. Verify the source data version and preprocessing first.

### CUDA out-of-memory

Review batch sizes and available GPU resources. Reducing batch size or changing the batching scheme can change the optimization trajectory; record any deviation from the paper settings.

### Results differ from the manuscript

Check split/candidate archives, template enumeration order, optimizer steps, dropout, support transformation, data versions and selected checkpoints before making conclusions about performance.

## 7. Interpretation

This public Stage 1 package provides a transparent, inspectable implementation for DBLP and LastFM. It is not currently an independently validated, one-command reproduction of all manuscript tables.
