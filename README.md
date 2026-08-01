# Dual-Resolution Attention-Gated DR Grading with Cross-Domain Evaluation

Code and reproducible experiments for the paper:

> **Dual-Resolution Attention-Gated Deep Learning with Ordinal Regression for Diabetic Retinopathy Grading: A Quantified Assessment of Cross-Domain Generalization**
> Afshan Hashmi, TRDC, Tuwaiq Academy, Riyadh, Saudi Arabia.
> arXiv: [2604.17341](https://arxiv.org/abs/2604.17341)

## What this paper is about

Most published diabetic-retinopathy (DR) grading models report a single accuracy
figure on the dataset they were trained on. This study measures how far that
figure overstates performance on a held-out cohort. The model is trained on a
combined set of APTOS 2019 and a training portion of Messidor-2, and evaluated on
two splits: an in-domain APTOS validation split, and a held-out Messidor-2 test
portion that is excluded from training and from all model selection. Because
APTOS and Messidor-2 are separate multi-centre sources with different imaging
characteristics, the held-out Messidor-2 split probes generalization under a
domain change; the model has seen other Messidor-2 images in training but not
these, and never any signal from them during model selection.

The central finding is a dissociation. Quadratic weighted kappa falls from **0.882
in-domain to 0.679 held-out** for this run (0.689 +/- 0.021 across three random
seeds), and referable-DR sensitivity falls from 0.879 to **0.620** (below the 80%
floor required for screening), while the within-one-grade rate barely moves
(95.5% to 93.7%). The model keeps its *ordering* of disease
severity under domain shift but loses its *calibration* of where the grade
boundaries lie. A multi-seed ablation additionally shows the two headline
architectural components (the attention gate and the use of two distinct
preprocessing pipelines) perform **within noise** of simpler variants on held-out
data, an honest negative result reported in full.

The contribution is therefore methodological: in-domain DR metrics systematically
overstate deployable performance, and this repository provides the code to
reproduce that demonstration end to end.

## Repository structure

```
.
├── notebooks/
│   └── dr_grading_complete.ipynb   Self-contained Kaggle notebook (all experiments)
├── src/
│   ├── preprocess.py               Ben Graham, CLAHE, circle-crop, histogram matching
│   ├── data.py                     Splits, datasets, dual-view loaders
│   ├── model.py                    DRGrader: all variants, ordinal head, fusion
│   ├── train.py                    Training loop with resumable checkpointing
│   ├── evaluate.py                 QWK, within-one-grade, referable DR, bootstrap CIs
│   └── visualize.py                All figures (confusion matrices, curves, samples)
├── scripts/
│   ├── run_training.py             Train a single configuration
│   ├── run_ablation.py             Single-seed component ablation (Table 8)
│   ├── run_multiseed.py            Multi-seed ablation (Table 9)
│   └── dataset_stats.py            Grade counts (Table 2), no GPU needed
├── tests/
│   └── test_metrics.py             Reproduce published metrics from confusion
│                                   matrices without a GPU
├── figures/                        The figures used in the paper
├── configs/default.yaml            All hyperparameters in one place
├── paper/                          The manuscript (docx and pdf)
├── requirements.txt
└── LICENSE                         MIT
```

## The model in one paragraph

Two EfficientNet backbones run in parallel. B0 consumes a Ben Graham-normalised
view at 224x224; B3 consumes a CLAHE-enhanced view at 300x300. A learnable
attention gate fuses the two per image, and an OR-CNN ordinal head (Niu et al.,
2016) models severity as an ordered scale. Two implementation details are
preserved deliberately because the reported numbers depend on them, and both are
switchable in `model.py`: the fusion **truncates** the wider B3 vector to match B0
(`fusion="truncate"`, vs `"project"` for a learned mapping), and the ordinal head
is **OR-CNN**, whose thresholds are not rank-constrained (`head="ornn"`, vs
`"coral"` for the monotonic variant of Cao et al., 2020).

## Reproducing the results

### Fastest path: the notebook

`notebooks/dr_grading_complete.ipynb` is fully self-contained; every function is
defined inline, so nothing needs to be uploaded except the two image datasets. It
was written for Kaggle (free T4 GPU).

1. Create a new Kaggle notebook and import the file.
2. Add two inputs: the **APTOS 2019 Blindness Detection** competition dataset and a
   **Messidor-2** dataset.
3. Set the accelerator to **GPU T4 x2** (not P100; recent PyTorch builds have
   dropped the P100's compute capability, and the notebook's Section 1 checks for
   this before spending any GPU time).
4. Run. Section 8 is a smoke test that reproduces the published metrics in seconds;
   the ablation sections train the variants.

**Reproducing the paper's figures without a GPU.** Section 11e regenerates the
paper's Figures 4 and 5 (the full-model training curves and confusion matrices)
directly from the model's reported confusion-matrix counts, using the same
plotting code as the rest of the notebook. It asserts that those counts reproduce
the headline QWK of 0.882 / 0.679 before drawing, and needs no GPU and no
checkpoint.

### Local path: the scripts

```bash
pip install -r requirements.txt

# Grade counts for Table 2 (no GPU)
python scripts/dataset_stats.py --aptos-dir DIR --messidor-root DIR

# Train the full model
python scripts/run_training.py --aptos-dir DIR --messidor-root DIR --variant full

# Single-seed component ablation (Table 8)
python scripts/run_ablation.py --aptos-dir DIR --messidor-root DIR

# Multi-seed ablation (Table 9)
python scripts/run_multiseed.py --aptos-dir DIR --messidor-root DIR \
    --variants dual_concat dual_same_pre full --seeds 42 1 2
```

### Verify the metrics without any data

The unit tests reconstruct label vectors from the published confusion matrices and
check that `evaluate.py` recomputes the reported numbers. No GPU, no datasets:

```bash
pip install -r requirements.txt
python -m pytest tests/ -v
```

## Which code produces which result

| Paper element | Produced by |
|---|---|
| Table 2 (grade counts) | `scripts/dataset_stats.py` / notebook 9 |
| Table 4 (training trajectory) | `scripts/run_training.py` / notebook 11e |
| Tables 5-7 (headline + gap) | `scripts/run_training.py`, `evaluate.py` |
| Table 8 (single-seed ablation) | `scripts/run_ablation.py` / notebook 10 |
| Table 9 (multi-seed ablation) | `scripts/run_multiseed.py` / notebook 11c |
| Figures 1-3 (samples, preprocessing) | notebook 9b, `visualize.py` |
| Figures 4-5 (full-model curves, confusion) | notebook 11e, `visualize.py` |

## Datasets

Neither dataset is redistributed here.

- **APTOS 2019 Blindness Detection** — available from the Kaggle competition.
- **Messidor-2** — available from the ADCIS / Messidor project under its own terms.
  This work uses the adjudicated-gradable subset with the published grade labels.

## A note on reproducibility and seeding

The multi-seed ablation (`run_multiseed.py`) seeds weight initialisation, the
sampler, augmentation, and cuDNN **before** each model is constructed, so runs at
the same seed are reproducible. The original single-run headline (0.882 / 0.679)
predates this seeding fix; the multi-seed table (0.689 +/- 0.021 held-out) is the
seed-robust result and is the more reliable characterisation of held-out
performance. The gap between in-domain and held-out variance (held-out standard
deviation is three to five times larger) is itself part of the paper's argument.

## Citation

```bibtex
@article{hashmi2026dualresolution,
  title   = {Dual-Resolution Attention-Gated Deep Learning with Ordinal
             Regression for Diabetic Retinopathy Grading: A Quantified
             Assessment of Cross-Domain Generalization},
  author  = {Hashmi, Afshan},
  journal = {arXiv preprint arXiv:2604.17341},
  year    = {2026}
}
```

## License

MIT — see [LICENSE](LICENSE). The datasets are governed by their own licenses.
