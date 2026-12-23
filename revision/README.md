# Reproducibility artifacts

Manuscript: *Referral threshold recalibration of a diabetic retinopathy grader on an unseen dataset
recovers sensitivity at the expense of specificity*
Discover Computer Vision, submission 5d1fa660-1f7f-4d7a-8ad0-510ee79625f0

The values in Tables 9 to 14 of the manuscript can be recomputed from the files here
without a GPU and without the image collections.

## zeroshot/ — Section 3.6 and Results 4.7, 4.8

APTOS 2019 fitting partition of 2,563 images; checkpoint selected on 549 APTOS
validation images; evaluation on 550 held-out APTOS images and all 1,744 gradable
Messidor-2 images.

| File | Contents |
|---|---|
| `split_manifest.csv` | partition assignment for every image |
| `zeroshot_aptos_only_history.json` | per-epoch loss, training and validation QWK |
| `predictions_aptos_test.csv`, `predictions_messidor_eval.csv` | per-image reference grade, predicted grade and the four threshold probabilities |
| `calibration_*.csv` | reliability tables, ten equal-width bins |
| `cutpoints_*.csv` | referral sensitivity and specificity at each ordinal cut-point |
| `gap_test.json`, `revision_analysis.json` | bootstrap gap test and the full metric set |
| `grade_counts.csv` | grade distribution per partition |
| `dr_grading_zeroshot_complete.ipynb` | the notebook that produced the above |

## bidirectional/ — Section 3.7 and Results 4.9

Both directions of transfer with training-set size matched at 1,220 fitting images per
arm. Arm A is fitted on APTOS and evaluated on all of Messidor-2; arm B is fitted on
Messidor-2 and evaluated on all of APTOS. Each arm selects its checkpoint on its own
262-image validation partition.

| File | Contents |
|---|---|
| `predictions_armA_aptos_to_messidor_indomain.csv` | arm A, 262 held-out APTOS images |
| `predictions_armA_aptos_to_messidor_external.csv` | arm A, all 1,744 Messidor-2 images |
| `predictions_armB_messidor_to_aptos_indomain.csv` | arm B, 262 held-out Messidor-2 images |
| `predictions_armB_messidor_to_aptos_external.csv` | arm B, all 3,662 APTOS images |
| `arm*_history.json` | per-epoch loss, training and validation QWK; retained epoch |
| `bidirectional_analysis.json` | the full metric set, gap tests and threshold sweeps |
| `recompute_bidirectional.py` | regenerates `bidirectional_analysis.json` from the four prediction files |
| `dr_grading_bidirectional_executed.ipynb` | the executed notebook that produced the predictions |
| `aptos_split_manifest.csv`, `messidor2_split_manifest.csv` | partition of every image; the Messidor-2 file also gives the pooled-design partition |
| `messidor2_extension_inferred_examinations.csv` | fellow-eye groups inferred from Messidor-Extension filenames |

Each prediction file carries `id_code`, `y_true`, `y_pred` and `p_ge1` to `p_ge4`, the
sigmoids of the four ordinal threshold logits. `p_ge2` is the referral score used for
AUROC, Brier score, expected calibration error and all threshold analyses.

## Commands

Run each from its own folder (Python 3, numpy, pandas, scipy, scikit-learn):

| Command | Reproduces |
|---|---|
| `bidirectional/recompute_bidirectional.py` | Table 12, and point estimates and the sensitivity row of Table 13 |
| `bidirectional/auroc_paired_contrast.py` | Table 13 QWK and AUROC intervals, resampling shared images jointly |
| `bidirectional/examination_linkage.py` | inferred fellow-eye pairs, overlap counts, examination-level intervals |
| `matching/matching_analysis.py` | Table 14 and all intervals in Section 4.10 |
| `zeroshot/threshold_recalibration.py` | Table 11: 400 repeats per size, seed 42, per-repeat results saved |

`recompute_bidirectional.py` also prints QWK contrast intervals that treat the evaluation sets as
independent. The manuscript uses the joint intervals from `auroc_paired_contrast.py`.

## Execution record

Matched-size experiment: Tesla T4, PyTorch 2.11.0+cu130, timm 1.0.30, albumentations 2.0.8
(from the executed notebook). Retained epochs: arm A 6 (validation QWK 0.8739), arm B 9 (0.7113).
Zero-shot experiment: retained epoch 8 (0.8958). Its notebook here is the source version without
saved outputs. Training is not bitwise reproducible even with a fixed seed.

Checkpoints (about 64 MB each) are not in this archive and are supplied as separate files:
`zeroshot_aptos_only_best.pt`, `armA_aptos_to_messidor_best.pt`, `armB_messidor_to_aptos_best.pt`.

## matching/ and labels/

`matching/pred_*.csv` holds per-image predictions of the saved models with and without histogram matching,
from a CPU run (PyTorch 2.11.0+cpu, timm 1.0.30, albumentations 2.0.8). The executed notebook, with its outputs, is
`matching/final_checks_cpu_executed.ipynb`. `labels/label_comparison.json`
and `label_comparison_rows.csv` compare the Messidor-2 grades with `google-brain/messidor2-dr-grades`:
1,744 of 1,744 identical; the four extra records there are ungradable.

### Reference images used for matching

| Run | Reference |
|---|---|
| `zeroshot_messidor_matched_original` | 5b32ece9c627.png |
| `zeroshot_messidor_unmatched` | none |
| `zeroshot_messidor_matched_alt1` | ba4e62c11cc0.png |
| `zeroshot_messidor_matched_alt2` | 6b7cf869622a.png |
| `zeroshot_messidor_matched_alt3` | e66ad813a508.png |
| `armA_messidor_matched_original` | 06586082a24d.png |
| `armA_messidor_unmatched` | none |
| `armA_messidor_matched_alt1` | 9e2a8135f471.png |
| `armA_messidor_matched_alt2` | 22ce8ef69357.png |
| `armA_messidor_matched_alt3` | e62490b7d0e9.png |
| `armB_aptos_unmatched` | none |
| `armB_aptos_matched_original` | 20060407_40582_0200_PP.png |

### Checkpoints (SHA-256)

| File | SHA-256 |
|---|---|
| `armA_aptos_to_messidor_best.pt` | `a3eea94b984d127b9f9113f307cf4289b49ea3a671c43106e9121c30ac42e5fa` |
| `armB_messidor_to_aptos_best.pt` | `a196bf2a39aae2767f66b0e73cdc35182b2d3983fd52a6ef76c68be98c11b649` |
| `zeroshot_aptos_only_best.pt` | `d3beba274c6c9f80df1a6f780e64ae93843791a7d1232311382f26222f125d18` |
