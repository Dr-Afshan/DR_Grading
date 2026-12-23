# Diabetic retinopathy grading across datasets

Code and evidence for:

> **Referral threshold recalibration of a diabetic retinopathy grader on an unseen dataset recovers sensitivity at the expense of specificity**
> Afshan Hashmi, Tuwaiq Research and Development Centre, Tuwaiq Academy, Riyadh, Saudi Arabia. Manuscript under review.

An earlier preprint, [arXiv:2604.17341](https://arxiv.org/abs/2604.17341), covers the pooled-training study only.

## Main results

| Design | Training images | In-domain QWK | Messidor-2 QWK |
|---|---|---|---|
| Pooled (APTOS validation; Messidor-2 held-out images) | 4,149 from both collections | 0.882 | 0.679 |
| Zero-shot (held-out APTOS test; all Messidor-2) | 2,563 from APTOS | 0.875 | 0.430 |

In the zero-shot design, referral AUROC was 0.982 on APTOS and 0.755 on Messidor-2. Adjusting the referral threshold on 100 labelled Messidor-2 images gave a mean sensitivity of 0.789 and specificity of 0.536.

These figures include histogram matching of the external images to one reference image. The saved models were also evaluated without it:

| Model | In-domain AUROC | External AUROC, matched | External AUROC, not matched |
|---|---|---|---|
| Zero-shot, APTOS to Messidor-2 | 0.982 | 0.755 | 0.798 |
| 1,220 images, APTOS to Messidor-2 | 0.976 | 0.639 | 0.789 |
| 1,220 images, Messidor-2 to APTOS | 0.889 | 0.511 | 0.924 |

The loss from APTOS to Messidor-2 remains without matching. The loss from Messidor-2 to APTOS does not.

## Limits

- The comparisons use one retained fit per configuration. Variability between runs is not estimated.
- The pooled Messidor-2 split is not examination-disjoint, under fellow-eye pairs inferred from filenames.
- The effect of histogram matching was tested after the main results were known, with few reference images.
- APTOS and Messidor-2 labels were produced under different procedures.

**Changes from earlier versions of this README.** The previous three-seed summary (0.689 +/- 0.021) and the statement that the model keeps its ordering but loses calibration are withdrawn. The complete per-run record for the three-seed summary is not available, and the new experiments show that discrimination also falls.

## Contents

| Path | Contents |
|---|---|
| `notebooks/dr_grading_complete.ipynb` | pooled-training pipeline |
| `src/`, `scripts/`, `configs/`, `tests/` | the same pipeline as scripts |
| `revision/zeroshot/` | zero-shot notebook, split manifest, per-image predictions, Table 11 script |
| `revision/bidirectional/` | matched-size executed notebook, manifests, per-image predictions, Table 12 and 13 scripts, fellow-eye linkage |
| `revision/matching/` | evaluations with and without histogram matching, Table 14 script |
| `revision/labels/` | image-level comparison of the Messidor-2 grades with the original release |

See `revision/README.md` for the command behind each table. Model checkpoints are in the archived release.

## Datasets

Neither dataset is redistributed here. APTOS 2019 is available from the Kaggle competition. The Messidor-2 images and labels used here came from the Kaggle dataset `talhakhan1988/messidor-unprocessed`; the original collection is distributed by ADCIS.

## License

MIT for the code. The datasets are governed by their own licences.
