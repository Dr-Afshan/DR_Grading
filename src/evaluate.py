"""Metrics.

Quadratic weighted kappa is the headline number, but on its own it hides the
thing this paper is actually about. The within-one-grade rate and the
referable-DR operating point are what separate a model that has lost its
ordering from one that has only lost its thresholds, so both are computed
here alongside kappa and reported together.

Confidence intervals come from bootstrapping the evaluation set. They are not
optional: a kappa of 0.679 on 524 images carries roughly +/- 0.06 of
uncertainty, and quoting it bare invites comparisons it cannot support.
"""

import numpy as np
import torch
from sklearn.metrics import cohen_kappa_score, confusion_matrix

LABELS = [0, 1, 2, 3, 4]
REFERABLE_FROM = 2


@torch.no_grad()
def collect_predictions(model, loader, device, dual=True):
    """Single deterministic forward pass per image. No TTA, no post-hoc shift."""
    model.eval()
    y_true, y_pred = [], []
    for batch in loader:
        xa, xb, y = batch[0], batch[1], batch[2]
        xa = xa.to(device)
        xb = xb.to(device) if dual else None
        logits = model(xa, xb) if dual else model(xa)
        y_pred.extend(model.predict(logits).cpu().tolist())
        y_true.extend(y.tolist())
    return np.array(y_true), np.array(y_pred)


def within_one(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred) <= 1))


def referable_operating_point(y_true, y_pred, threshold=REFERABLE_FROM):
    """Sensitivity and specificity for the referable/not-referable decision."""
    t = (y_true >= threshold).astype(int)
    p = (y_pred >= threshold).astype(int)
    tp = int(((t == 1) & (p == 1)).sum())
    fn = int(((t == 1) & (p == 0)).sum())
    tn = int(((t == 0) & (p == 0)).sum())
    fp = int(((t == 0) & (p == 1)).sum())
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    return sens, spec


def per_grade_table(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    rows = []
    for i in LABELS:
        support = int(cm[i].sum())
        predicted = int(cm[:, i].sum())
        tp = int(cm[i, i])
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        rows.append({
            "grade": i, "n": support,
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
        })
    return rows


def bootstrap_ci(y_true, y_pred, statistic, n_boot=5000, seed=42, alpha=0.05):
    """Percentile interval for any statistic(y_true, y_pred)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            draws.append(statistic(y_true[idx], y_pred[idx]))
        except ValueError:
            continue
    draws = np.asarray(draws)
    lo, hi = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def _qwk(t, p):
    return cohen_kappa_score(t, p, weights="quadratic", labels=LABELS)


def _accuracy(t, p):
    return float(np.mean(t == p))


def full_report(y_true, y_pred, name="", n_boot=5000, seed=42):
    """Everything the paper reports for one evaluation set."""
    qwk = _qwk(y_true, y_pred)
    acc = _accuracy(y_true, y_pred)
    sens, spec = referable_operating_point(y_true, y_pred)
    return {
        "name": name,
        "n": int(len(y_true)),
        "qwk": round(qwk, 4),
        "qwk_ci": [round(v, 4) for v in bootstrap_ci(y_true, y_pred, _qwk, n_boot, seed)],
        "accuracy": round(acc, 4),
        "accuracy_ci": [round(v, 4) for v in bootstrap_ci(y_true, y_pred, _accuracy, n_boot, seed)],
        "linear_kappa": round(cohen_kappa_score(y_true, y_pred, weights="linear", labels=LABELS), 4),
        "within_one_grade": round(within_one(y_true, y_pred), 4),
        "referable_sensitivity": round(sens, 4),
        "referable_specificity": round(spec, 4),
        "per_grade": per_grade_table(y_true, y_pred),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }


def gap_test(y_true_a, y_pred_a, y_true_b, y_pred_b, n_boot=5000, seed=42):
    """Bootstrap the QWK difference between two evaluation sets.

    This is what licenses calling the generalization gap significant rather
    than just visible.
    """
    rng = np.random.default_rng(seed)
    diffs = []
    na, nb = len(y_true_a), len(y_true_b)
    for _ in range(n_boot):
        ia = rng.integers(0, na, na)
        ib = rng.integers(0, nb, nb)
        diffs.append(_qwk(y_true_a[ia], y_pred_a[ia]) - _qwk(y_true_b[ib], y_pred_b[ib]))
    diffs = np.asarray(diffs)
    return {
        "observed_gap": round(_qwk(y_true_a, y_pred_a) - _qwk(y_true_b, y_pred_b), 4),
        "ci": [round(float(np.percentile(diffs, 2.5)), 4),
               round(float(np.percentile(diffs, 97.5)), 4)],
        "p_gap_le_zero": round(float((diffs <= 0).mean()), 5),
    }
