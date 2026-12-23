"""Bidirectional matched-size transfer: full metric set from per-image predictions."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix, roc_auc_score, roc_curve

LABELS = [0, 1, 2, 3, 4]
RNG_SEED = 42
NBOOT = 5000

FILES = {
    "armA_indomain": "predictions_armA_aptos_to_messidor_indomain.csv",
    "armA_external": "predictions_armA_aptos_to_messidor_external.csv",
    "armB_indomain": "predictions_armB_messidor_to_aptos_indomain.csv",
    "armB_external": "predictions_armB_messidor_to_aptos_external.csv",
}


def qwk(t, p):
    return cohen_kappa_score(t, p, weights="quadratic", labels=LABELS)


def within1(t, p):
    return float(np.mean(np.abs(t - p) <= 1))


def within1_floor(t):
    """Best constant prediction's within-one-grade agreement."""
    return max(float(np.mean(np.abs(t - g) <= 1)) for g in LABELS)


def acc_floor(t):
    return max(float(np.mean(t == g)) for g in LABELS)


def wilson(k, n, z=1.959963985):
    if n == 0:
        return (float("nan"), float("nan"))
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def newcombe(k1, n1, k2, n2):
    """Hybrid score interval for p1 - p2."""
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = k1 / n1 - k2 / n2
    lo = d - np.sqrt((k1 / n1 - l1) ** 2 + (u2 - k2 / n2) ** 2)
    hi = d + np.sqrt((u1 - k1 / n1) ** 2 + (k2 / n2 - l2) ** 2)
    return d, max(-1.0, lo), min(1.0, hi)


def brier(y_bin, p):
    return float(np.mean((p - y_bin) ** 2))


def ece(y_bin, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.sum():
            tot += m.mean() * abs(p[m].mean() - y_bin[m].mean())
    return float(tot)


def boot_ci(fn, n, seed=RNG_SEED, nboot=NBOOT):
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(nboot):
        i = rng.integers(0, n, n)
        try:
            draws.append(fn(i))
        except ValueError:
            continue
    a = np.asarray(draws, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)), a


def report(df, name):
    t = df.y_true.values.astype(int)
    p = df.y_pred.values.astype(int)
    s = df.p_ge2.values.astype(float)
    yb = (t >= 2).astype(int)
    pb = (p >= 2).astype(int)

    tp = int(((yb == 1) & (pb == 1)).sum())
    fn_ = int(((yb == 1) & (pb == 0)).sum())
    tn = int(((yb == 0) & (pb == 0)).sum())
    fp = int(((yb == 0) & (pb == 1)).sum())
    npos, nneg = tp + fn_, tn + fp

    sens, spec = tp / npos, tn / nneg
    n = len(t)

    qlo, qhi, _ = boot_ci(lambda i: qwk(t[i], p[i]), n)
    alo, ahi, _ = boot_ci(lambda i: roc_auc_score(yb[i], s[i]), n)

    return {
        "name": name,
        "n": n,
        "n_referable": npos,
        "prevalence": round(npos / n, 4),
        "qwk": round(qwk(t, p), 4),
        "qwk_ci": [round(qlo, 4), round(qhi, 4)],
        "linear_kappa": round(cohen_kappa_score(t, p, weights="linear", labels=LABELS), 4),
        "accuracy": round(float(np.mean(t == p)), 4),
        "accuracy_floor": round(acc_floor(t), 4),
        "within_one": round(within1(t, p), 4),
        "within_one_floor": round(within1_floor(t), 4),
        "sensitivity": round(sens, 4),
        "sensitivity_ci": [round(v, 4) for v in wilson(tp, npos)],
        "specificity": round(spec, 4),
        "specificity_ci": [round(v, 4) for v in wilson(tn, nneg)],
        "auroc": round(float(roc_auc_score(yb, s)), 4),
        "auroc_ci": [round(alo, 4), round(ahi, 4)],
        "brier": round(brier(yb, s), 4),
        "ece": round(ece(yb, s), 4),
        "counts": {"tp": tp, "fn": fn_, "tn": tn, "fp": fp},
        "confusion": confusion_matrix(t, p, labels=LABELS).tolist(),
    }


def gap(dfa, dfb, name, seed=RNG_SEED, nboot=NBOOT):
    """QWK and sensitivity gap, in-domain minus external."""
    ta, pa = dfa.y_true.values.astype(int), dfa.y_pred.values.astype(int)
    tb, pb = dfb.y_true.values.astype(int), dfb.y_pred.values.astype(int)
    rng = np.random.default_rng(seed)
    na, nb = len(ta), len(tb)
    d = []
    for _ in range(nboot):
        ia, ib = rng.integers(0, na, na), rng.integers(0, nb, nb)
        try:
            d.append(qwk(ta[ia], pa[ia]) - qwk(tb[ib], pb[ib]))
        except ValueError:
            continue
    d = np.asarray(d)

    ya, qa = (ta >= 2).astype(int), (pa >= 2).astype(int)
    yb_, qb = (tb >= 2).astype(int), (pb >= 2).astype(int)
    k1, n1 = int(((ya == 1) & (qa == 1)).sum()), int((ya == 1).sum())
    k2, n2 = int(((yb_ == 1) & (qb == 1)).sum()), int((yb_ == 1).sum())
    sd, slo, shi = newcombe(k1, n1, k2, n2)

    return {
        "name": name,
        "qwk_gap": round(qwk(ta, pa) - qwk(tb, pb), 4),
        "qwk_gap_ci": [round(float(np.percentile(d, 2.5)), 4),
                       round(float(np.percentile(d, 97.5)), 4)],
        "frac_replicates_le_zero": round(float((d <= 0).mean()), 5),
        "sens_gap": round(sd, 4),
        "sens_gap_ci": [round(slo, 4), round(shi, 4)],
    }


data = {k: pd.read_csv(v) for k, v in FILES.items()}
out = {"reports": {k: report(v, k) for k, v in data.items()}}
out["gaps"] = {
    "armA": gap(data["armA_indomain"], data["armA_external"], "APTOS -> Messidor-2"),
    "armB": gap(data["armB_indomain"], data["armB_external"], "Messidor-2 -> APTOS"),
}

# Does the external drop differ between the two directions?
rng = np.random.default_rng(RNG_SEED)
gaps_a, gaps_b = [], []
sets = {k: (v.y_true.values.astype(int), v.y_pred.values.astype(int)) for k, v in data.items()}
for _ in range(NBOOT):
    draw = {}
    for k, (t, p) in sets.items():
        i = rng.integers(0, len(t), len(t))
        draw[k] = qwk(t[i], p[i])
    gaps_a.append(draw["armA_indomain"] - draw["armA_external"])
    gaps_b.append(draw["armB_indomain"] - draw["armB_external"])
diff = np.asarray(gaps_a) - np.asarray(gaps_b)
out["gap_of_gaps"] = {
    "observed": round(out["gaps"]["armA"]["qwk_gap"] - out["gaps"]["armB"]["qwk_gap"], 4),
    "ci": [round(float(np.percentile(diff, 2.5)), 4), round(float(np.percentile(diff, 97.5)), 4)],
    "frac_le_zero": round(float((diff <= 0).mean()), 5),
}

# Missed-referral anatomy on each external set
anat = {}
for arm, key in [("armA", "armA_external"), ("armB", "armB_external")]:
    d = data[key]
    ref = d[d.y_true >= 2]
    missed = ref[ref.y_pred < 2]
    anat[arm] = {
        "n_referable": int(len(ref)),
        "n_missed": int(len(missed)),
        "missed_frac": round(len(missed) / len(ref), 4),
        "missed_with_p_ge2_below_0.1": int((missed.p_ge2 < 0.1).sum()),
        "missed_predicted_grade0": int((missed.y_pred == 0).sum()),
        "missed_undercall_2plus": int(((missed.y_true - missed.y_pred) >= 2).sum()),
        "mean_p_ge2_on_missed": round(float(missed.p_ge2.mean()), 4),
    }
out["missed_anatomy"] = anat

# Oracle threshold sweep on each external set: can any cut-point reach 80/95?
sweep = {}
for arm, key in [("armA", "armA_external"), ("armB", "armB_external")]:
    d = data[key]
    yb = (d.y_true.values >= 2).astype(int)
    s = d.p_ge2.values
    fpr, tpr, thr = roc_curve(yb, s)
    spec = 1 - fpr
    ok80 = np.where(tpr >= 0.80)[0]
    ok90 = np.where(tpr >= 0.90)[0]
    j = int(np.argmax(tpr - fpr))
    meets = bool(np.any((tpr >= 0.80) & (spec >= 0.95)))
    sweep[arm] = {
        "meets_80_95": meets,
        "at_sens80": {"threshold": round(float(thr[ok80[0]]), 4),
                      "sensitivity": round(float(tpr[ok80[0]]), 4),
                      "specificity": round(float(spec[ok80[0]]), 4)},
        "at_sens90": {"threshold": round(float(thr[ok90[0]]), 4),
                      "sensitivity": round(float(tpr[ok90[0]]), 4),
                      "specificity": round(float(spec[ok90[0]]), 4)},
        "youden": {"threshold": round(float(thr[j]), 4),
                   "sensitivity": round(float(tpr[j]), 4),
                   "specificity": round(float(spec[j]), 4)},
        "max_spec_at_sens_ge_80": round(float(spec[ok80].max()), 4),
    }
out["oracle_sweep"] = sweep

print(json.dumps(out, indent=2))
with open("bidirectional_analysis.json", "w") as f:
    json.dump(out, f, indent=2)
