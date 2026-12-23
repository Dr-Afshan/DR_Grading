"""Table 11: repeated threshold fitting on random Messidor-2 calibration subsets."""
import json, sys
import numpy as np, pandas as pd
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42
REPEATS, TARGET = 400, 0.80
d = pd.read_csv("predictions_messidor_eval.csv"); y = d.y_true.values >= 2; s = d.p_ge2.values
def fit(y, s):                            # highest threshold with sensitivity >= TARGET, rule: score >= threshold
    q = np.sort(s[y])[::-1]; return q[int(np.ceil(TARGET * len(q) - 1e-9)) - 1]
def op(y, s, t): return (s[y] >= t).mean(), (s[~y] < t).mean()
rng = np.random.default_rng(SEED); rows, summ = [], []
for n in (50, 100, 200, 500):
    for k in range(REPEATS):
        i = rng.permutation(len(y)); c, e = i[:n], i[n:]
        t = fit(y[c], s[c]); rows.append((n, k, t, *op(y[e], s[e], t)))
R = pd.DataFrame(rows, columns=["n_calibration", "repeat", "threshold", "sensitivity", "specificity"])
R.to_csv("threshold_recalibration_repeats.csv", index=False)
g = R.groupby("n_calibration").agg(sens=("sensitivity", "mean"), sens_sd=("sensitivity", "std"), spec=("specificity", "mean"), spec_sd=("specificity", "std"), thr_median=("threshold", "median"), thr_mean=("threshold", "mean"))
t = fit(y, s); print(g.round(4)); print("apparent, all images", round(t, 4), np.round(op(y, s, t), 4)); print("unadjusted p_ge2 > 0.5", np.round(op(y, s, 0.5), 4))
g.round(6).to_csv("threshold_recalibration_summary.csv")
