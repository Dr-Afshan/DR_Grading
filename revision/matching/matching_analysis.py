"""Effect of histogram matching: external evaluation of the saved models with and without it.
Table 14 values, paired matched-minus-unmatched contrasts, unmatched gaps and threshold analysis."""
import json, glob, os
import numpy as np, pandas as pd
from scipy.stats import rankdata
B, SEED = 5000, 42
def auc(y, s):
    k = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (k[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
W = (np.arange(5)[:, None] - np.arange(5)) ** 2
def qwk(t, p):
    O = np.bincount(t * 5 + p, minlength=25).reshape(5, 5)
    return 1 - (W * O).sum() / ((W * np.outer(O.sum(1), O.sum(0))).sum() / len(t))
def ops(t, p): y = t >= 2; q = p >= 2; return q[y].mean(), (~q[~y]).mean()
def full(d, i=slice(None)):
    t, p, s = d.y_true.values[i], d.y_pred.values[i], d.p_ge2.values[i]; a, b = ops(t, p)
    return np.array([qwk(t, p), auc(t >= 2, s), a, b, (abs(t - p) <= 1).mean()])
N = ["qwk", "auroc", "sensitivity", "specificity", "within_one"]
ci = lambda R: np.percentile(R, [2.5, 97.5], axis=0).round(4)
load = lambda f: pd.read_csv(f)
runs = {os.path.basename(f)[5:-4]: load(f) for f in sorted(glob.glob("pred_*.csv"))}
rng = np.random.default_rng(SEED); out = {"runs": {}, "paired": {}, "gaps": {}, "threshold": {}}
def ece(y, s):
    k = np.minimum((s * 10).astype(int), 9); return sum((k == b).mean() * abs(s[k == b].mean() - y[k == b].mean()) for b in range(10) if (k == b).any())
for k, d in runs.items():
    R = np.array([full(d, rng.integers(0, len(d), len(d))) for _ in range(B)]); C = ci(R); e = full(d); y = d.y_true.values >= 2
    out["runs"][k] = {n: [round(e[j], 4), *C[:, j]] for j, n in enumerate(N)} | {"brier": round(((d.p_ge2 - y) ** 2).mean(), 4), "ece": round(ece(y, d.p_ge2.values), 4)}
PAIR = {"zeroshot": "zeroshot_messidor", "armA": "armA_messidor", "armB": "armB_aptos"}
IND = {"zeroshot": "../zeroshot/predictions_aptos_test.csv", "armA": "../bidirectional/predictions_armA_aptos_to_messidor_indomain.csv", "armB": "../bidirectional/predictions_armB_messidor_to_aptos_indomain.csv"}
for a, base in PAIR.items():
    m, u = runs[base + "_matched_original"], runs[base + "_unmatched"]; assert (m.id_code == u.id_code).all()
    R = []; G = []; ind = load(IND[a])
    for _ in range(B):
        i = rng.integers(0, len(u), len(u)); fu = full(u, i); R.append(fu - full(m, i)); G.append(full(ind, rng.integers(0, len(ind), len(ind))) - fu)
    e = full(u) - full(m); C = ci(np.array(R)); out["paired"][a] = {n: [round(e[j], 4), *C[:, j]] for j, n in enumerate(N)}
    e = full(ind) - full(u); C = ci(np.array(G)); out["gaps"][a] = {n: [round(e[j], 4), *C[:, j]] for j, n in enumerate(N)}
# joint cross-arm contrast without matching (shared images resampled together)
def prep(ext, ind):
    m = ext.merge(ind, on="id_code", how="left", suffixes=("_e", "_i"), indicator=True, validate="1:1"); s = (m._merge == "both").values
    m = pd.concat([m[s], m[~s]]); n = int(s.sum()); return dict(y=m.y_true_e.values >= 2, se=m.p_ge2_e.values, si=m.p_ge2_i.values[:n], n=n, N=len(m))
P, M = prep(runs["armB_aptos_unmatched"], load(IND["armA"])), prep(runs["armA_messidor_unmatched"], load(IND["armB"]))
def st(ip, im):
    a, b = ip[:P["n"]], im[:M["n"]]; A = auc(P["y"][a], P["si"][a]) - auc(M["y"][im], M["se"][im]); Bb = auc(M["y"][b], M["si"][b]) - auc(P["y"][ip], P["se"][ip]); return A, Bb, A - Bb
dr = lambda D: np.r_[rng.integers(0, D["n"], D["n"]), rng.integers(D["n"], D["N"], D["N"] - D["n"])]
C = ci(np.array([st(dr(P), dr(M)) for _ in range(B)])); e = st(np.arange(P["N"]), np.arange(M["N"]))
out["cross_arm_auroc_unmatched"] = {n: [round(e[j], 4), *C[:, j]] for j, n in enumerate(["gap_A", "gap_B", "difference"])}
def fit(y, s): q = np.sort(s[y])[::-1]; return q[int(np.ceil(.8 * len(q) - 1e-9)) - 1]
for k, d in runs.items():
    y, s = d.y_true.values >= 2, d.p_ge2.values; o = lambda y, s, t: ((s[y] >= t).mean(), (s[~y] < t).mean())
    r = {"apparent_80": np.round(o(y, s, fit(y, s)), 4).tolist(), "p_ge2_0.5": np.round([(s[y] > .5).mean(), (s[~y] <= .5).mean()], 4).tolist()}
    th = np.unique(s); r["any_80_95"] = bool(max((s[~y] < t).mean() for t in th if (s[y] >= t).mean() >= .8) >= .95)
    g = np.random.default_rng(SEED); q = []
    for _ in range(400): i = g.permutation(len(y)); c, v = i[:100], i[100:]; q.append(o(y[v], s[v], fit(y[c], s[c])))
    q = np.array(q); r["n100_mean_sd"] = [np.round(q.mean(0), 4).tolist(), np.round(q.std(0, ddof=1), 4).tolist()]; out["threshold"][k] = r
json.dump(out, open("matching_analysis.json", "w"), indent=1, default=float)
for sec, v in out.items():
    print("==", sec)
    for k, x in v.items(): print(k, {a: ([float(z) for z in b] if isinstance(b, list) and not isinstance(b[0], list) else b) for a, b in x.items()} if isinstance(x, dict) else [float(z) for z in x])
