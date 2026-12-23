"""Table 13 contrasts with joint resampling of shared images.

Arm A's in-domain test images are a subset of arm B's external set, and the reverse
holds for Messidor-2. Each replicate draws images once per collection, within
in-domain-test / other strata, and scores both models on the same drawn images.
"""
import json
import numpy as np, pandas as pd
from scipy.stats import rankdata
SEED, B = 42, 5000
r = lambda n: pd.read_csv(f"predictions_{n}.csv")
Ai, Ae = r("armA_aptos_to_messidor_indomain"), r("armA_aptos_to_messidor_external")
Bi, Be = r("armB_messidor_to_aptos_indomain"), r("armB_messidor_to_aptos_external")
def auc(y, s):
    k = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (k[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def qwk(t, p):
    O = np.bincount(t * 5 + p, minlength=25).reshape(5, 5); W = (np.arange(5)[:, None] - np.arange(5)) ** 2
    return 1 - (W * O).sum() / ((W * np.outer(O.sum(1), O.sum(0))).sum() / len(t))
def prep(ext, ind):                       # ext: other model on whole collection; ind: this model on its 262 test images
    m = ext.merge(ind, on="id_code", how="left", suffixes=("_e", "_i"), indicator=True, validate="1:1")
    s = (m._merge == "both").values
    assert s.sum() == len(ind) and (m.y_true_e[s] == m.y_true_i[s]).all()
    m = pd.concat([m[s], m[~s]]); n = int(s.sum())
    return dict(y=m.y_true_e.values.astype(int), pe=m.y_pred_e.values.astype(int), se=m.p_ge2_e.values,
                pi=m.y_pred_i.values[:n].astype(int), si=m.p_ge2_i.values[:n], n=n, N=len(m))
P, M = prep(Be, Ai), prep(Ae, Bi)         # APTOS, Messidor-2
def stats(ip, im):
    a, b = ip[:P["n"]], im[:M["n"]]
    f = lambda D, i, ext: (auc(D["y"][i] >= 2, D["se" if ext else "si"][i]), qwk(D["y"][i], D["pe" if ext else "pi"][i]))
    Aind, Bext, Bind, Aext = f(P, a, 0), f(P, ip, 1), f(M, b, 0), f(M, im, 1)
    out = []
    for k in (0, 1):
        ga, gb = Aind[k] - Aext[k], Bind[k] - Bext[k]; out += [ga, gb, ga - gb]
    return out
rng = np.random.default_rng(SEED)
draw = lambda D: np.r_[rng.integers(0, D["n"], D["n"]), rng.integers(D["n"], D["N"], D["N"] - D["n"])]
obs = stats(np.arange(P["N"]), np.arange(M["N"]))
R = np.array([stats(draw(P), draw(M)) for _ in range(B)])
names = ["auroc_gap_A", "auroc_gap_B", "auroc_gap_difference", "qwk_gap_A", "qwk_gap_B", "qwk_gap_difference"]
res = {n: dict(estimate=round(o, 6), ci=[round(x, 6) for x in np.percentile(R[:, i], [2.5, 97.5])]) for i, (n, o) in enumerate(zip(names, obs))}
json.dump(dict(seed=SEED, replicates=B, results=res), open("paired_contrasts.json", "w"), indent=2)
print(json.dumps(res, indent=1))
