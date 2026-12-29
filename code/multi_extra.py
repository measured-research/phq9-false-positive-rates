"""Two published-type models added to multi_fit.py's comparison: ER (extreme response style: all thresholds spread around the item's centre) and MZ (multidimensional zero-inflated graded response model, Magnus and Garnier-Villarreal 2022). Usage: multi_extra.py SCALE. Appends to out/multi_*_SCALE.csv and data/multi_SCALE.npz"""
import csv, sys, numpy as np, core as K, multi as M, criteria as Q
from core import HERE
sc = sys.argv[1]; g = M.GROUP[sc]; k = len(g); D = K.read(sc, None if sc == "PHQ-9" else [2019]); J = D.X.shape[1]; U = K.Data(D.X, np.ones(D.n)); X = dict(np.load(f"{HERE}/data/multi_{sc}.npz")); rd = lambda f: list(csv.reader(open(f"{HERE}/out/{f}_{sc}.csv"))); R, O, I = rd("multi"), rd("multi_heldout"), rd("multi_items"); f0 = {r[1]: r for r in R[1:]}; R, O, I = ([r for r in T if r[c] not in M.EXTRA] for T, c in ((R, 1), (O, 2), (I, 1)))
def best(m, D, start): o = min((M.fit(m, D, g, s) for s in start), key=lambda o: -o[1]); print(f"  {m} {o[1]:.2f} gradient {o[2]:.1e} evaluations {o[3]}", flush=True); return o
S0 = {"ER": [M.start("ER", J, k, X["A"])], "MZ": [M.start("MZ", J, k, None, X["H"])]}; s = S0["MZ"][0].copy(); s.reshape(-1)[3:6 * J:6] -= 1.5; S0["MZ"].append(s); W, N = {}, {}
for m in M.EXTRA:
    W[m] = best(m, D, S0[m]); N[m] = best(m, U, [W[m][0]]); X[m], X[m + "|unweighted"] = W[m][0], N[m][0]; p = M.size(m, J, k); assert p == len(X[m]); a, b = float(f0["A"][3]), float(f0["A"][5]); R.append([sc, m, p, f"{W[m][1]:.2f}", f"{W[m][1] - a:.2f}", f"{N[m][1]:.2f}", f"{N[m][1] - b:.2f}", f"{-2 * (N[m][1] - b) + (p - 4 * J) * np.log(D.n):.1f}"]); print(R[-1]); I += [[sc, m, i, f"{v:.12g}"] for i, v in enumerate(X[m])]
np.savez(f"{HERE}/data/multi_{sc}.npz", **X); keep = {}; ref = ["A", "H", "RS"]
for lab, T, H in ([(f"cycle {y}", K.read(sc, [c for c in range(1, 9) if c != y]), K.read(sc, [y])) for y in range(1, 9)] if sc == "PHQ-9" else [(str(y), None, K.read(sc, [y])) for y in (2022, 2025)]):
    l = {m: M.pll(m, X[m] if T is None else best(m, T, [X[m]])[0], H, g) for m in ref + M.EXTRA}
    for a, b in [("ER", "A"), ("MZ", "A"), ("RS", "ER"), ("MZ", "H"), ("RS", "MZ")]: e = Q.se(H, l[a] - l[b]); O.append([sc, lab, a, b, H.n, f"{1000 * e[0]:.3f}", f"{1000 * e[1]:.3f}"]); keep.setdefault((a, b), []).append((e[0] * H.n, e[1] * H.n, H.n))
for (a, b), v in keep.items(): v = np.array(v); O.append([sc, "all left-out samples", a, b, int(v[:, 2].sum()), f"{1000 * v[:, 0].sum() / v[:, 2].sum():.3f}", f"{1000 * np.sqrt((v[:, 1] ** 2).sum()) / v[:, 2].sum():.3f}"]); print(*O[-1], [round(x[0] / x[1], 1) for x in v])
for f, T in (("multi", R), ("multi_heldout", O), ("multi_items", I)): csv.writer(open(f"{HERE}/out/{f}_{sc}.csv", "w"), lineterminator="\n").writerows(T)
