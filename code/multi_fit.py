"""Fits of all second-dimension models. Usage: multi_fit.py SCALE. Writes out/multi_SCALE.csv, out/multi_items_SCALE.csv, out/multi_heldout_SCALE.csv, data/multi_SCALE.npz"""
import csv, sys, time, numpy as np, core as K, multi as M, criteria as Q
from core import HERE
sc = sys.argv[1]; g = M.GROUP[sc]; k = len(g); D = K.read(sc, None if sc == "PHQ-9" else [2019]); J = D.X.shape[1]; U = K.Data(D.X, np.ones(D.n)); X, R, O = {}, [], []; first = {}
def allfits(D, X0=None):
    X = {}
    for m in M.NAMES:
        t = time.time(); x0 = M.start(m, J, k, *(X[q][0] if q in X else None for q in ("A", "H", "RS"))) if X0 is None else X0[m]; x, l, gr, n = M.fit(m, D, g, x0); X[m] = x, l; print(f"  {m} logL {l:.2f} gain {l - X['A'][1]:.2f} gradient {gr:.1e} evaluations {n} {time.time() - t:.0f}s", flush=True); assert gr < 3e-5
    return X
print("weighted"); W = allfits(D); print("unweighted"); N = allfits(U, {m: v[0] for m, v in W.items()})
for m in M.NAMES: p = M.size(m, J, k); assert p == len(W[m][0]); R.append([sc, m, p, f"{W[m][1]:.2f}", f"{W[m][1] - W['A'][1]:.2f}", f"{N[m][1]:.2f}", f"{N[m][1] - N['A'][1]:.2f}", f"{-2 * (N[m][1] - N['A'][1]) + (p - 4 * J) * np.log(D.n):.1f}"])
np.savez(f"{HERE}/data/multi_{sc}.npz", **{m: v[0] for m, v in W.items()}, **{m + "|unweighted": v[0] for m, v in N.items()})
sets = [(f"cycle {y}", K.read(sc, [c for c in range(1, 9) if c != y]), K.read(sc, [y])) for y in range(1, 9)] if sc == "PHQ-9" else [(str(y), None, K.read(sc, [y])) for y in (2022, 2025)]; keep = {}
for lab, T, H in sets:
    print(lab, flush=True); F = W if T is None else allfits(T, {m: v[0] for m, v in W.items()}); l = {m: M.pll(m, F[m][0], H, g) for m in M.NAMES}
    for a, b in [(m, "A") for m in M.NAMES[1:]] + [("H", "BF"), ("RS", "BF"), ("RS", "H"), ("RT", "RS"), ("RB", "RS"), ("RB", "RT"), ("HZ", "H"), ("HS", "H")]: e = Q.se(H, l[a] - l[b]); O.append([sc, lab, a, b, H.n, f"{1000 * e[0]:.3f}", f"{1000 * e[1]:.3f}"]); keep.setdefault((a, b), []).append((e[0] * H.n, e[1] * H.n, H.n)); print("   held-out", *O[-1][2:], flush=True)
for (a, b), v in keep.items(): v = np.array(v); O.append([sc, "all left-out samples", a, b, int(v[:, 2].sum()), f"{1000 * v[:, 0].sum() / v[:, 2].sum():.3f}", f"{1000 * np.sqrt((v[:, 1] ** 2).sum()) / v[:, 2].sum():.3f}"]); print(*O[-1])
w = lambda f, h, R: csv.writer(open(f"{HERE}/out/{f}_{sc}.csv", "w"), lineterminator="\n").writerows([h] + R)
w("multi", ["scale", "model", "parameters", "weighted_logL", "weighted_gain", "unweighted_logL", "unweighted_gain", "BIC_minus_A"], R); w("multi_heldout", ["scale", "sample", "model", "against", "people", "gain_per_1000", "se_per_1000"], O); w("multi_items", ["scale", "model", "position", "value"], [[sc, m, i, f"{v:.12g}"] for m in M.NAMES for i, v in enumerate(W[m][0])]); [print(*r) for r in R]
