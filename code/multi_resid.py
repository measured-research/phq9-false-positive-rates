"""Residual fit of all models in the fitted sample, weighted: F1 to F6, largest two-item table difference, spread of the number of symptoms at a given total. Integrals over 2^17 quasi-random people. Writes out/multi_resid_SCALE.csv"""
import csv, sys, numpy as np, core as K, multi as M, criteria as Q, score_laws as B, torch
from core import HERE
from scipy.stats import qmc, norm
sc = sys.argv[1]; D = K.read(sc, None if sc == "PHQ-9" else [2019]); g = M.GROUP[sc]; J = D.X.shape[1]; X = np.load(f"{HERE}/data/multi_{sc}.npz"); u = norm.ppf(qmc.Sobol(4, seed=4).random_base2(17)); R = []; wd = D.w / D.n; S, n = D.X.sum(1), (D.X > 0).sum(1); iu = [(i, j) for i in range(J) for j in range(i)]
pair = lambda w, p: np.array([np.einsum("g,ga,gb->ab", w, p[i], p[j]) for i, j in iu]); obs2 = np.array([[[wd[(D.X[:, i] == a) & (D.X[:, j] == b)].sum() for b in range(4)] for a in range(4)] for i, j in iu])
def sym(w, p):
    T = np.zeros((len(w), J + 1, 3 * J + 1), np.float32); T[:, 0, 0] = 1
    for q in p:
        N = T * q[:, 0][:, None, None]
        for a in (1, 2, 3): N[:, 1:, a:] += T[:, :-1, :-a] * q[:, a][:, None, None]
        T = N.astype(np.float32)
    return np.einsum("g,gns->ns", w.astype(np.float32), T)
for m in M.NAMES + M.EXTRA:
    P = M.unpack(m, X[m], J, g); r = float(P.get("r", 0)); t = [torch.tensor(u[:, 0]), torch.tensor(r * u[:, 0] + np.sqrt(1 - r * r) * u[:, 1]), torch.tensor(u[:, 2])]; h = [j for j in range(J) if j not in g]; C = torch.zeros(J, len(u), 3); C[g] = M.cum(m, P, t, g, g); t[2] = torch.tensor(u[:, 3]); C[h] = M.cum(m, P, t, h, g); p = M.cats(C).numpy(); w = np.full(len(u), 1 / len(u))
    if m == "HZ": pi = float(P["pi"]); e = np.zeros((J, 1, 4)); e[..., 0] = 1; p = np.concatenate([e, p], 1); w = np.r_[pi, (1 - pi) * w]
    q, o, e = Q.judge(D, dict(kind="direct", w=w, p=p)); o2 = pair(w, p); jt = sum(sym(w[i:i + 16384], p[:, i:i + 16384]) for i in range(0, len(w), 16384)); v = np.arange(J + 1); sd = []
    for a, b in ((5, 7), (8, 10), (11, 14), (15, 20)): f = jt[:, a:b + 1].sum(1); f = f / f.sum(); mm = f @ v; k = (S >= a) & (S <= b); y = wd[k] / wd[k].sum(); mo = y @ n[k]; sd += [np.sqrt(f @ (v - mm) ** 2) - np.sqrt(y @ (n[k] - mo) ** 2)]
    ex = {k: float(P[k]) for k in ("r", "s", "pi") if k in P}; R.append([sc, m] + [f"{q[k]:.3f}" for k in ("F1", "F2", "F3", "F4", "F5", "F6")] + [f"{100 * np.abs(o2 - obs2).max():.3f}", f"{100 * np.sqrt(((o2 - obs2) ** 2).mean()):.3f}", f"{max(sd, key=abs):.3f}", " ".join(f"{a}={b:.4f}" for a, b in ex.items())]); print(*R[-1], flush=True)
csv.writer(open(f"{HERE}/out/multi_resid_{sc}.csv", "w"), lineterminator="\n").writerows([["scale", "model", "F1", "F2", "F3", "F4", "F5", "F6", "largest_two_item_cell_points", "rms_two_item_cell_points", "largest_error_SD_of_symptom_count", "person_parameters"]] + R)
