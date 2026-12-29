"""Comparison only: every model with symptom factors on top of severity (TL, BF, RT, RB, HS), those factors redrawn at each visit; severity, and the threshold spread or the second severity trait, fixed. F2 has no severity trait apart from its two symptom traits: there the expected total score is fixed and the pair of traits is redrawn among people with that expected score. A, RS, H, HZ, MZ have no symptom factor. Averages by score band: laws on a grid of step 0.05, cubic interpolation along severity to step 0.0005, so that the edges of a band are resolved. Largest = largest found on a grid (step 0.02), searched further around its best points. Usage: redrawn.py SCALE [MODEL]. Writes out/redrawn_SCALE.csv for RB (the default), out/redrawn_SCALE_MODEL.csv for the others"""
import csv, sys, numpy as np, score_laws as B, multi as M
from core import HERE
from scipy.stats import chi2
from scipy.interpolate import CubicSpline
sc = sys.argv[1]; mn = (sys.argv + ["RB"])[2]; assert mn in ("F2", "TL", "BF", "RT", "RB", "HS"); g = M.GROUP[sc]; J = {"PHQ-9": 9, "PHQ-8": 8, "GAD-7": 7}[sc]; n = 3 * J + 1; mod = B.model(mn, np.load(f"{HERE}/data/multi_{sc}.npz")[mn], J, g); r = mod[5]; core = 1 if mn in ("TL", "BF") else 2; lab0 = f"{mn}, content factors redrawn" if mn != "F2" else "F2, symptom mix redrawn at the same expected score"; G = np.isin(np.arange(J), g); part = lambda k: (mod[0], mod[1][k], mod[2][k], mod[3][k], mod[4], r, mod[6]); z, wz = M.norm(.25, 6)
@B.nb.njit
def laws(mod, a, t1, z, wz, col, n):
    O = np.zeros((len(a), n)); p = np.zeros(n); v = np.zeros(4)
    for i in range(len(a)):
        v[0], v[1] = a[i], t1[i]
        for h in range(len(z)): v[col] = z[h]; B.law(mod, v, p); O[i] += wz[h] * p
    return O
def rates(a, b):
    """expected score and the rates of drops 4 to 12"""
    t1 = r * a + np.sqrt(1 - r * r) * b; A1, A2 = laws(part(G), a, t1, z, wz, 2, 3 * G.sum() + 1), laws(part(~G), a, t1, z, wz, 3, 3 * (~G).sum() + 1); L = np.zeros((len(a), n))
    for i in range(A1.shape[1]): L[:, i:i + A2.shape[1]] += A1[:, i:i + 1] * A2
    C = L.cumsum(1); return np.column_stack([L @ np.arange(n)] + [(L[:, c:] * C[:, :n - c]).sum(1) for c in range(4, 13)])
if mn == "F2":
    # u along the direction in which both traits rise, v across it (independent, variances 1 + r and 1 - r); at each v the point with expected score e is solved for
    v, wv = M.norm(.02, 6); us = np.arange(-9, 9 + 1e-9, .02); st = np.arange(n); big = lambda a, b: laws1(mod, np.ravel(a), np.ravel(b))
    @B.nb.njit
    def laws1(mod, a, b):
        O = np.zeros((len(a), 3 * len(mod[1]) + 1)); w = np.zeros(4)
        for i in range(len(a)): w[0], w[1] = a[i], b[i]; B.law(mod, w, w, True, O[i])
        return O
    su, sv = np.sqrt((1 + r) / 2), np.sqrt((1 - r) / 2); eg = np.arange(.02, 3 * J - .019, .02); LM = np.zeros((len(eg), n)); den = np.zeros(len(eg))
    for y, wy in zip(v, wv):
        if wy < 1e-10: continue
        A = su * us; E = big(A + sv * y, A - sv * y) @ st; s = CubicSpline(us, E); k = (eg > E[0]) & (eg < E[-1]); u = np.interp(eg[k], E, us)
        for _ in range(4): u = np.clip(u - (s(u) - eg[k]) / np.maximum(s(u, 1), 1e-9), us[0], us[-1])
        f = wy * np.exp(-u * u / 2) / np.sqrt(2 * np.pi) / np.maximum(s(u, 1), 1e-9); LM[k] += f[:, None] * big(su * u + sv * y, su * u - sv * y); den[k] += f
    LM /= den[:, None]; C = LM.cumsum(1); print("mass of the density of the expected score", den.sum() * .02, "largest error of the mean score", np.abs(LM @ st - eg).max()); Q = np.column_stack([eg] + [(LM[:, c:] * C[:, :n - c]).sum(1) for c in range(4, 13)]); mass = den.sum() * .02; cd = 1 - mass + (den.cumsum() - den / 2) * .02      # the rest scores below 0.01 on average and never drops
    mid = (cd >= .005) & (cd <= .995); R = []
    for c in range(4, 13):
        for lab, lo, hi in [("all adults", 0, n), ("expected score 10 or more", 10, n)] + [(str(e), e - .5, e + .5) for e in range(1, 3 * J)]:
            k = (eg >= lo - 1e-9) & (eg < hi - 1e-9); W = 1. if lab == "all adults" else den[k].sum() * .02; av = (den[k] @ Q[k, c - 3]) * .02 / max(W, 1e-99); t = (eg >= lo - 1e-9) & (eg <= hi + 1e-9) & mid; R.append([sc, lab0, lab, "central 99%", c, f"{100 * W:.3f}", f"{100 * av:.3f}" if W > 1e-7 else "", f"{100 * Q[t, c - 3].max():.3f}" if t.any() else ""])
    csv.writer(open(f"{HERE}/out/redrawn_{sc}_F2.csv", "w"), lineterminator="\n").writerows([["scale", "model", "group", "region", "drop", "share_of_adults_pct", "average_pct", "largest_found_pct"]] + R); [print(*r) for r in R if r[2][0] in "ae" and r[4] in (5, 8, 10)]; sys.exit()
bands = [("all adults", 0, n), ("expected score 10 or more", 10, n)] + [(str(e), e - .5, e + .5) for e in range(1, 3 * J)]; s, ws = M.norm(.05, 6); fa = np.arange(-6, 6 + 1e-9, .0005); wa = np.exp(-fa ** 2 / 2); wa /= wa.sum(); W = np.zeros(len(bands)); T = np.zeros((len(bands), 9))
for b, w in zip(s, ws) if core == 2 else [(0., 1.)]:
    if w < 1e-12: continue
    F = CubicSpline(s, rates(s, np.full(len(s), b)))(fa)
    for i, (_, lo, hi) in enumerate(bands): k = (F[:, 0] >= lo) & (F[:, 0] < hi); W[i] += w * wa[k].sum(); T[i] += w * (wa[k] @ F[k, 1:])
def near(k, j, lo, hi, rng=np.random.default_rng(8)):
    """largest rate in the band and region: around the five best grid points, narrowing"""
    v = O[k, j]; best = v.max(); C = np.column_stack([GA[k], GB[k]])[v.argsort()[-5:]]
    for h in (.02, .008, .003, .001):
        P = np.repeat(C, 60, 0) + h * rng.normal(size=(60 * len(C), 2)); P[:, 1] *= core == 2; P = P[(P ** 2).sum(1) <= chi2.ppf(.99, core)]
        if not len(P): break
        F = rates(P[:, 0], P[:, 1]); y = np.where((F[:, 0] >= lo) & (F[:, 0] < hi), F[:, j], -1); i = y.argsort()[-3:]; best = max(best, y.max()); C = np.vstack([P[i][y[i] > 0], C[-2:]])
    return best
x = np.arange(-160, 161) * .02; a, b = (v.ravel() for v in np.meshgrid(x, x if core == 2 else np.zeros(1), indexing="ij")); k = a * a + b * b <= chi2.ppf(.99, core); GA, GB = a[k], b[k]; O = rates(GA, GB); R = []
for c in range(4, 13):
    for i, (lab, lo, hi) in enumerate(bands): k = (O[:, 0] >= lo) & (O[:, 0] < hi); top = near(k, c - 3, lo, hi) if k.any() else 0; R.append([sc, lab0, lab, "central 99%", c, f"{100 * W[i]:.3f}", f"{100 * T[i, c - 4] / W[i]:.3f}" if W[i] > 1e-7 else "", f"{100 * top:.3f}" if k.any() else ""])
csv.writer(open(f"{HERE}/out/redrawn_{sc}{"" if mn == "RB" else "_" + mn}.csv", "w"), lineterminator="\n").writerows([["scale", "model", "group", "region", "drop", "share_of_adults_pct", "average_pct", "largest_found_pct"]] + R); [print(*r) for r in R if r[2][0] in "ae" or r[2] in ("8", "10", "15") and r[4] in (5, 8)]
