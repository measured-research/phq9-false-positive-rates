"""Stable habits: largest rates found by a second, stronger search (random steps, then projected gradient steps, from 16 starts per group), among people whose own expected score (traits and habits) is below 10 and among the others, in the two regions of stable_habits.py. That program's own search, like this one's two groups together, has no limit on the score. Usage: habits_below.py MODEL... Writes out/stable_habits_below_10_MODEL.csv"""
import csv, math, os, sys, numpy as np, score_laws as B, change_rules as Q, stable_habits as H
from core import HERE
from scipy.stats import chi2
for m in sys.argv[1:]:
    mod, pi = Q.setup(m); k = 18 if mod[0] in (1, 2) else 9; d = len(mod[6]); act = np.r_[np.isin(np.arange(4), mod[6]), np.ones(k, bool)]; ix = np.where(act)[0]; t = Q.adults(mod, 18, 77); rng = np.random.default_rng(29); u = rng.normal(size=(len(t), k)); q = B.radius(mod, .99); qh = chi2.ppf(.99, k); qj = chi2.ppf(.99, d + k); sh = lambda a, b: np.sqrt(np.minimum(1, a / np.maximum(b, 1e-12)))[:, None]; h2 = lambda Y: (Y[:, 4:] ** 2).sum(1); F = {"together": lambda Y: Y * sh(qj, B.quad(mod, Y[:, :4]) + h2(Y)), "each": lambda Y: np.column_stack([Y[:, :4] * sh(q, B.quad(mod, Y[:, :4])), Y[:, 4:] * sh(qh, h2(Y))])}; R = []
    for share in (.1, .25, .5):
        s = math.sqrt(math.pi ** 2 / 3 * share / (1 - share)); g = H.solve(s); f = lambda Y: H.rates(mod, Y[:, :4], Y[:, 4:], s, g); Y0 = np.column_stack([t, u]) * rng.uniform(1, 1.8, (len(t), 1))
        for reg, fit in F.items():
            Y = fit(Y0); O = np.vstack([f(Y[i:i + 32768]) for i in range(0, len(Y), 32768)])
            for i, rule in enumerate(Q.RN):
                row = [m, f"{100 * share:g}", reg, rule]
                for low in (True, False):
                    ok = lambda P: np.where((P[:, 0] < 10) == low, P[:, 1 + i], -1); v = ok(O); best = -1; at = 0
                    for j in v.argsort()[::-1][np.r_[0, 1, 3, np.unique(np.geomspace(8, 6000, 13).astype(int))]]:
                        c, v0, h = Y[j], v[j], .4
                        for _ in range(60):
                            W = fit(c + h * rng.normal(size=(100, 4 + k)) * act); r = ok(f(W)); a = r.argmax()
                            if r[a] > v0: v0, c = r[a], W[a]
                            else: h *= .85
                        for _ in range(40):
                            E = np.repeat(c[None], 2 * len(ix), 0); n = np.arange(len(ix)); E[n, ix] += 1e-4; E[n + len(ix), ix] -= 1e-4; z = f(E)[:, 1 + i]; G = np.zeros(4 + k); G[ix] = z[:len(ix)] - z[len(ix):]; G /= max(np.linalg.norm(G), 1e-300); W = fit(c + np.geomspace(1e-4, 3, 40)[:, None] * G); r = ok(f(W)); a = r.argmax()
                            if r[a] <= v0 + 1e-9: break
                            v0, c = r[a], W[a]
                        if v0 > best: best, at, who = v0, f(c[None])[0, 0], c
                    row += [Q.pc(best), f"{at:.2f}"]; row = row if low else row + [" ".join(f"{z:.6g}" for z in who)]
                R.append(row); print(*row[:-1], flush=True)
    csv.writer(open(f"{HERE}/out/stable_habits_below_10_{m}.csv", "w"), lineterminator="\n").writerows([["model", "stable_share_pct", "region", "rule", "largest_found_expected_below_10", "expected_score_there", "largest_found_expected_10_or_more", "expected_score_there_10_or_more", "person_10_or_more"]] + R)
