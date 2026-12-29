"""Wang et al. 2026 comparison: MDC95 = 1.96 sqrt(2) SD sqrt(1 - alpha), alpha from one visit, under each model; the same quantity by expected score from the person's own error variance; rate of a change of 6 or more either way with nothing changing. Averages over adults (2^20 quasi-random). Usage: wang.py SCALE. Writes out/wang_SCALE.csv"""
import csv, sys, numpy as np, core as K, score_laws as B, multi as M, torch
from core import HERE
from scipy.stats import qmc, norm
sc = sys.argv[1]; g = M.GROUP[sc]; J = {"PHQ-9": 9, "PHQ-8": 8, "GAD-7": 7}[sc]; n = 3 * J + 1; X = np.load(f"{HERE}/data/multi_{sc}.npz"); R = []; OWN = "1.96 sqrt(2 x mean error variance given the person): model quantity, not the published formula"; PCT = "1.96 sqrt(2 x this percentile, over people, of the error variance given the person): model quantity"; z975 = norm.ppf(.975); s, a4 = np.arange(n), np.arange(4.)
@B.nb.njit
def var(mod, V):
    O = np.zeros(len(V)); p = np.zeros(3 * len(mod[1]) + 1)
    for i in range(len(V)):
        B.law(mod, V[i], p); a = b = 0.0
        for x in range(len(p)): a += x * p[x]; b += x * x * p[x]
        O[i] = b - a * a
    return O
D = K.read(sc, None if sc == "PHQ-9" else [2019]); w = D.w / D.n; S = D.X.sum(1); vt = w @ S ** 2 - (w @ S) ** 2; vi = sum(w @ D.X[:, j] ** 2 - (w @ D.X[:, j]) ** 2 for j in range(J)); al = J / (J - 1) * (1 - vi / vt); R += [[sc, "observed", "SD", "", f"{vt ** .5:.4f}", ""], [sc, "observed", "alpha", "", f"{al:.4f}", ""], [sc, "observed", "MDC95, Wang formula", "", f"{z975 * np.sqrt(2 * vt * (1 - al)):.4f}", "1.96 sqrt(2) SD sqrt(1 - alpha)"]]
for m in ("A", "F2", "TL", "BF", "RS", "RT", "RB", "H", "HZ", "HS", "MZ") if sc == "PHQ-9" else ("A", "H", "HZ", "RB"):
    x = X[m]; pi = 1 / (1 + np.exp(-x[-1])) if m == "HZ" else 0.0; mod = B.model("H", x[:-1], J, g) if m == "HZ" else B.model(m, x, J, g); u = norm.ppf(qmc.Sobol(4, seed=31).random_base2(20)); u[:, 1] = mod[5] * u[:, 0] + np.sqrt(1 - mod[5] ** 2) * u[:, 1]; u *= np.isin(np.arange(4), mod[6]); O = np.vstack([B.rates(mod, u[i:i + 65536], np.array([B.drop(6, n)]), np.zeros(1, int)) for i in range(0, len(u), 65536)]); E, f = O[:, 0], 2 * O[:, 3]; V = var(mod, u)
    P = M.unpack(m, x, J, g); t = [torch.tensor(u[:, 0]), torch.tensor(u[:, 1]), None]; iv = 0
    for j in range(J): t[2] = torch.tensor(u[:, 2] if j in g else u[:, 3]); p = M.cats(M.cum("H" if m == "HZ" else m, P, t, [j], g))[0].numpy().mean(0) * (1 - pi); e = p @ a4; iv += p @ a4 ** 2 - e ** 2
    mu = (1 - pi) * E.mean(); tv = (1 - pi) * (V + E ** 2).mean() - mu ** 2; al = J / (J - 1) * (1 - iv / tv); put = lambda q, gr, v: R.append([sc, m, q, gr, f"{v:.4f}", (PCT if "percentile" in q else OWN) if "by expected" in q or "averaged" in q else ""]); put("SD", "", tv ** .5); put("alpha", "", al); put("MDC95, Wang formula", "", z975 * np.sqrt(2 * tv * (1 - al))); put("MDC95, model error variance averaged over adults", "", z975 * np.sqrt(2 * (1 - pi) * V.mean())); put("change of 6 or more either way (%)", "all adults", 100 * (1 - pi) * f.mean()); k = E >= 10; put("change of 6 or more either way (%)", "expected score 10 or more", 100 * f[k].mean())
    for e in range(1, 26):
        k = np.abs(E - e) < .5
        if k.sum() >= 200: q = np.quantile(V[k], [.05, .95]); put("MDC95 by expected score", str(e), z975 * np.sqrt(2 * V[k].mean())); put("MDC95 by expected score, 5th percentile of people", str(e), z975 * np.sqrt(2 * q[0])); put("MDC95 by expected score, 95th percentile of people", str(e), z975 * np.sqrt(2 * q[1])); put("change of 6 or more either way (%)", str(e), 100 * f[k].mean())
csv.writer(open(f"{HERE}/out/wang_{sc}.csv", "w"), lineterminator="\n").writerows([["scale", "model", "quantity", "expected_score", "value", "definition"]] + R); [print(*r) for r in R if not r[3].isdigit() or r[3] in ("2", "5", "10", "15", "20")]
