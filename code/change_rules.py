"""Change rules with one or more baselines and follow-ups, nothing changed between visits, answers independent given the person: rates of single people, averages, detection. Run item_values.py first. Usage: change_rules.py MODEL... Writes out/averages_MODEL.csv and compares it with out/repeated_MODEL.csv
Rule: b = mean of the baseline scores. both(c): each follow-up score <= b - c. mean(c): mean of the follow-up scores <= b - c."""
import csv, math, sys, time, numpy as np, numba as nb, score_laws as B, multi as M
from core import HERE
from scipy.stats import qmc, norm
n = 28; J = 9; g = M.GROUP["PHQ-9"]
def rule(nbase, ft, c):
    """index into the follow-up distribution for each baseline sum (-1: cannot succeed). ft 0: one follow-up; 1: two, both; 2: two, mean"""
    b = np.arange(55); lim = b / nbase - c; i = np.floor(lim * (2 if ft == 2 else 1) + 1e-9).astype(np.int64); i[b > 27 * nbase] = -1; return np.maximum(np.minimum(i, 54 if ft == 2 else 27), -1)
H2 = lambda a, b: [k / 2 for k in range(2 * a, 2 * b + 1)]
SPEC = [(2, 1, c, "2 baselines, both of 2 follow-ups") for c in H2(3, 8)] + [(2, 2, c, "2 baselines, mean of 2 follow-ups") for c in H2(3, 10)] + [(1, 1, float(c), "1 baseline, both of 2 follow-ups") for c in range(3, 11)] + [(1, 2, c, "1 baseline, mean of 2 follow-ups") for c in H2(3, 11)] + [(2, 0, c, "2 baselines, 1 follow-up") for c in H2(3, 11)] + [(1, 0, float(c), "1 baseline, 1 follow-up") for c in range(4, 13)]
@nb.njit(cache=True)
def pair(p, out):
    out[:] = 0
    for i in range(len(p)):
        for j in range(len(p)): out[i + j] += p[i] * p[j]
@nb.njit(cache=True)
def value(p1, p2, q, N, T, I, out, wk):
    """p1, p2: laws of the two baseline scores (p1 alone if one); q: law of a follow-up score"""
    b2, q2, G = wk[0], wk[1], wk[2:5]; b2[:] = 0
    for i in range(28):
        for j in range(28): b2[i + j] += p1[i] * p2[j]
    pair(q, q2); a = b = 0.0
    for t in range(55):
        if t < 28: a += q[t]
        b += q2[t]; G[0, t] = a; G[1, t] = a * a; G[2, t] = b
    for k in range(len(N)):
        s = 0.0
        if N[k] == 2:
            for t in range(55):
                if I[k, t] >= 0: s += b2[t] * G[T[k], I[k, t]]
        else:
            for t in range(28):
                if I[k, t] >= 0: s += p1[t] * G[T[k], I[k, t]]
        out[k] = s
@nb.njit(cache=True)
def people(mod, V, N, T, I):
    O = np.zeros((len(V), 1 + len(N))); p = np.zeros(28); wk = np.zeros((5, 55))
    for i in range(len(V)):
        B.law(mod, V[i], p); s = 0.0
        for x in range(28): s += x * p[x]
        O[i, 0] = s; value(p, p, p, N, T, I, O[i, 1:], wk)
    return O
@nb.njit(cache=True)
def twolaws(mod, V, W, N, T, I):
    """baselines at V, follow-ups at W"""
    O = np.zeros((len(V), len(N))); p, q = np.zeros(28), np.zeros(28); wk = np.zeros((5, 55))
    for i in range(len(V)): B.law(mod, V[i], p); B.law(mod, W[i], q); value(p, p, q, N, T, I, O[i], wk)
    return O
def adults(mod, k, seed): u = norm.ppf(qmc.Sobol(4, seed=seed).random_base2(k)); u[:, 1] = mod[5] * u[:, 0] + np.sqrt(1 - mod[5] ** 2) * u[:, 1]; return u * np.isin(np.arange(4), mod[6])
def moves(m): return np.array([1., 0, 0, 0]) if m in ("A", "TL", "BF") + M.STYLE else np.array([1., 1, 0, 0])      # what a change in severity moves: the severity trait; both correlated traits by the same amount
def follow(mod, V, e, d):
    """the same people moved along d until the expected score is e"""
    a, b = np.full(len(V), -15.), np.full(len(V), 15.); z = np.array([1]), np.array([0]), np.zeros((1, 55), np.int64)
    for _ in range(45): c = (a + b) / 2; k = people(mod, V + c[:, None] * d, *z)[:, 0] > e; b = np.where(k, c, b); a = np.where(k, a, c)
    return V + ((a + b) / 2)[:, None] * d
def setup(m):
    x = np.load(f"{HERE}/data/multi_PHQ-9.npz")[m]; pi = 1 / (1 + np.exp(-x[-1])) if m == "HZ" else 0.0; return (B.model("H", x[:-1], J, g) if m == "HZ" else B.model(m, x, J, g)), pi
@nb.njit(cache=True)
def values(L, N, T, I):
    O = np.zeros((len(L), len(N))); wk = np.zeros((5, 55))
    for i in range(len(L)): value(L[i], L[i], L[i], N, T, I, O[i], wk)
    return O
def laws(C):
    """C: people x items x 3, P(answer >= 1, 2, 3)"""
    P = np.stack([1 - C[..., 0], C[..., 0] - C[..., 1], C[..., 1] - C[..., 2], C[..., 2]], -1); L = np.zeros((len(C), 28)); L[:, 0] = 1
    for j in range(C.shape[1]):
        n = L * P[:, j, :1]
        for a in range(1, 4): n[:, a:] += L[:, :-a] * P[:, j, a:a + 1]
        L = n
    return L
RN = ["drop 5", "drop 8", "drop 10", "confirmed 5"]; N, T, I = np.array([1, 1, 1, 2]), np.array([0, 0, 0, 1]), np.array([rule(1, 0, 5.), rule(1, 0, 8.), rule(1, 0, 10.), rule(2, 1, 5.)]); pc = lambda v: f"{100 * v:.3f}"
if __name__ == "__main__":      # averages and detection, as in out/repeated_MODEL.csv
    for m in sys.argv[1:]:
        mod, pi = setup(m); N, T, I = np.array([a[0] for a in SPEC]), np.array([a[1] for a in SPEC]), np.array([rule(*a[:3]) for a in SPEC]); u = adults(mod, 18, 61); O = np.vstack([people(mod, u[i:i + 32768], N, T, I) for i in range(0, len(u), 32768)]); E = O[:, 0]; hi = E >= 10; R = []; put = lambda i, q, w, v, note="": R.append(["PHQ-9", m, SPEC[i][3], f"{SPEC[i][2]:g}", q, w, v, note])
        for i in range(len(SPEC)):
            for lab, k, w in (("all adults", np.ones(len(E), bool), 1 - pi), ("expected score 10 or more", hi, 1.)): put(i, "average", lab, pc(w * O[k, 1 + i].mean())); put(i, "share above 5%", lab, pc(w * (O[k, 1 + i] > .05).mean()))
            for p in (90, 95): put(i, f"{p}th percentile", "expected score 10 or more", pc(np.quantile(O[hi, 1 + i], p / 100)))
        for a, bs in ((11, (3, 6)), (15, (5,))):
            V = u[np.abs(E - a) < .25][:6000]; V = follow(mod, V, a, moves(m))
            for b in bs:
                P = twolaws(mod, V, follow(mod, V, b, moves(m)), N, T, I).mean(0)
                for i in range(len(SPEC)): put(i, "detection", f"expected score {a} to {b}", pc(P[i]), f"{len(V)} people")
        csv.writer(open(f"{HERE}/out/averages_{m}.csv", "w"), lineterminator="\n").writerows([["scale", "model", "design", "threshold", "quantity", "people", "value_pct", "note"]] + R)
        S = {tuple(r[k] for k in ("design", "threshold", "quantity", "people")): float(r["value_pct"]) for r in csv.DictReader(open(f"{HERE}/out/repeated_{m}.csv")) if r["quantity"] != "largest, certified bound"}; d = max(abs(S[tuple(r[2:6])] - float(r[6])) for r in R if tuple(r[2:6]) in S); print(m, len(R), "values; compared with out/repeated:", sum(tuple(r[2:6]) in S for r in R), "largest difference (points)", d, "agree" if d < .002 else "DISAGREE")
