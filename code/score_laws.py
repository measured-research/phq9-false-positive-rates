"""Score laws of one person with up to four traits, and change-rule rates, compiled. Person values v = (t0, t1, z2, z3): t0, t1 correlated r; z2, z3 independent group factors."""
import numpy as np, numba as nb
from scipy.stats import chi2, norm
import multi as M
def model(m, x, J, g):
    """compiled form: kind (0 graded, 1 hurdle, 2 MZ, 3 ER), A0, A1 (item x 4 loadings of first and second part), d (item x 3), style, r, dims"""
    P = {k: v.numpy() for k, v in M.unpack(m, np.asarray(x), J, g).items()}; A0, A1, d = np.zeros((J, 4)), np.zeros((J, 4)), np.zeros((J, 3)); G = np.isin(np.arange(J), g); r = float(P.get("r", 0)); st = 0.0; act = [0]
    if m == "MZ": A0[:, 0] = P["a0"]; A1[:, 1] = P["a"]; return 2, A0, A1, np.column_stack([P["c0"], P["d"]]), st, r, np.array([0, 1])
    if m == "ER" or m in M.MIDDLE:                              # spread around a fixed point: the middle threshold, or (ER) the mean of the three
        A0[:, 0] = P["a"]; b = P["d"].mean(1) if m == "ER" else P["d"][:, 1].copy(); act = [0, 1]
        if "g" in P: A0[G, 2] = P["g"][G]; A0[~G, 3] = P["g"][~G]; act = act + [2] + ([3] if np.any(P["g"][~G]) else [])
        return 3, A0, A1, np.column_stack([b, P["d"] - b[:, None]]), float(P["s"]), r, np.array(act)
    if m in M.GRM:
        A0[:, 0] = P["a"]; d[:] = P["d"]
        if m == "F2": A0[G, 1] = P["a"][G]; A0[G, 0] = 0; act = [0, 1]
        if m in M.STYLE: st = float(P["s"]); act = [0, 1]
        if "g" in P: A0[G, 2] = P["g"][G]; A0[~G, 3] = P["g"][~G]; act = act + [2] + ([3] if np.any(P["g"][~G]) else [])
        return 0, A0, A1, d, st, r, np.array(act)
    A0[:, 0] = P["a0"]; A1[:, 1] = P["a1"]; d[:, 0] = P["c0"]; d[:, 1] = P["d1"]; d[:, 2] = P["d1"] - P["gap"]; act = [0, 1]
    if m == "HS": A0[:, 2] = P["g0"]; A1[:, 2] = P["g1"]; act = [0, 1, 2]
    return 1, A0, A1, d, st, r, np.array(act)
@nb.njit(cache=True)
def sg(x): return 1 / (1 + np.exp(-x)) if x > -700 else 0.0
@nb.njit(cache=True)
def law(mod, v, out):
    """law of the total score of one person (row v)"""
    kind, A0, A1, d, st, r, act = mod; J = len(A0); out[:] = 0; out[0] = 1; n = 0; e = np.exp(st * v[1])
    for j in range(J):
        l = h = 0.0
        for k in range(4): l += A0[j, k] * v[k]; h += A1[j, k] * v[k]
        if kind == 0: c1 = sg(l + d[j, 0]); c2 = sg(l + d[j, 0] - (d[j, 0] - d[j, 1]) * e); c3 = sg(l + d[j, 0] - (d[j, 0] - d[j, 2]) * e)
        elif kind == 3: z = l + d[j, 0]; c1 = sg(z + d[j, 1] * e); c2 = sg(z + d[j, 2] * e); c3 = sg(z + d[j, 3] * e)
        elif kind == 2: s1 = sg(l + d[j, 0]); c1 = s1 * sg(h + d[j, 1]); c2 = s1 * sg(h + d[j, 2]); c3 = s1 * sg(h + d[j, 3])
        else: c1 = sg(l + d[j, 0]); c2 = c1 * sg(h + d[j, 1]); c3 = c1 * sg(h + d[j, 2])
        p0, p1, p2, p3 = 1 - c1, c1 - c2, c2 - c3, c3
        for s in range(n + 3, -1, -1): out[s] = (out[s] * p0 if s <= n else 0.0) + (out[s - 1] * p1 if 1 <= s <= n + 1 else 0.0) + (out[s - 2] * p2 if 2 <= s <= n + 2 else 0.0) + (out[s - 3] * p3 if s >= 3 else 0.0)
        n += 3
@nb.njit(cache=True)
def rate(p, q, f, cut):
    """sum over s >= cut of p(s) Q(f(s)), and sum over s >= cut of p(s)"""
    M = len(p); c = np.cumsum(q); a = b = 0.0
    for s in range(cut, M):
        b += p[s]
        if f[s] >= 0: a += p[s] * c[f[s]]
    return a, b
@nb.njit(cache=True)
def rates(mod, V, F, cuts):
    """for each person (row of V): expected score, chance of 10 or more, and each rule's rate"""
    n = 3 * len(mod[1]) + 1; O = np.zeros((len(V), 3 + len(F))); p = np.zeros(n)
    for i in range(len(V)):
        law(mod, V[i], p); O[i, 2] = p[0]
        for s in range(n): O[i, 0] += s * p[s]; O[i, 1] += p[s] if s >= 10 else 0.0
        for k in range(len(F)): O[i, 3 + k] = rate(p, p, F[k], cuts[k])[0]
    return O
def drop(c, n): s = np.arange(n); return np.where(s >= c, s - c, -1).astype(np.int64)
def people(mod, n, seed=0):
    """random adults"""
    z = np.random.default_rng(seed).normal(size=(n, 4)); r = mod[5]; z[:, 1] = r * z[:, 0] + np.sqrt(1 - r * r) * z[:, 1]; k = np.isin(np.arange(4), mod[6]); return np.where(k, z, 0.0)
def quad(mod, V): r = mod[5]; return (V[:, 0] ** 2 - 2 * r * V[:, 0] * V[:, 1] + V[:, 1] ** 2) / (1 - r * r) + V[:, 2] ** 2 + V[:, 3] ** 2
def radius(mod, share): return chi2.ppf(share, len(mod[6]))
