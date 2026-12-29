"""Fit criteria F1 to F6, survey-weighted, fitted sample and held-out years; held-out log-likelihood per person with design-based SE.
Models A, B, C and the two-trait hurdle H (outside the family). Writes out/criteria.csv, out/heldout.csv, out/floor.csv"""
import csv, numpy as np, core as K, hurdle as H
from core import HERE
LIM = dict(F1=1, F2=1, F3=1, F4=2, F5=.05, F6=3); a4 = np.arange(4)
def nodes(F):
    """node weights and item probabilities (item x node x answer) of any model"""
    if F["kind"] == "direct": return F["w"], F["p"]
    if F["kind"] != "H": return F["w"], K.probs(F["T"], F["th"])
    x, r = F["x"], np.tanh(F["x"][-1]); m1, s1, m2, s2, r = F.get("pop", (0, 1, 0, 1, r)); t0 = m1 + s1 * H.Z1; t1 = m2 + s2 * (r * H.Z1 + np.sqrt(1 - r * r) * H.Z2); return H.WW, np.stack([H.cat(x[5 * j:5 * j + 5], t0, t1)[0].T for j in range(len(x) // 5)])
def tot(p):
    L = np.ones((p.shape[1], 1))
    for q in p:
        N = np.zeros((len(L), L.shape[1] + 3))
        for k in range(4): N[:, k:k + L.shape[1]] += L * q[:, k:k + 1]
        L = N
    return L
def pll(D, F): w, p = nodes(F); return np.log(K.like(D.U, np.log(np.maximum(p, 1e-300))) @ w)[D.inv]
def refit(D, F):
    if F["kind"] != "H": return K.refit_shape(D, F)
    from scipy.optimize import minimize
    G = dict(F); z = np.arctanh(np.tanh(F["x"][-1])); un = lambda v: (v[0], np.exp(v[1]), v[2], np.exp(v[3]), np.tanh(v[4])); f = lambda v: -(D.w @ pll(D, {**G, "pop": un(v)})) / D.n; o = minimize(f, [0, 0, 0, 0, z], method="BFGS", options=dict(gtol=1e-5)); G["pop"] = un(o.x); return G
def quantities(w, p, M):
    """model"""
    J = len(p); s = w @ tot(p); cat = np.einsum("g,jgk->jk", w, p); e = p @ a4; m = e @ w; v = np.einsum("g,jgk,k->j", w, p, a4 ** 2.) - m ** 2; c = (e * w) @ e.T - np.outer(m, m); R = c / np.sqrt(np.outer(v, v)); fl = np.zeros((J, 2))
    for j in range(J): r = tot(np.delete(p, j, 0)); y = 1 - p[j, :, 0]; fl[j] = (w * r[:, 0]) @ y / (w @ r[:, 0]), (w * r[:, 1:3].sum(1)) @ y / (w @ r[:, 1:3].sum(1))
    return s, cat, R, fl
def seen(D, M):
    J = D.X.shape[1]; w = D.w / D.n; S = D.X.sum(1); s = np.bincount(S, w, M + 1); cat = np.array([np.bincount(D.X[:, j], w, 4) for j in range(J)]); m = w @ D.X; c = (D.X - m).T @ ((D.X - m) * w[:, None]); R = c / np.sqrt(np.outer(np.diag(c), np.diag(c))); fl = np.zeros((J, 2))
    for j in range(J): r = S - D.X[:, j]; y = D.X[:, j] > 0; fl[j] = [(w * y)[k].sum() / w[k].sum() for k in (r == 0, (r == 1) | (r == 2))]
    return s, cat, R, fl
def judge(D, F):
    M = 3 * D.X.shape[1]; o, m = seen(D, M), quantities(*nodes(F), M); u = np.triu_indices(D.X.shape[1], 1); d = m[3] - o[3]
    return dict(F1=100 * (m[0][0] - o[0][0]), F2=100 * (m[0][10:].sum() - o[0][10:].sum()), F3=100 * np.abs(m[0] - o[0]).max(), F4=100 * np.abs(m[1] - o[1]).max(), F5=np.sqrt(((m[2] - o[2])[u] ** 2).mean()), F6=100 * np.abs(d).max()), o[3], m[3]
def se(D, d):
    """design-based SE of a weighted mean of d"""
    m = d @ D.w / D.n; u = D.w * (d - m) / D.n; key = np.unique(np.c_[D.st, D.ps], axis=0, return_inverse=True); t = np.bincount(key[1].ravel(), u); h = key[0][:, 0]; v = 0
    for q in np.unique(h): x = t[h == q]; v += len(x) / (len(x) - 1) * ((x - x.mean()) ** 2).sum() if len(x) > 1 else 0
    return m, np.sqrt(v)
def models(D):
    A = K.fit(D, "A"); x1 = H.fit(D, False)[0]; return {"A": A, "B": K.fit(D, "B", T0=A["T"]), "C": K.fit(D, "C", T0=A["T"]), "H": dict(kind="H", x=H.fit(D, True, x1)[0])}
