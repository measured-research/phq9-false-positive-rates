"""Outside the graded response family: having a symptom and its severity follow two correlated normal traits (hurdle), or one trait with separate slopes (hurdle, correlation 1).
Rules and intervals of model A held fixed; largest rates on a grid of the two traits, NOT certified limits. Writes out/hurdle.csv, out/hurdle_items.csv, data/hurdle.npz"""
import csv, sys, numpy as np, core as K
from core import HERE, sig
from scipy.optimize import minimize
Q = np.arange(-24, 25) / 4.0; W = np.exp(-Q ** 2 / 2); W /= W.sum(); Z1, Z2 = (v.ravel() for v in np.meshgrid(Q, Q, indexing="ij")); WW = np.outer(W, W).ravel(); kp = WW > 1e-9; Z1, Z2, WW = Z1[kp], Z2[kp], WW[kp] / WW[kp].sum()
ONE = np.arange(-60, 61) / 10.0; W1 = np.exp(-ONE ** 2 / 2); W1 /= W1.sum()
def cat(p, t0, t1):
    """item probabilities and derivatives by (log a0, c0, log a1, d1, log gap, r) with t1 = r t0' + ..., r handled by the caller"""
    a0, c0, a1, d1, g = np.exp(p[0]), p[1], np.exp(p[2]), p[3], np.exp(p[4]); s = sig(a0 * t0 + c0); u, v = sig(a1 * t1 + d1), sig(a1 * t1 + d1 - g); q = np.stack([1 - u, u - v, v]); du, dv = u * (1 - u), v * (1 - v)
    P = np.vstack([(1 - s)[None], s * q]); ds = np.vstack([-np.ones_like(s)[None], q]) * s * (1 - s); dq = lambda x, y: np.vstack([np.zeros_like(s)[None], s * np.stack([-x, x - y, y])])
    return P, [ds * a0 * t0, ds, dq(du * a1 * t1, dv * a1 * t1), dq(du, dv), dq(0 * dv, -g * dv)], dq(du * a1, dv * a1)
def fit(D, two=True, x0=None):
    J = D.U.shape[1]; t = np.eye(4)
    def fun(x, full=False):
        r = np.tanh(x[-1]) if two else 1.0; t0, w = (Z1, WW) if two else (ONE, W1); t1 = r * t0 + np.sqrt(1 - r * r) * Z2 if two else t0; dt = t0 - r / np.sqrt(1 - r * r) * Z2 if two else 0; c = [cat(x[5 * j:5 * j + 5], t0, t1) for j in range(J)]
        L = np.exp(sum(np.log(np.maximum(c[j][0], 1e-300))[D.U[:, j]] for j in range(J))); m = L @ w; R = L * (D.c / m)[:, None] * w; g = np.zeros(len(x)); ll = D.c @ np.log(m)
        for j in range(J):
            n = np.stack([R[D.U[:, j] == k].sum(0) for k in range(4)]) / np.maximum(c[j][0], 1e-300); g[5 * j:5 * j + 5] = [(n * d).sum() for d in c[j][1]]
            if two: g[-1] += (n * c[j][2] * dt).sum() * (1 - r * r)
        return ll if full else (-ll / D.n, -g / D.n)
    x = np.tile([.7, -2., .5, -1., .5], J) if x0 is None else x0; x = np.r_[x, 1.0] if two else x
    o = minimize(fun, x, jac=True, method="L-BFGS-B", options=dict(maxiter=3000, maxfun=4000, ftol=1e-15, gtol=1e-6, maxcor=30)); assert np.abs(o.jac).max() < 2e-5, np.abs(o.jac).max(); return o.x, fun(o.x, True), fun
def total(x, t0, t1):
    L = np.ones((len(t0), 1))
    for j in range(len(x) // 5):
        p = cat(x[5 * j:5 * j + 5], t0, t1)[0]; N = np.zeros((len(L), L.shape[1] + 3))
        for k in range(4): N[:, k:k + L.shape[1]] += L * p[k][:, None]
        L = N
    return L
