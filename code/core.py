"""One-trait graded response model with three populations of severity: A normal, B any shape (grid plus a point at minus infinity), C zero-inflated normal.
Weighted maximum likelihood. Also: total-score laws, lining up scales."""
import os, numpy as np
from scipy.optimize import minimize, nnls, brentq
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
NODES = np.r_[-np.inf, np.arange(-60, 61) / 10.0]                 # A and C: normal weights on a fine grid
GRID = np.r_[-np.inf, np.arange(-40, 41) * .15]                   # B
sig = lambda x: 1 / (1 + np.exp(-np.clip(x, -700, 700)))

# ---- data
def read(scale, years=None):
    if scale == "PHQ-9": R = np.genfromtxt(f"{HERE}/data/nhanes.csv", delimiter=",", skip_header=1); X, w, st, ps, yr = R[:, :9], R[:, 9], R[:, 10], R[:, 11], R[:, 12]
    else: raise ValueError("PHQ-9 only")
    X = X.astype(int); assert X.min() == 0 and X.max() == 3; k = np.ones(len(X), bool) if years is None else np.isin(yr, years)
    return Data(X[k], w[k], st[k].astype(int), ps[k].astype(int), yr[k].astype(int))
class Data:
    def __init__(s, X, w, st=None, ps=None, yr=None):
        s.X, s.st, s.ps, s.yr, s.n = X, st, ps, yr, len(X); s.U, s.inv = np.unique(X, axis=0, return_inverse=True); s.inv = s.inv.ravel(); s.set(w)
    def set(s, w): s.w = np.asarray(w, float) / np.sum(w) * s.n; s.c = np.bincount(s.inv, s.w, len(s.U)); return s
    def positive(s): k = s.X.sum(1) > 0; return Data(s.X[k], s.w[k], *(None if v is None else v[k] for v in (s.st, s.ps, s.yr)))

# ---- items. T: rows (a, b1, b2, b3). Working values: log a, d1, log gaps of d
def work(T): d = -T[:, :1] * T[:, 1:]; return np.column_stack([np.log(T[:, 0]), d[:, 0], np.log(d[:, 0] - d[:, 1]), np.log(d[:, 1] - d[:, 2])]).ravel()
def items(x): P = np.reshape(x, (-1, 4)); a = np.exp(P[:, 0]); d = np.column_stack([P[:, 1], P[:, 1] - np.exp(P[:, 2]), P[:, 1] - np.exp(P[:, 2]) - np.exp(P[:, 3])]); return np.column_stack([a, -d / a[:, None]])
def probs(T, th):
    """item x severity x answer; at minus infinity the answer is 0"""
    th = np.atleast_1d(np.asarray(th, float)); z = np.where(np.isfinite(th), th, 0)[None, :, None]; x = T[:, :1, None] * (z - T[:, None, 1:]); lo = sig(x); up = sig(-x)
    gap = -np.expm1(T[:, :1] * (T[:, 1:3] - T[:, 2:4])); p = np.stack([up[..., 0], lo[..., 0] * up[..., 1] * gap[:, None, 0], lo[..., 1] * up[..., 2] * gap[:, None, 1], lo[..., 2]], -1)
    p[:, th == -np.inf] = [1, 0, 0, 0]; p[:, th == np.inf] = [0, 0, 0, 1]; return p
def logp(T, th): return np.log(np.maximum(probs(T, th), 1e-300))
def like(U, lp): return np.exp(sum(lp[j][:, U[:, j]].T for j in range(U.shape[1])))
def grad_items(x, U, R, th):
    """d/dx of sum R * log p; R: pattern x node expected counts"""
    P = np.reshape(x, (-1, 4)); J = len(P); f = np.isfinite(th); t = th[f]; R = R[:, f]; e2, e3 = np.exp(P[:, 2]), np.exp(P[:, 3]); G = np.zeros((J, 4)); p = probs(items(x), t)
    for j in range(J):
        C = np.stack([R[U[:, j] == k].sum(0) for k in range(4)], 1); a = np.exp(P[j, 0]); d = np.array([P[j, 1], P[j, 1] - e2[j], P[j, 1] - e2[j] - e3[j]]); s = sig(a * t[:, None] + d); v = s * (1 - s); q = C / np.maximum(p[j], 1e-300)
        D = (q[:, 1:] - q[:, :-1]) * v                                                  # derivative by d1, d2, d3 at each node
        G[j] = (D * a * t[:, None]).sum(), D.sum(), -e2[j] * D[:, 1:].sum(), -e3[j] * D[:, 2].sum()
    return G.ravel()

# ---- populations
def normal(mu=0.0, sd=1.0, pi=0.0, g=NODES): w = np.r_[0, np.exp(-.5 * ((g[1:] - mu) / sd) ** 2)]; w *= (1 - pi) / w.sum(); w[0] = pi; return w
def any_shape(L, c, w=None, gap=.05, steps=300):
    """Weights maximizing sum c log(L w), sum w = 1 (constrained Newton with nonnegative least squares). Returns weights and a bound on the log-likelihood still to be gained."""
    n = c.sum(); w = np.full(L.shape[1], 1 / L.shape[1]) if w is None else .999 * w + .001 / len(w); r = np.sqrt(c / n)[:, None]
    for _ in range(steps):
        m = L @ w; D = L.T @ (c / m) - n
        if D.max() <= gap: break
        S = r * (L / m[:, None]); K = S.T @ S; h = 2 * S.T @ r.ravel(); big = 1e4                     # min |S v - 2 r|^2 with sum v = 1
        K2 = K + big * np.ones_like(K); C = np.linalg.cholesky(K2 + 1e-12 * np.trace(K) * np.eye(len(K))); v = nnls(C.T, np.linalg.solve(C, h + big), maxiter=5000)[0]; v /= v.sum(); d = v - w
        f0 = c @ np.log(m); Ld = L @ d; t = 1.0; slope = D @ d
        while c @ np.log(np.maximum(m + t * Ld, 1e-300)) < f0 + 1e-4 * t * slope and t > 1e-10: t /= 2
        if t <= 1e-10: break
        w = np.maximum(w + t * d, 0); w /= w.sum()
    m = L @ w; return w, float((L.T @ (c / m) - n).max())

# ---- fits
def start(D):
    X = D.U; J = X.shape[1]; q = np.array([[(D.c * (X[:, j] >= k)).sum() / D.n for k in (1, 2, 3)] for j in range(J)]); return work(np.column_stack([np.full(J, 1.8), np.sqrt(1 + 1.8 ** 2 / 2.89) * -np.log(q / (1 - q)) / 1.7]))
def fit(D, kind, x0=None, positive=False, T0=None):
    """kind A, B or C. positive: likelihood given a total above zero (D must hold only such people). T0: a fit of A, used as start and, for B, to pin the scale (item 2's slope and first threshold)."""
    J = D.U.shape[1]; th = GRID if kind == "B" else NODES; Z = np.zeros((1, J), int); keep = {"w": None}; n = D.n
    x = (start(D) if T0 is None else work(T0)) if x0 is None else x0; free = np.ones(4 * J, bool)
    if kind == "B": free[4:6] = False
    if kind == "C": x = np.r_[x, -1.0]; free = np.r_[free, True]
    base = x.copy(); assert not (positive and kind == "C"); fin = th[1:] if positive else th
    def fun(v, full=False):
        x = base.copy(); x[free] = v; y = x[:4 * J]; lp = logp(items(y), fin); L = like(D.U, lp)
        if kind == "B":
            K = L
            if positive: p0 = np.exp(lp[:, :, 0].sum(0)); K = L / (1 - p0)
            keep["w"], gp = any_shape(K, D.c, keep["w"]); w = keep["w"]; m = K @ w; ll = D.c @ np.log(m); R = K * (D.c / m)[:, None] * w; g = grad_items(y, D.U, R, fin)
            if positive: g += grad_items(y, Z, (R.sum(0) * p0 / (1 - p0))[None], fin)
        else:
            pi = sig(x[-1]) if kind == "C" else 0; w = normal(0, 1, pi); w = w[1:] / w[1:].sum() if positive else w; m = L @ w; ll = D.c @ np.log(m); R = L * (D.c / m)[:, None] * w; g = grad_items(y, D.U, R, fin); gp = np.nan
            if positive: p0 = np.exp(lp[:, :, 0].sum(0)); m0 = p0 @ w; ll -= n * np.log(1 - m0); g += grad_items(y, Z, (n / (1 - m0) * p0 * w)[None], fin)
            if kind == "C": g = np.r_[g, R[:, 0].sum() - pi * n]
        return (ll, w, gp, y, x) if full else (-ll / n, -g[free] / n)
    o = minimize(fun, base[free], jac=True, method="L-BFGS-B", options=dict(maxiter=3000, maxfun=4000, ftol=1e-15, gtol=1e-7, maxcor=40))
    ll, w, gp, y, x = fun(o.x, True); gr = np.abs(fun(o.x)[1]).max()
    if gr > (2e-5 if kind != "B" else 1e-4): raise RuntimeError(f"{kind}: not converged, gradient {gr:.1e}")
    return dict(kind=kind, T=items(y), w=w, th=fin, ll=ll, gap=gp, grad=gr, pi=w[0] if kind != "A" and not positive else 0.0, it=o.nit)
def refit_shape(D, F):
    """Items held; population refitted inside the family of F"""
    G = dict(F); L = like(D.U, logp(F["T"], F["th"]))
    if F["kind"] == "B": G["w"], G["gap"] = any_shape(L, D.c)
    else:
        z = F["kind"] == "C"; W = lambda v: normal(v[0], np.exp(v[1]), sig(v[2]) if z else 0); f = lambda v: -(D.c @ np.log(L @ W(v))) / D.n; go = lambda v: minimize(f, v, method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-12, maxiter=4000))
        o = go([0, 0]) if not z else min((go([0, 0, q]) for q in (-1, -3, -8)), key=lambda o: o.fun); G["w"] = W(o.x); G["shape"] = o.x        # C contains A: a start near no always-zero class
    G["pi"] = G["w"][0]; m = L @ G["w"]; G["ll"] = D.c @ np.log(m); return G
def person_ll(D, F): return np.log(like(D.U, logp(F["T"], F["th"])) @ F["w"])[D.inv]

# ---- totals
def law(T, th):
    p = probs(T, th); L = np.ones((p.shape[1], 1))
    for q in p: N = np.zeros((len(L), L.shape[1] + 3)); [N.__setitem__((slice(None), slice(k, k + L.shape[1])), N[:, k:k + L.shape[1]] + L * q[:, k:k + 1]) for k in range(4)]; L = N
    return L
def expected(T, th): return (probs(T, th) @ np.arange(4)).sum(0)
def theta_at(T, s): return brentq(lambda t: expected(T, t)[0] - s, -60, 60, xtol=1e-13)
def move(T, k, c): S = T.copy(); S[:, 0] /= k; S[:, 1:] = S[:, 1:] * k + c; return S
def line_up(F, R):
    """Scale and shift that carry F's severity to R's: expected-score curves agree over expected scores 1 to maximum - 1"""
    M = 3 * len(R); t = np.linspace(theta_at(R, 1), theta_at(R, M - 1), 200); r = expected(R, t); a1, a2 = theta_at(F, M * .15), theta_at(F, M * .7); r1, r2 = theta_at(R, M * .15), theta_at(R, M * .7); k = (r2 - r1) / (a2 - a1)
    o = minimize(lambda q: ((expected(move(F, *q), t) - r) ** 2).sum(), [k, r1 - k * a1], method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-13, maxiter=5000)); return o.x[0], o.x[1], np.abs(expected(move(F, *o.x), t) - r).max()
