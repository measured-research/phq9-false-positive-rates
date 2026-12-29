"""Models with a second dimension: fits by weighted maximum likelihood (torch gradients, L-BFGS). Parameter layout per model: `unpack`.
Every model is written as cum(P, t): P(answer >= 1, 2, 3) for each item at trait values t; t = (first trait, second trait[, group factor])."""
import numpy as np, torch
from scipy.optimize import minimize
import core as K
torch.set_default_dtype(torch.float64); torch.set_num_threads(4); S = torch.sigmoid
GROUP = {"PHQ-9": [2, 3, 4, 7], "PHQ-8": [2, 3, 4, 7], "GAD-7": [3, 4]}      # somatic items (0-based); GAD-7: trouble relaxing, restlessness
NAMES = ["A", "F2", "TL", "BF", "RS", "RT", "RB", "H", "HZ", "HS"]; EXTRA = ["MZ"]; MIDDLE = ("RS", "RT", "RB"); LOWEST = {"RSL": "RS", "RTL": "RT", "RBL": "RB"}; SENS = ["RSL", "RTL", "RBL", "ER"]; STYLE = MIDDLE + tuple(SENS); GRM = ("A", "F2", "TL", "BF") + STYLE      # spread of the thresholds around the middle one (main); around the lowest (RSL, RTL, RBL) or their mean (ER): sensitivity analysis
def norm(h, m): x = np.arange(-round(m / h), round(m / h) + 1) * h; w = np.exp(-x * x / 2); return x, w / w.sum()
def plane(h=.25, m=6, cut=1e-9): x, w = norm(h, m); a, b = (v.ravel() for v in np.meshgrid(x, x, indexing="ij")); W = np.outer(w, w).ravel(); k = W > cut; return torch.tensor(a[k]), torch.tensor(b[k]), torch.tensor(W[k] / W[k].sum())
X1, W1 = (torch.tensor(v) for v in norm(.1, 6)); Z1, Z2, WW = plane(); ZG, WG = (torch.tensor(v) for v in norm(.4, 5.2))      # group factor
def thr(p): return torch.stack([p[:, 0], p[:, 0] - torch.exp(p[:, 1]), p[:, 0] - torch.exp(p[:, 1]) - torch.exp(p[:, 2])], 1)      # intercepts d1 > d2 > d3
def unpack(m, x, J, g):
    """dict of item values. slopes on logs unless a group loading (free sign)"""
    x = torch.as_tensor(x); k = len(g); P = {}
    if m == "MZ": q = x[:6 * J].reshape(J, 6); return dict(a0=torch.exp(q[:, 0]), c0=q[:, 1], a=torch.exp(q[:, 2]), d=thr(q[:, 3:]), r=torch.tanh(x[6 * J]))
    if m in GRM:
        q = x[:4 * J].reshape(J, 4); P["a"] = torch.exp(q[:, 0]); P["d"] = thr(q[:, 1:]); r = x[4 * J:]
        if m == "F2": P["r"] = torch.tanh(r[0])
        if m in ("TL", "BF", "RT", "RB", "RTL", "RBL"): v = torch.zeros(J); v = v.index_add(0, torch.tensor(g), r[:k]); P["g"] = v if m in ("TL", "RT", "RTL") else v.index_add(0, torch.tensor([j for j in range(J) if j not in g]), r[k:J])
        if m in STYLE: P["s"] = torch.exp(r[-2]); P["r"] = torch.tanh(r[-1])
    else:
        q = x[:5 * J].reshape(J, 5); P.update(a0=torch.exp(q[:, 0]), c0=q[:, 1], a1=torch.exp(q[:, 2]), d1=q[:, 3], gap=torch.exp(q[:, 4]), r=torch.tanh(x[5 * J])); r = x[5 * J + 1:]
        if m == "HZ": P["pi"] = S(r[0])
        if m == "HS": o = torch.zeros(J); P["g0"] = o.index_add(0, torch.tensor(g), r[:k]); P["g1"] = o.index_add(0, torch.tensor(g), r[k:])
    return P
def size(m, J, k): return {"A": 4 * J, "F2": 4 * J + 1, "TL": 4 * J + k, "BF": 5 * J, "RS": 4 * J + 2, "RT": 4 * J + k + 2, "RB": 5 * J + 2, "ER": 4 * J + 2, "MZ": 6 * J + 1, "H": 5 * J + 1, "HZ": 5 * J + 2, "HS": 5 * J + 1 + 2 * k}[LOWEST.get(m, m)]
def cum(m, P, t, items, g):
    """items x nodes x 3. t: tuple of node vectors (broadcast)"""
    o = []
    for j in items:
        if m == "MZ": o.append(S(P["a0"][j] * t[0] + P["c0"][j])[..., None] * S((P["a"][j] * t[1])[..., None] + P["d"][j]))
        elif m in GRM:
            th = t[1] if m == "F2" and j in g else t[0]; l = P["a"][j] * th
            if m in ("TL", "BF", "RT", "RB", "RTL", "RBL") and len(t) > 2 and t[2] is not None: l = l + P["g"][j] * t[2]
            d = P["d"][j]
            if m == "ER": o.append(S(l[..., None] + d.mean() + (d - d.mean()) * torch.exp(P["s"] * t[1])[..., None])); continue
            if m in MIDDLE: e = torch.exp(P["s"] * t[1]); o.append(torch.stack([S(l + d[1] + (d[0] - d[1]) * e), S(l + d[1]).expand_as(l + e), S(l + d[1] + (d[2] - d[1]) * e)], -1)); continue
            o.append(torch.stack([S(l + d[0]), S(l + d[0] - (d[0] - d[1]) * torch.exp(P["s"] * t[1])), S(l + d[0] - (d[0] - d[2]) * torch.exp(P["s"] * t[1]))], -1) if m in STYLE else S(l[..., None] + d))
        else:
            l0, l1 = P["a0"][j] * t[0] + P["c0"][j], P["a1"][j] * t[1] + P["d1"][j]
            if m == "HS": l0, l1 = l0 + P["g0"][j] * t[2], l1 + P["g1"][j] * t[2]
            s = S(l0); o.append(torch.stack([s, s * S(l1), s * S(l1 - P["gap"][j])], -1))
    return torch.stack(o)
def cats(C): return torch.stack([1 - C[..., 0], C[..., 0] - C[..., 1], C[..., 1] - C[..., 2], C[..., 2]], -1).clamp_min(1e-300)
class Pat:
    """answer patterns split into the group items and the rest, so that group factors are integrated once per distinct part"""
    def __init__(s, D, g):
        J = D.U.shape[1]; s.J, s.g, s.h = J, list(g), [j for j in range(J) if j not in g]; f = lambda c: [torch.tensor(np.asarray(v).ravel() if i else v) for i, v in enumerate(np.unique(D.U[:, c], axis=0, return_inverse=True))]; (s.G, s.ig), (s.R, s.ir) = f(s.g), f(s.h); s.c = torch.tensor(D.c); s.n = D.n; s.zero = torch.tensor(D.U.sum(1) == 0)
def part(m, P, t, items, pats, g, spec):
    """nodes x distinct answers of these items; a group factor is integrated out"""
    if spec: C = cats(cum(m, P, tuple(None if v is None else v[:, None] for v in t[:2]) + (ZG[None],), items, g))
    else: C = cats(cum(m, P, tuple(t[:2]) + (None if len(t) < 3 else t[2],), items, g))
    l = 0
    for i in range(len(items)): l = l + torch.log(C[i])[..., pats[:, i]]
    return torch.einsum("gzp,z->gp", torch.exp(l), WG) if spec else torch.exp(l)
def nodes(m, P):
    if m in ("A", "TL", "BF"): return (X1, None), W1
    r = P["r"]; return (Z1, r * Z1 + torch.sqrt(1 - r * r) * Z2), WW
def plik(m, x, Q):
    P = unpack(m, x, Q.J, Q.g); t, w = nodes(m, P)
    if m == "TL": A, B = part(m, P, t, Q.g, Q.G, Q.g, True), part("A", P, t, Q.h, Q.R, Q.g, False)
    elif m in ("RT", "RTL"): A, B = part(m, P, t, Q.g, Q.G, Q.g, True), part(m.replace("T", "S"), P, t, Q.h, Q.R, Q.g, False)
    elif m in ("BF", "RB", "RBL"): A, B = part(m, P, t, Q.g, Q.G, Q.g, True), part(m, P, t, Q.h, Q.R, Q.g, True)
    elif m == "HS": A, B = part(m, P, t, Q.g, Q.G, Q.g, True), part("H", P, t, Q.h, Q.R, Q.g, False)
    else: A, B = part(m, P, t, Q.g, Q.G, Q.g, False), part(m, P, t, Q.h, Q.R, Q.g, False)
    L = ((A[:, Q.ig] * B[:, Q.ir]) * w[:, None]).sum(0); return P["pi"] * Q.zero + (1 - P["pi"]) * L if m == "HZ" else L
def start(m, J, k, xA=None, xH=None, xR=None):
    m = LOWEST.get(m, m)
    if m in ("RT", "RB"): return np.r_[xR[:4 * J], [.7] * (k if m == "RT" else J), xR[4 * J:]]
    if m == "A": return np.tile([.7, -2., .3, 0.], J)
    if m == "MZ": y = np.reshape(xH[:5 * J], (J, 5)); return np.r_[np.column_stack([y[:, :2], y[:, 2], y[:, 3] + 2, np.full(J, .7), y[:, 4]]).ravel(), xH[5 * J]]
    if m in ("F2", "TL", "BF", "RS", "ER"): return np.r_[xA, {"ER": [-1., 0.], "F2": [1.2], "TL": [.8] * k, "BF": [.8] * J, "RS": [-1., 0.]}[m]]
    if m == "H": return np.r_[np.tile([.7, -2., .5, -1., .5], J), .8]
    return np.r_[xH, [-3.]] if m == "HZ" else np.r_[xH, [.6] * k, [.3] * k]
def fit(m, D, g, x0):
    Q = Pat(D, g)
    def f(x): v = torch.tensor(x, requires_grad=True); l = -(Q.c @ torch.log(plik(m, v, Q))) / Q.n; l.backward(); return l.item(), v.grad.numpy().copy()
    o = minimize(f, x0, jac=True, method="L-BFGS-B", options=dict(maxiter=2000, maxfun=3000, ftol=1e-14, gtol=1e-6, maxcor=40)); return o.x, -o.fun * Q.n, np.abs(o.jac).max(), o.nfev
def pll(m, x, D, g):
    with torch.no_grad(): return torch.log(plik(m, x, Pat(D, g))).numpy()[D.inv]
