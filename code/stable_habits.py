"""Stable answer habits under any of the models. Usage: stable_habits.py MODEL... Writes out/stable_habits_MODEL.csv
Each P(answer >= k) = S(eta), eta the model's own value at the person's traits, becomes S(g(eta) + s u): u is a normal effect of this person on this item, the same at every visit. g solves E_u S(g(eta) + s u) = S(eta) for every eta, so at every trait value the answer probabilities at one visit are exactly the model's own, and one visit cannot tell the two apart.
Hurdle models: the presence part and the how-often part of each item get separate, independent effects (18 in all); the average of a product of independent terms is the product of the averages. MZ: one effect on whether the item can be above 0 and one on its graded part, likewise. The always-zero class of HZ scores 0 at every visit and has no effects. Share: s^2 / (s^2 + pi^2 / 3), the stable part of the variation of an answer that traits do not explain.
Columns: average over people with expected score 10 or more (the model's own expected score, so the same people at every share); largest average at one set of trait values, central 99% of traits (averaged over habits); percentiles over people with own expected score 10 or more; largest rate found over the central 99% of traits and habits together; the same with traits in their own central 99% and habits in theirs; without habits, traits as far out as the joint region allows; correlation of total scores at two visits, nothing changed (all adults; expected score 10 or more)."""
import csv, math, sys, time, numpy as np, score_laws as B, change_rules as Q
from core import HERE
from scipy.stats import chi2
S = lambda v: 1 / (1 + np.exp(-np.clip(v, -700, 700))); Z, WZ = np.polynomial.hermite_e.hermegauss(81); WZ = WZ / WZ.sum()
def solve(s):
    """g as a table: eta -> g(eta)"""
    if s == 0: return lambda e: e
    g = np.linspace(-90, 0, 9001); lh = np.logaddexp.reduce(np.log(WZ) - np.logaddexp(0, -(g[:, None] + s * Z)), axis=1); e = lh - np.log(-np.expm1(lh)); E, G = np.r_[e, -e[-2::-1]], np.r_[g, -g[-2::-1]]; return lambda x: np.interp(x, E, G)
def etas(mod, t):
    """the model's own positions: first part people x 9 (x 3), second part people x 9 x 2 for a hurdle, x 3 for MZ"""
    kind, A0, A1, d, st, r, act = mod; l = t @ A0.T
    if kind == 1: return l + d[:, 0], (t @ A1.T)[..., None] + d[:, 1:3]
    if kind == 2: return l + d[:, 0], (t @ A1.T)[..., None] + d[:, 1:4]
    if kind == 0: assert st == 0; return l[..., None] + d, None
    assert kind == 3; return (l + d[:, 0])[..., None] + d[:, 1:] * np.exp(st * t[:, 1])[:, None, None], None
def cum(mod, t, u, s, g):
    a, b = etas(mod, t)
    if b is None: return S(g(a) + s * u[:, :9, None])
    p = S(g(a) + s * u[:, :9])[..., None]; q = p * S(g(b) + s * u[:, 9:, None]); return q if mod[0] == 2 else np.concatenate([p, q], -1)
def rates(mod, t, u, s, g): L = Q.laws(cum(mod, t, u, s, g)); return np.column_stack([L @ np.arange(28), Q.values(L, Q.N, Q.T, Q.I)])
if __name__ == "__main__":
    for m in sys.argv[1:]:
        mod, pi = Q.setup(m); k = 18 if mod[0] in (1, 2) else 9; dim = len(mod[6]); act = np.isin(np.arange(4), mod[6]); t = Q.adults(mod, 18, 31); own = Q.people(mod, t, Q.N, Q.T, Q.I); hi = own[:, 0] >= 10; q = B.radius(mod, .99); inside = B.quad(mod, t) <= q; rng = np.random.default_rng(23); u = rng.normal(size=(len(t), k)); U = rng.normal(size=(2000, k)); U = np.vstack([U, -U]); R = []
        for share in (0., .1, .25, .5):
            t0 = time.time(); s = math.sqrt(math.pi ** 2 / 3 * share / (1 - share)); g = solve(s); O = np.vstack([rates(mod, t[i:i + 32768], u[i:i + 32768], s, g) for i in range(0, len(t), 32768)])
            pick = t[hi][::max(1, hi.sum() // 6)][:6]; e = etas(mod, pick); gap = 0.      # one visit: average over habits by quadrature against the model's own probabilities
            for v in e:
                if v is not None: gap = max(gap, np.abs((S(g(v)[..., None] + s * Z) * WZ).sum(-1) - S(v)).max())
            def climb(f, start, scale, tries=80):
                v = f(start); j = v.argsort()[-3:]; best = -1
                for c, v0 in zip(start[j], v[j]):
                    h = scale
                    for _ in range(tries):
                        Y = f.move(c, h); v = f(Y); a = v.argmax()
                        if v[a] > v0: v0, c = v[a], Y[a]
                        else: h *= .8
                    best = max(best, v0)
                return best
            class Mean:      # rate at one set of traits, averaged over the same 4,000 habit draws
                def __init__(z, i): z.i = i
                def __call__(z, T): return np.array([rates(mod, np.repeat(x[None], len(U), 0), U, s, g)[:, 1 + z.i].mean() for x in T]) if s else Q.people(mod, T, Q.N[z.i:z.i + 1], Q.T[z.i:z.i + 1], Q.I[z.i:z.i + 1])[:, 1]
                def move(z, c, h): W = c + h * rng.normal(size=(24, 4)) * act; return W * np.sqrt(np.minimum(1, q / np.maximum(B.quad(mod, W), 1e-12)))[:, None]
            class All:       # traits and habits together, central 99%
                Q2 = chi2.ppf(.99, dim + (k if s else 0))
                def __init__(z, i): z.i = i
                def __call__(z, Y): return rates(mod, Y[:, :4], Y[:, 4:], s, g)[:, 1 + z.i]
                def fit(z, Y): return Y * np.sqrt(np.minimum(1, z.Q2 / np.maximum(B.quad(mod, Y[:, :4]) + (Y[:, 4:] ** 2).sum(1) * (s > 0), 1e-12)))[:, None]
                def move(z, c, h): return z.fit(c + h * rng.normal(size=(200, 4 + k)) * np.r_[act, np.full(k, s > 0)])
            class Apart(All):      # traits in their own central 99%, habits in theirs
                def fit(z, Y): return np.column_stack([Y[:, :4] * np.sqrt(np.minimum(1, q / np.maximum(B.quad(mod, Y[:, :4]), 1e-12)))[:, None], Y[:, 4:] * np.sqrt(np.minimum(1, chi2.ppf(.99, k) / np.maximum((Y[:, 4:] ** 2).sum(1), 1e-12)))[:, None]])
            class Wide(All):       # no habits, traits as far out as the joint region allows
                def __call__(z, Y): return Q.people(mod, Y[:, :4], Q.N[z.i:z.i + 1], Q.T[z.i:z.i + 1], Q.I[z.i:z.i + 1])[:, 1]
                def move(z, c, h): Y = c + h * rng.normal(size=(200, 4 + k)) * np.r_[act, np.zeros(k)]; Y[:, 4:] = 0; return z.fit(Y)
            m1, m2 = (np.concatenate([Q.laws(cum(mod, t[i:i + 32768], u[i:i + 32768], s, g)) @ np.arange(28.) ** p for i in range(0, len(t), 32768)]) for p in (1, 2)); p1 = 1 - pi; mean = p1 * m1.mean(); total = p1 * m2.mean() - mean ** 2; retest = (p1 * (m1 ** 2).mean() - mean ** 2) / total; ten = own[:, 0] >= 10; retest10 = m1[ten].var() / (m2[ten].mean() - m1[ten].mean() ** 2)      # correlation of the total scores of two visits, nothing changed
            for i, r in enumerate(Q.RN):
                v = O[:, 1 + i]; w = v[hi]; M = Mean(i); A = All(i); idx = np.where(inside)[0][own[inside, 1 + i].argsort()[-3000::1000]]; Y = np.column_stack([t, u]); ok = np.where((A.fit(Y) == Y).all(1))[0]; ok = ok[v[ok].argsort()[-1200::400]]; mine = O[:, 0] >= 10; Z0 = np.column_stack([t[idx], np.zeros((len(idx), k))]); ap = np.where((Apart(i).fit(Y) == Y).all(1))[0]; ap = ap[v[ap].argsort()[-1200::400]]
                R.append([m, f"{100 * share:g}", f"{s:.3f}", f"{100 * gap:.1e}", r, Q.pc(w.mean()), Q.pc(own[hi, 1 + i].mean()), Q.pc(climb(M, t[idx], .3, 40 if s else 80))] + [Q.pc(np.quantile(v[mine], p)) for p in (.5, .9, .95, .99)] + [Q.pc(climb(A, Y[ok], .3)), Q.pc(climb(Apart(i), Y[ap], .3)), Q.pc(climb(Wide(i), Z0, .3)), f"{retest:.4f}", f"{retest10:.4f}"]); print(*R[-1], f"{time.time() - t0:.0f}s", flush=True)
        csv.writer(open(f"{HERE}/out/stable_habits_{m}.csv", "w"), lineterminator="\n").writerows([["model", "stable_share_pct", "sd_of_item_effect_logits", "one_visit_difference_points", "rule", "average_expected_10_or_more", "average_without_habits", "largest_average_at_one_set_of_traits_central99", "median", "p90", "p95", "p99", "largest_found_traits_and_habits_central99", "largest_found_traits_central99_and_habits_central99_each", "largest_found_without_habits_traits_as_far_out_as_the_joint_region", "retest_correlation_all_adults", "retest_correlation_expected_10_or_more"]] + R)
