"""Weighted PHQ-9 refits from dispersed random starts, for the seven models that no second program has fitted. Usage: refits.py MODEL FIRST LAST (start numbers). Appends to out/refits_MODEL.csv: final log-likelihood, difference from the stored fit, largest gradient (per person), largest parameter difference after aligning the signs of the group factors.
Starts: slopes log-uniform 0.5 to 4; first threshold intercepts uniform -4 to 1; gaps log-uniform 0.3 to 4; group loadings 0.2 to 2 with random signs; spread SD log-uniform 0.05 to 1.5; correlation uniform -0.8 to 0.8 (odd starts positive, even negative); always-zero share log-uniform 1 to 40%. No start uses a stored estimate."""
import csv, os, sys, time, numpy as np, core as K, multi as M
from core import HERE
def draw(m, J, k, seed):
    q = np.random.default_rng([seed, sum(map(ord, m))]); lu = lambda a, b, n: q.uniform(np.log(a), np.log(b), n); d1 = lambda: q.uniform(-4, 1, J); load = lambda n: np.exp(lu(.2, 2, n)) * q.choice([-1, 1], n); r = np.arctanh(q.uniform(.05, .8) * (1 if seed % 2 else -1))
    if m == "MZ": return np.r_[np.column_stack([lu(.5, 4, J), d1() + 1, lu(.5, 4, J), d1() + 1, lu(.3, 4, J), lu(.3, 4, J)]).ravel(), r]
    if m in M.GRM: return np.r_[np.column_stack([lu(.5, 4, J), d1(), lu(.3, 4, J), lu(.3, 4, J)]).ravel(), load({"RT": k, "RB": J, "RTL": k, "RBL": J}.get(m, 0)), lu(.05, 1.5, 1), r]
    return np.r_[np.column_stack([lu(.5, 4, J), d1(), lu(.5, 4, J), d1(), lu(.3, 4, J)]).ravel(), r, (lambda p: [np.log(p / (1 - p))])(np.exp(q.uniform(np.log(.01), np.log(.4)))) if m == "HZ" else [], load(2 * k) if m == "HS" else []]
def aligned(m, x, ref, J, g):
    """group factors have no sign of their own: flip each to agree with the stored fit"""
    x = x.copy(); k = len(g); sets = {"RT": [range(4 * J, 4 * J + k)], "RB": [range(4 * J, 4 * J + k), range(4 * J + k, 5 * J)], "HS": [range(5 * J + 1, 5 * J + 1 + 2 * k)]}.get(M.LOWEST.get(m, m), [])
    for s in sets: s = list(s); x[s] *= 1 if x[s] @ ref[s] >= 0 else -1
    return x
if __name__ == "__main__":
    m, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); D = K.read("PHQ-9"); g = M.GROUP["PHQ-9"]; J = 9; k = 4; ref = np.load(f"{HERE}/data/multi_PHQ-9.npz")[m]; l0 = {r["model"]: float(r["weighted_logL"]) for r in csv.DictReader(open(f"{HERE}/out/multi_PHQ-9.csv"))}[m]; f = f"{HERE}/out/refits_{m}.csv"
    for s in range(a, b + 1):
        t = time.time(); x0 = draw(m, J, k, s); assert len(x0) == len(ref) == M.size(m, J, k); x, l, gr, n = M.fit(m, D, g, x0); ev = n; tries = 1
        while gr > 3e-6 and tries < 4: x, l, gr, n = M.fit(m, D, g, x); ev += n; tries += 1      # restart the optimizer where it stopped
        y = aligned(m, x, ref, J, g); d = np.abs(y - ref); new = not os.path.exists(f); h = csv.writer(open(f, "a"), lineterminator="\n"); r = [m, s, f"{M.pll(m, x0, D, g) @ D.w:.1f}", f"{l:.4f}", f"{l - l0:.4f}", f"{gr:.1e}", f"{d.max():.5f}", int(d.argmax()), ev, f"{time.time() - t:.0f}"]
        if new: h.writerow(["model", "start", "logL_at_start", "logL", "minus_stored", "largest_gradient", "largest_parameter_difference", "position", "evaluations", "seconds"])
        h.writerow(r); print(*r, flush=True); np.savez(f"{HERE}/data/refit_{m}_{s}.npz", x=x)
        if l > l0 + .1: print("BETTER OPTIMUM FOUND", m, s, l - l0, flush=True)
