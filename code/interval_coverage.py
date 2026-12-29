"""Figure 1: how often three kinds of 95% interval contain a person's expected score, under each model. Run item_values.py first. Usage: interval_coverage.py MODEL...
For each of 2^21 people drawn from the model, the chance of every score from 0 to 27 is calculated from the item formulas; coverage is the total chance of the scores whose interval contains the person's expected score. The ends of the intervals are read from out/coverage_all_interval_ends.csv (coverage_second.R calculates them again).
Writes out/coverage_recomputed_MODEL.csv and compares it with out/coverage_by_score.csv and out/coverage_averages.csv. Percentages are rounded down. The stored ends have six decimals, so in a step with few people the average can differ by a few thousandths of a point."""
import csv, math, sys, numpy as np, numba as nb, score_laws as B, change_rules as Q
from core import HERE
@nb.njit(cache=True)
def people(mod, V, lo, hi):
    """expected score, and coverage by each kind of interval (lo, hi: kinds x 28)"""
    O = np.zeros((len(V), 1 + len(lo))); p = np.zeros(28)
    for i in range(len(V)):
        B.law(mod, V[i], p); e = 0.0
        for s in range(28): e += s * p[s]
        O[i, 0] = e
        for k in range(len(lo)):
            for s in range(28):
                if lo[k, s] <= e <= hi[k, s]: O[i, 1 + k] += p[s]
    return O
if __name__ == "__main__":
    KIND = ("SEM", "EAP", "exact"); dn = lambda v: math.floor(1e5 * v + 1e-7) / 1e3; read = lambda f: list(csv.DictReader(open(f"{HERE}/out/{f}.csv")))
    E_ = {(r["interval"], int(r["score"])): r for r in read("coverage_all_interval_ends")}; lo, hi = (np.array([[float(E_[k, s][c]) for s in range(28)] for k in KIND]) for c in ("expected_lower", "expected_upper"))
    for m in sys.argv[1:]:
        mod, pi = Q.setup(m); u = Q.adults(mod, 21, 71); n = len(u); O = np.vstack([people(mod, u[i:i + 65536], lo, hi) for i in range(0, n, 65536)]); e = O[:, 0]; b = np.minimum((e * 10).astype(int), 269); N = np.bincount(b, minlength=270); w0 = n * pi / (1 - pi); R = []; d = {}
        for k, name in enumerate(KIND):
            c = O[:, 1 + k]; z = float(lo[k, 0] <= 0); T = np.bincount(b, c, 270)      # z: coverage in the always-zero group (hurdle model HZ only)
            for i in np.flatnonzero(N): w = w0 * (i == 0); R.append([m, name, f"{i / 10:.1f}", int(N[i]), dn((T[i] + w * z) / (N[i] + w)), ""])
            h = c[e >= 10]; R.append([m, name, "expected score 10 or more", len(h), dn(h.mean()), dn(np.quantile(h, .05))]); R.append([m, name, "all adults", n, dn(pi * z + (1 - pi) * c.mean()), dn(np.quantile(np.r_[c, np.full(round(w0), z)], .05))])
        csv.writer(open(f"{HERE}/out/coverage_recomputed_{m}.csv", "w"), lineterminator="\n").writerows([["model", "interval", "people", "draws", "average_pct", "p5_pct"]] + R)
        S = {(r["interval"], r["score_from"]): (float(r["average_pct"]),) for r in read("coverage_by_score") if r["model"] == m} | {(r["interval"], r["people"]): (float(r["average_pct"]), float(r["p5_pct"])) for r in read("coverage_averages") if r["model"] == m}
        assert len(S) == len(R); g = max(abs(x - y) for r in R for x, y in zip(r[4:], S[r[1], r[2]])); print(m, len(R), "rows; largest difference from the stored values, percentage points:", round(g, 4), "agree" if g <= .01 else "DISAGREE")
