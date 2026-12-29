"""Largest false-positive rate over every possible person, by search (not a certified bound). Supplement S7.

A person here is any set of probabilities of the answers 0 to 3 to the nine items. The nine answers are independent
within a visit, visits are independent, and nothing changes between visits. No response model and no range of traits.
Left out: answers that depend on each other within a visit.

usage: any_person.py make [STARTS]   search, write out/any_person.csv
       any_person.py check [FILE]    recompute every stored rate from the stored person in exact fractions; compare the
                                     5- and 11-point values with the binomial tails they equal; exit 1 on a difference
"""
import csv, math, pathlib, sys
from fractions import Fraction as Fr
OUT = pathlib.Path(__file__).resolve().parent.parent / "out/any_person.csv"; RULES = ("drop 5", "drop 8", "drop 10", "drop 11", "confirmed 5")

def rate(rule, items):
    """exact chance that the rule is met; items: nine lists of four probabilities"""
    d = [Fr(1)]
    for q in items: d = [sum(d[s - k] * q[k] for k in range(4) if 0 <= s - k < len(d)) for s in range(len(d) + 3)]
    F = [sum(d[:s + 1]) for s in range(28)]
    if rule.startswith("drop"): c = int(rule.split()[1]); return sum(d[s] * F[s - c] for s in range(c, 28))
    return sum(d[a] * d[b] * F[math.floor(Fr(a + b, 2) - 5)] ** 2 for a in range(28) for b in range(28) if a + b >= 10)

def person(text): 
    P = [[Fr(v) for v in i.split()] for i in text.split(";")]; assert len(P) == 9 and all(len(q) == 4 and min(q) >= 0 and sum(q) == 1 for q in P); return P

def check(f):
    R = list(csv.DictReader(open(f))); bad = [] if [r["rule"] for r in R] == list(RULES) else ["rules"]
    for r in R:
        v = rate(r["rule"], person(r["item_probabilities"]))
        if abs(100 * float(v) - float(r["largest_found_pct"])) > 5e-7: bad.append(f"{r['rule']}: stored {r['largest_found_pct']}, recomputed {100 * float(v):.6f}")
    half = [[Fr(1, 2), Fr(0), Fr(0), Fr(1, 2)]] * 9; tail = lambda k: Fr(sum(math.comb(18, j) for j in range(k, 19)), 2 ** 18)
    for rule, k in (("drop 5", 11), ("drop 11", 13)):      # every item 0 or 3 with chance one half
        if rate(rule, half) != tail(k): bad.append(f"{rule}: rate of the half person is not P(Bin(18, 1/2) >= {k})")
        s = next(float(r["largest_found_pct"]) for r in R if r["rule"] == rule)
        if abs(s - 100 * float(tail(k))) > 1e-4: bad.append(f"{rule}: search {s}, binomial tail {100 * float(tail(k)):.6f}")
    print("ANY PERSON CHECK", "FAIL " + "; ".join(bad) if bad else "PASS"); return bool(bad)

def best(a):
    import numpy as np
    from scipy.optimize import minimize
    rule, starts = a; rng = np.random.default_rng([2026, RULES.index(rule)]); s = np.arange(28); k = np.floor(np.arange(55) / 2 - 5).astype(int)
    M = None if rule[0] == "c" else (s[:, None] - s[None, :] >= int(rule.split()[1])).astype(float)
    def soft(x): e = np.exp(x.reshape(9, 4) - x.reshape(9, 4).max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
    def f(x):
        q = soft(x); d = np.ones(1)
        for i in q: d = np.convolve(d, i)
        return -(d @ M @ d) if M is not None else -(np.convolve(d, d) @ np.where(k >= 0, np.cumsum(d)[np.maximum(k, 0)], 0) ** 2)
    V = []
    for _ in range(starts): o = minimize(f, rng.normal(0, rng.choice([.5, 1, 3, 6]), 36), method="L-BFGS-B", bounds=[(-25, 25)] * 36, options=dict(maxiter=500, maxfun=80000)); V.append((-o.fun, o.x))
    v, x = max(V, key=lambda t: t[0]); near = sum(u > v - 1e-5 for u, _ in V); P = []
    for q in soft(x): c = [Fr(round(float(p) * 10 ** 7), 10 ** 7) for p in q]; j = max(range(4), key=lambda i: c[i]); c[j] += 1 - sum(c); P.append(c)
    r = rate(rule, P); assert abs(float(r) - v) < 1e-6; mean = float(sum(i * p for q in P for i, p in enumerate(q)))
    return [rule, f"{100 * float(r):.7f}", starts, near, f"{mean:.2f}", "; ".join(" ".join(f"{float(p):.7f}" for p in q) for q in P)]

if __name__ == "__main__":
    if sys.argv[1] == "check": sys.exit(check(sys.argv[2] if len(sys.argv) > 2 else OUT))
    from multiprocessing import Pool
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    with Pool(2) as p: R = p.map(best, [(r, n) for r in RULES], chunksize=1)
    with open(OUT, "w", newline="") as h: csv.writer(h, lineterminator="\n").writerows([["rule", "largest_found_pct", "starts", "starts_within_0.001_point", "expected_score", "item_probabilities"]] + R)
    [print(*r[:5]) for r in R]; sys.exit(check(OUT))
