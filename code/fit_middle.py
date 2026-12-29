"""Python fits of the answering-style models with the middle threshold fixed, as a cross-check of mirt. Usage: fit_middle.py RS|RT|RB... Starts: the older version's values, and dispersed random starts 1 to 3 (refits.py). Writes the model's rows of data/multi_PHQ-9_python.npz, out/multi_items_PHQ-9_python.csv and out/multi_PHQ-9_python.csv, and out/fit_middle_starts.csv"""
import csv, os, shutil, sys, time, numpy as np, core as K, multi as M, refits as F
from core import HERE
f = lambda n: f"{HERE}/{n}"; D = K.read("PHQ-9"); g = M.GROUP["PHQ-9"]
for a, e in (("data/multi_PHQ-9", ".npz"), ("out/multi_items_PHQ-9", ".csv"), ("out/multi_PHQ-9", ".csv")):
    if not os.path.exists(f(a + "_python" + e)): shutil.copy(f(a + e), f(a + "_python" + e))
for m in sys.argv[1:]:
    X = dict(np.load(f("data/multi_PHQ-9_python.npz"))); best = None
    for s in range(0 if m + "L" in X else 1, 4):
        t = time.time(); x = X[m + "L"].copy() if s == 0 else F.draw(m, 9, 4, s)
        for _ in range(4):
            x, l, gr, n = M.fit(m, D, g, x)
            if gr < 3e-6: break
        r = [m, "older version" if s == 0 else s, f"{l:.4f}", f"{gr:.1e}", f"{time.time() - t:.0f}"]; print(*r, flush=True); p = f("out/fit_middle_starts.csv"); new = not os.path.exists(p); h = csv.writer(open(p, "a"), lineterminator="\n")
        if new: h.writerow(["model", "start", "logLik", "largest_gradient", "seconds"])
        h.writerow(r)
        if best is None or l > best[1] + 1e-6: best = x, l
    x, l = best; assert len(x) == M.size(m, 9, 4); X[m] = x; X.pop(m + "|unweighted", None); np.savez(f("data/multi_PHQ-9_python.npz"), **X)
    I = list(csv.reader(open(f("out/multi_items_PHQ-9_python.csv"))))
    for r in I[1:]:
        if r[1] == m: r[3] = f"{x[int(r[2])]:.12g}"
    csv.writer(open(f("out/multi_items_PHQ-9_python.csv"), "w"), lineterminator="\n").writerows([r for r in I if r[1] != "ER"]); T = list(csv.reader(open(f("out/multi_PHQ-9_python.csv")))); a = next(float(r[3]) for r in T if r[1] == "A")
    for r in T[1:]:
        if r[1] == m: r[3], r[4], r[5], r[6], r[7] = f"{l:.2f}", f"{l - a:.2f}", "", "", ""
    csv.writer(open(f("out/multi_PHQ-9_python.csv"), "w"), lineterminator="\n").writerows([r for r in T if r[1] != "ER"])
