"""Leave-one-cycle-out gains and unweighted fits from mirt's own refits (mirt_refit.R), in the files every later program reads; the Python versions are kept beside them with _python in the name. Usage: heldout_mirt.py
Rewrites out/multi_heldout_PHQ-9.csv, the unweighted columns and BIC of out/multi_PHQ-9.csv, data/heldout_params.csv; writes out/heldout_against_python.csv. Then two_trait_checks.R heldout repeats the gains in R."""
import csv, os, shutil, numpy as np, core as K, multi as M, criteria as Q
from core import HERE
rd = lambda p: list(csv.DictReader(open(f"{HERE}/{p}"))); f = lambda n: f"{HERE}/{n}"; g = M.GROUP["PHQ-9"]; MS = M.NAMES + M.EXTRA; F = {(r["model"], r["set"]): r for r in rd("out/mirt_refits.csv")}
need = [(m, s) for m in MS for s in ["unweighted"] + [f"out{y}" for y in range(1, 9)]]; lost = [k for k in need if k not in F or F[k]["converged"] != "TRUE"]; assert not lost, lost
for n in ("out/multi_heldout_PHQ-9", "out/multi_PHQ-9"):
    if not os.path.exists(f(n + "_python.csv")): assert n != "out/multi_PHQ-9", "run use_mirt.py first"; shutil.copy(f(n + ".csv"), f(n + "_python.csv"))
MID = {"RS", "RT", "RB"}; old = [r for r in rd("out/multi_heldout_PHQ-9_python.csv") if "ER" not in (r["model"], r["against"])]; pairs = list(dict.fromkeys((r["model"], r["against"]) for r in old)); old = [r for r in old if not MID & {r["model"], r["against"]}] + [r for r in rd("out/middle_heldout_python.csv") if {r["model"], r["against"]} <= set(MS)]      # Python: rows of RS, RT, RB from the middle-fixed fits, where that pair was fitted
O, P, keep = [], [], {}
for y in range(1, 9):
    H = K.read("PHQ-9", [y]); l = {}
    for m in MS: x = np.array([float(r["value"]) for r in rd(f"out/mirt_refit_{m}_out{y}.csv")]); l[m] = M.pll(m, x, H, g); P += [[y, m, i, f"{v:.12g}"] for i, v in enumerate(x)]
    for a, b in pairs: e = Q.se(H, l[a] - l[b]); O.append(["PHQ-9", f"cycle {y}", a, b, H.n, f"{1000 * e[0]:.3f}", f"{1000 * e[1]:.3f}"]); keep.setdefault((a, b), []).append((e[0] * H.n, e[1] * H.n, H.n))
for (a, b), v in keep.items(): v = np.array(v); O.append(["PHQ-9", "all left-out samples", a, b, int(v[:, 2].sum()), f"{1000 * v[:, 0].sum() / v[:, 2].sum():.3f}", f"{1000 * np.sqrt((v[:, 1] ** 2).sum()) / v[:, 2].sum():.3f}"])
wr = lambda p, R: csv.writer(open(f(p), "w"), lineterminator="\n").writerows(R); wr("out/multi_heldout_PHQ-9.csv", [["scale", "sample", "model", "against", "people", "gain_per_1000", "se_per_1000"]] + O); wr("data/heldout_params.csv", [["cycle", "model", "position", "value"]] + P)
was = {(r["sample"], r["model"], r["against"]): float(r["gain_per_1000"]) for r in old}; C = [[r[1], r[2], r[3], r[5], f"{was[r[1], r[2], r[3]]:.3f}", f"{float(r[5]) - was[r[1], r[2], r[3]]:.3f}"] if (r[1], r[2], r[3]) in was else [r[1], r[2], r[3], r[5], "", ""] for r in O]; wr("out/heldout_against_python.csv", [["sample", "model", "against", "mirt_gain_per_1000", "python_gain_per_1000", "difference"]] + C)
T = list(csv.reader(open(f("out/multi_PHQ-9.csv")))); U = {m: float(F[m, "unweighted"]["logLik"]) for m in MS}; n = int(F["A", "unweighted"]["people"])
for r in T[1:]: r[5] = f"{U[r[1]]:.2f}"; r[6] = f"{U[r[1]] - U['A']:.2f}"; r[7] = f"{-2 * (U[r[1]] - U['A']) + (int(r[2]) - 36) * np.log(n):.1f}"
wr("out/multi_PHQ-9.csv", T); G = lambda D: sorted(MS[1:], key=lambda m: -D["all left-out samples", m, "A"]); new = {(r[1], r[2], r[3]): float(r[5]) for r in O}
print("largest difference from Python, per 1,000:", max(abs(float(c[5])) for c in C if c[5])); print("order, mirt  ", *G(new)); print("order, Python", *G(was)); [print(m, new["all left-out samples", m, "A"], was["all left-out samples", m, "A"]) for m in G(new)]
