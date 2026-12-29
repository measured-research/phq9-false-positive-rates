"""Stable habits for the paper: the largest value of all searches (stable_habits.py, habits_below.py, habits_second.R). Writes out/stable_habits_summary.csv"""
import csv
from core import HERE
rd = lambda n: list(csv.DictReader(open(f"{HERE}/out/{n}.csv"))); R = []
for m in ("A", "F2", "TL", "BF", "RS", "RT", "RB", "H", "HZ", "HS", "MZ"):
    T = {(r["stable_share_pct"], r["rule"], r["quantity"]): float(r["R"]) for r in rd(f"habits_second_{m}")}
    for r in rd(f"stable_habits_below_10_{m}"):
        for q, reg in (("traits and habits together in their central 99%", "together"), ("traits in their central 99%, habits in theirs", "each")):
            if r["region"] == reg: k = r["stable_share_pct"], r["rule"], "largest rate found, " + q; T[k] = max(T.get(k, -1), float(r["largest_found_expected_10_or_more"]), float(r["largest_found_expected_below_10"]))
    for r in rd(f"stable_habits_{m}"):
        k = r["stable_share_pct"], r["rule"]; big = lambda c, q: f"{max(float(r[c]), T.get((*k, 'largest rate found, ' + q), -1)):.3f}"; R.append([m, *k, r["average_expected_10_or_more"], r["p99"], r["largest_average_at_one_set_of_traits_central99"], big("largest_found_traits_and_habits_central99", "traits and habits together in their central 99%"), big("largest_found_traits_central99_and_habits_central99_each", "traits in their central 99%, habits in theirs"), r["largest_found_without_habits_traits_as_far_out_as_the_joint_region"], r["retest_correlation_all_adults"], r["retest_correlation_expected_10_or_more"], "both programs" if (*k, "average, expected score 10 or more") in T else "first program only"])
csv.writer(open(f"{HERE}/out/stable_habits_summary.csv", "w"), lineterminator="\n").writerows([["model", "stable_share_pct", "rule", "average_expected_10_or_more", "p99_expected_10_or_more", "largest_averaged_over_habits_traits_central99", "largest_found_joint_central99", "largest_found_each_central99", "largest_found_no_habits_traits_as_far_out_as_joint", "retest_correlation_all_adults", "retest_correlation_expected_10_or_more", "checked"]] + R)
