# Checks the certified false-positive limits of the paper. License: MIT, Copyright (c) 2026 Ming-Chih Kao.
#   Rscript code/check_limits.R              all eleven models, four rules each; writes out/check_limits.csv
#   Rscript code/check_limits.R A RB         only these models; prints, writes nothing
# Needs R with the package Rcpp and a C++ compiler. Reads out/mirt_items_MODEL.csv (item values) and no survey data.
#
# WHAT IS CHECKED. A limit says: under this model, nobody in the central 99% of adults has a higher false-positive rate.
# The program covers that region with boxes of trait values. For each box, the lemma in the Supplementary Appendix (section
# Proofs) gives a number that no person in the box can exceed. A box is accepted if that number is at most the limit;
# otherwise it is cut in half and both halves are tried. A box is dropped only if it lies wholly outside the region.
#   PASS        every box was accepted: the limit is verified.
#   FAIL        a person inside the region has a rate above the limit; the person and the rate are printed.
#   NO VERDICT  the largest number of boxes allowed was reached first.
#
# WHAT IS NOT CHECKED. The model and its item values are taken as given. PASS does not say that the model is right.
#
# ROUNDING ERROR. A box is accepted only if its bound is at least MARGIN = 1e-9 (0.0000001 percentage point) below the limit, and
# dropped only if it lies outside the region by one part in 1e9. The function rounding_error below bounds the error of the
# program's arithmetic for these eleven models; the largest value for the eleven models is about 1e-11, and the program stops if it exceeds MARGIN. This
# assumes standard double precision, an exp with an error of at most 4 units in the last place, and a qchisq accurate to 1e-10.
Rcpp::sourceCpp("code/check_limits.cpp")

# The printed limits (%). Single drops of 5, 8 and 10 points: Table 1. Confirmed 5-point drop (both of two follow-up scores at
# least 5 points below the average of two new baselines): Figure 3 and Table S3. All hold for everyone in the central 99%, at any expected score.
PRINTED <- read.table(header = TRUE, text = "
model drop5 drop8 drop10 confirmed5
A      12.8   2.9   0.76   1.8
F2     12.3   2.6   0.67   1.7
TL     12.6   2.8   0.73   1.8
BF     12.5   2.7   0.73   1.8
RS     19.5   7.5   3.3    4.3
RT     19.9   7.9   3.6    4.7
RB     20.7   8.6   4.2    4.9
H      19.9   7.8   3.4    4.5
HZ     20.1   8.1   3.5    4.6
HS     20.4   8.3   3.6    4.8
MZ     20.2   8.1   3.4    4.5")
RULES <- list(drop5 = list(drop = 5, confirmed = FALSE), drop8 = list(drop = 8, confirmed = FALSE),
              drop10 = list(drop = 10, confirmed = FALSE), confirmed5 = list(drop = 5, confirmed = TRUE))

# Table S2 as numbers. Every model is written as
#   P(X_i >= k) = L(b1_ik + sum_j a1_ij z_j) * L(b2_ik + sum_j a2_ij z_j + w_ik exp(s z_2)),   L(x) = 1 / (1 + exp(-x)),
# where the z have mean 0 and variance 1. Order of the z: first the traits that may be correlated (correlation rho), then
# the independent factors. A part that a model does not have gets b = Inf (L = 1). The values come from the R package mirt,
# under mirt's names: a = slope, d or int = intercept, gap = distance between neighboring intercepts.
read_model <- function(model, items = read.csv(paste0("out/mirt_items_", model, ".csv"))) {
  items <- items[items$group == items$group[1], ]      # HZ: the adults outside the always-zero group; that group never drops
  item <- sprintf("DPQ0%d0", 1:9)
  get <- function(name) { x <- items[items$name == name, ]; v <- x$value[match(item, x$item)]; v[is.na(v)] <- 0; v }   # not in the model: 0
  one <- function(name) items$value[items$item == "GROUP" & items$name == name]
  none <- matrix(0, 9, 3); m <- list(rho = 0, s = 0, two = FALSE, b1 = none + Inf, w = none)
  if (model %in% c("A", "F2", "TL", "BF")) {           # standard: L(a_i theta + g_i u + d_ik)
    m$b2 <- cbind(get("d1"), get("d2"), get("d3"))
    m$a2 <- cbind(get("a1"), get("a2"), get("a3"))[, 1:c(A = 1, F2 = 2, TL = 2, BF = 3)[model], drop = FALSE]
    if (model == "F2") m$rho <- one("COV_21")          # F2: z1 cognitive-affective, z2 somatic; each item has one of them
  } else if (model %in% c("RS", "RT", "RB")) {         # answering style: D_i1 = d_i2 + gap1 e, D_i2 = d_i2, D_i3 = d_i2 - gap2 e, e = exp(s v)
    m$b2 <- matrix(get("int") - get("gap1"), 9, 3)     # mirt's int is d_i1, so this is d_i2, the threshold that stays fixed
    m$w <- cbind(get("gap1"), 0, -get("gap2"))
    m$a2 <- cbind(get("slope"), 0, get("som"), get("cog"))[, 1:c(RS = 2, RT = 3, RB = 4)[model]]
    m$s <- sqrt(one("COV_22")) / 2                     # the fit used e = exp(style / 2) with a free variance; here style has variance 1
    m$rho <- one("COV_21") / sqrt(one("COV_22"))
  } else {                                             # presence (z1) times frequency (z2)
    m$two <- TRUE; m$rho <- one("COV_21"); y <- get("oftint")
    m$b1 <- matrix(get("anyint"), 9, 3)
    m$b2 <- if (model == "MZ") cbind(y, y - get("gap1"), y - get("gap1") - get("gap2")) else cbind(Inf, y, y - get("gap1"))
    m$a1 <- cbind(get("anyslope"), 0, get("som0")); m$a2 <- cbind(0, get("oftslope"), get("som1"))
    if (model != "HS") { m$a1 <- m$a1[, 1:2]; m$a2 <- m$a2[, 1:2] }
  }
  m$d <- ncol(m$a2); if (is.null(m$a1)) m$a1 <- 0 * m$a2
  stopifnot(is.finite(m$a1), is.finite(m$a2), is.finite(m$w), !is.na(m$b1), m$b1 > -Inf, is.finite(m$b2[, 2:3]), abs(m$rho) < 1,
            m$b2[, 1] >= m$b2[, 2], m$b2[, 2] >= m$b2[, 3], m$w[, 1] >= 0, m$w[, 2] == 0, m$w[, 3] <= 0)   # the lemma needs this order
  m
}

# The central 99%: q(z) <= the 99% point of chi-square, with as many degrees of freedom as the model has traits, styles and
# factors together. q is z1^2 + ... after allowing for the correlation of z1 and z2: an interval, an ellipse, or its counterpart.
radius2 <- function(m) qchisq(0.99, df = m$d)

# The same quantities for one person, in plain R. They do not use the C++ file, and are used to confirm a FAIL and in the tests.
tails <- function(m, z) plogis(m$b1 + drop(m$a1 %*% z)) * plogis(m$b2 + drop(m$a2 %*% z) + m$w * (if (m$s > 0) exp(m$s * z[2]) else 0))
score_chances <- function(C) { p <- 1; for (i in 1:9) { q <- -diff(c(1, C[i, ], 0)); p <- rowSums(sapply(0:3, function(k) c(rep(0, k), p * q[k + 1], rep(0, 3 - k)))) }; p }
rate <- function(m, z, rule) {
  p <- score_chances(tails(m, z)); s <- 0:27
  if (!rule$confirmed) return(sum(outer(p, p)[outer(s, s, "-") >= rule$drop]))
  at_most <- c(cumsum(p), 1)[pmax(0, floor(outer(s, s, "+") / 2 - rule$drop)) + 1]   # P(S <= (B1 + B2) / 2 - drop) for each pair of baselines
  sum((outer(p, p) * at_most^2)[outer(s, s, "+") >= 2 * rule$drop])
}

# A bound on the rounding error of a box bound, and of q. u is the largest relative error of one addition or multiplication.
# 1. The number inside L is a sum. M is the largest sum of the absolute values of its terms, with every trait within +-r (r: the
#    enlarged radius, where the cover starts). Its error is below 20 u M. For intercepts and trait terms, counting roundings is
#    enough (at most 7). For the style term w exp(s z_2) it is not: an error in s z_2 grows with its size. The term is off by at
#    most (2 s r + 8 + 3) u of itself: s and s * z_2; exp, 4 units in the last place = 8 u; one product and two additions. In these
#    eleven models s r is at most 1.7 (and M at most 62), so this is below 15 u. Other item values would need a new check of s r.
# 2. L has slope at most 1/4, and computing L itself (exp, 1 + ., 1 / .) adds less than 7 u: C = L or L * L is off by at most
#    e = 2 (5 M + 7) u + u.
# 3. A rule uses at most 4 questionnaires x 9 items = 36 answers. The rate is an average of a 0-or-1 variable, so moving the three
#    C of one answer by e each moves it by at most 3 e; the subtractions that turn C into four chances add at most 4 u.
# 4. What follows (convolution, cumulative sums, the final sum) only multiplies and adds chances. Each term passes through
#    fewer than 400 roundings, and the terms add up to at most 1: error below 400 u. The factor 1.1 covers products of errors.
# 5. q = N / D + z3^2 + z4^2, with N = z1^2 - 2 rho z1 z2 + z2^2 and D = 1 - rho^2 <= 1. In a box of the cover every |z| is at most r,
#    so the absolute terms of N add up to at most 4 r^2, and z3^2 + z4^2, bounded separately, to at most 2 r^2. With rho off by at
#    most 2 u of itself, N is off by at most 6 u * 4 r^2 = 24 u r^2 and D by at most 6 u. N / D is then off by at most
#    (24 + 24 + 4) u r^2 / D^2 (from N, from D, from the division), and the last additions and squares add at most (8 + 6) u r^2 / D^2:
#    66 u r^2 / D^2 in all. The function uses 160 u r2 / D^2; the rest covers products of errors and r^2 against r2. Rounding the
#    point rho * c on a side of the box changes q only by a product of errors, since q is smallest there.
MARGIN <- 1e-9
rounding_error <- function(m) {
  u <- 2^-53; r <- sqrt(radius2(m)) * (1 + MARGIN); part <- function(a, b, w) max(rowSums(abs(a)) * r + apply(abs(b), 1, function(x) max(x[is.finite(x)], 0)) + apply(abs(w), 1, max) * exp(m$s * r))
  M <- max(part(m$a1, m$b1, 0 * m$w), part(m$a2, m$b2, m$w)); e <- 2 * (5 * M + 7) * u + u
  c(bound = 1.1 * (36 * (3 * e + 4 * u) + 400 * u), q = 40 * u * 4 * radius2(m) / (1 - m$rho^2)^2)
}

check_limit <- function(m, rule, limit_pct, max_boxes = 5e9, people = matrix(0, 0, m$d)) {
  stopifnot(rounding_error(m) < MARGIN / 10)
  time <- system.time(r <- cover(m, rule$drop, rule$confirmed, limit_pct / 100, radius2(m), max_boxes, people))
  c(r, seconds = time[["elapsed"]])
}

main <- function(models) {
  all <- length(models) == 0; if (all) models <- PRINTED$model
  stopifnot(models %in% PRINTED$model); out <- NULL
  for (model in models) for (rule in names(RULES)) {
    m <- read_model(model); limit <- PRINTED[PRINTED$model == model, rule]; r <- check_limit(m, RULES[[rule]], limit)
    row <- data.frame(model, rule, printed_limit_pct = limit, verdict = r$verdict, boxes = r$boxes,
                      largest_box_bound_pct = ceiling(1e8 * r$largest_bound) / 1e6,   # rounded up
                      highest_rate_seen_pct = floor(1e8 * r$highest) / 1e6, seconds = round(r$seconds, 1))
    cat(sprintf("%-2s %-10s limit %5s%%  %-10s highest rate seen %.4f%%, %.0f boxes, %.1f s\n", model, rule, limit, r$verdict, 100 * r$highest, r$boxes, r$seconds))
    if (r$verdict == "FAIL") cat("  person", format(r$person, digits = 6), "has rate", 100 * rate(m, r$person, RULES[[rule]]), "% (plain R)\n")
    out <- rbind(out, row); if (all) write.csv(out, "out/check_limits.csv", row.names = FALSE)
  }
  cat(sum(out$verdict == "PASS"), "of", nrow(out), "limits verified\n")
}
if (sys.nframe() == 0) main(commandArgs(trailingOnly = TRUE))
