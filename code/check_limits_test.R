# Tests of check_limits.R: Rscript code/check_limits_test.R. License: MIT, Copyright (c) 2026 Ming-Chih Kao.
# Every test is also run on a planted error, which it must catch. Test 1 needs the R package mirt and code/mirt_models.R.
source("code/check_limits.R"); set.seed(1); MODELS <- PRINTED$model; bad <- 0
say <- function(ok, ...) { cat(if (ok) "ok    " else "WRONG ", ..., "\n", sep = ""); if (!ok) bad <<- bad + 1 }
each <- function(f) vapply(MODELS, f, 0)
files <- c("code/mirt_models.R", paste0("out/mirt_items_", MODELS, ".csv"), paste0("out/multi_limits_PHQ-9_", MODELS, ".csv"))
if (any(!file.exists(files))) stop("missing file(s), needed by these tests: ", paste(files[!file.exists(files)], collapse = ", "), call. = FALSE)

# The population, straight from the item files: number of traits, styles and factors (Table S2), and mirt's own variances and
# covariance. Nothing here uses read_model or the checker's correlation. A z of the checker is mirt's trait divided by its SD.
TRAITS <- c(A = 1, F2 = 2, TL = 2, BF = 3, RS = 2, RT = 3, RB = 4, H = 2, HZ = 2, HS = 3, MZ = 2)
sigma <- function(x) { i <- read.csv(paste0("out/mirt_items_", x, ".csv")); S <- diag(TRAITS[[x]]); v <- function(n) i$value[i$item == "GROUP" & i$name == n]
  if (length(v("COV_21"))) S[1, 2] <- S[2, 1] <- v("COV_21"); if (length(v("COV_22"))) S[2, 2] <- v("COV_22"); S }
CORRELATED <- setdiff(MODELS, c("A", "TL", "BF"))
population <- function(x, n) { S <- sigma(x); z <- matrix(rnorm(n * TRAITS[[x]]), n) %*% chol(S); sweep(z, 2, sqrt(diag(S)), "/") }
q <- function(x, z) { S <- sigma(x); mahalanobis(sweep(z, 2, sqrt(diag(S)), "*"), rep(0, nrow(S)), S) }
R2 <- qchisq(.99, TRAITS)[match(MODELS, names(TRAITS))]; names(R2) <- MODELS
# people inside the region, half of them on its edge
inside <- function(x, n) { z <- population(x, n); z * sqrt(R2[[x]] / q(x, z)) * ifelse(runif(n) < .5, 1 - 1e-12, runif(n)^(1 / TRAITS[[x]])) }

# 1. The answer chances are those of mirt, at 200 people per model, from the same item files.
suppressMessages(library(mirt)); ours <- new.env(); sys.source("code/mirt_models.R", ours)
with_mirt <- function(model, z) {                      # chances of the answers 0 to 3: people x 4 x items
  x <- read.csv(paste0("out/mirt_items_", model, ".csv")); x <- x[x$group == x$group[1], ]; ids <- sprintf("DPQ0%d0", 1:9)
  value <- function(i, n) { v <- x$value[x$item == ids[i] & x$name == n]; if (length(v)) v else 0 }
  if (model %in% c("A", "F2", "TL", "BF")) {           # mirt's own graded items in a three-factor model, our values put in
    X <- as.data.frame(matrix(rep(0:3, length.out = 9 * 400), 400)); X[] <- lapply(X, sample)
    shape <- mirt.model("F1 = 1-9\nF2 = 1-9\nF3 = 1-9"); s <- mirt(X, shape, itemtype = "graded", pars = "values")
    for (i in 1:9) for (n in c("a1", "a2", "a3", "d1", "d2", "d3")) s$value[s$item == names(X)[i] & s$name == n] <- value(i, n)
    fit <- mirt(X, shape, itemtype = "graded", pars = s, TOL = NaN, verbose = FALSE, quadpts = 5)
    z3 <- cbind(z, matrix(0, nrow(z), 3))[, 1:3]
    return(sapply(1:9, function(i) probtrace(extract.item(fit, i), z3), simplify = "array"))
  }
  it <- ours$ITEMS[[ours$SPEC[[if (model == "HZ") "H" else model]][[1]]]]; P <- it@P; names <- names(it@par)
  if (model %in% c("RS", "RT", "RB")) z[, 2] <- z[, 2] * sqrt(x$value[x$name == "COV_22"])   # style in mirt's scale
  sapply(1:9, function(i) P(vapply(names, function(n) value(i, n), 0), z, 4), simplify = "array")
}
difference <- function(model, m, z, reference) max(sapply(seq_len(nrow(z)), function(n) { C <- cbind(1, tails(m, z[n, ]), 0); max(abs(C[, 1:4] - C[, 2:5] - t(reference[n, , ]))) }))
gap <- wrong <- each(function(x) 0)
for (x in MODELS) { m <- read_model(x); z <- population(x, 200); r <- with_mirt(x, z); gap[x] <- difference(x, m, z, r)
  m$b2[8, 2] <- m$b2[8, 2] + .01; wrong[x] <- difference(x, m, z, r) }
say(max(gap) < 1e-9, "1. answer chances agree with mirt in all models; largest difference ", signif(max(gap), 2))
say(min(wrong) > 1e-5, "   planted: one intercept of item 8 moved by 0.01 is seen in every model; smallest difference ", signif(min(wrong), 2))

# 2. Region: the checker's q is the squared Mahalanobis distance under mirt's covariance, its radius is the 99% point, and 99% of
# the population is inside. Planted: correlation 0.5 for F2, sign of the correlation exchanged elsewhere; one trait too few.
point_q <- function(m, z) apply(z, 1, function(v) one_box(m, v, v, 5, FALSE)[2])
off <- function(x, rho = NULL) { m <- read_model(x); if (!is.null(rho)) m$rho <- rho; z <- population(x, 500); max(abs(point_q(m, z) - q(x, z))) }
wrong_rho <- function(x) if (x == "F2") .5 else -read_model(x)$rho
o <- each(off); w <- vapply(CORRELATED, function(x) off(x, wrong_rho(x)), 0)
say(max(o) < 1e-9, "2. q agrees with the covariance in the item files; largest difference ", signif(max(o), 2))
say(min(w) > .1, "   planted: wrong correlation (F2: 0.5) is seen in each of ", length(w), " models; F2 differs by ", signif(w[["F2"]], 2), ", smallest ", signif(min(w), 2))
say(all(abs(each(function(x) radius2(read_model(x))) - R2) < 1e-9) && abs(R2[["F2"]] + 2 * log(.01)) < 1e-10, "   radius: 99% point for the number of traits in Table S2; for two traits equal to -2 log(0.01)")
share <- each(function(x) mean(q(x, population(x, 4e5)) <= radius2(read_model(x))))
few <- each(function(x) if (TRAITS[[x]] == 1) 0 else mean(q(x, population(x, 4e5)) <= qchisq(.99, TRAITS[[x]] - 1)))
say(all(abs(share - .99) < .001), "   share of people in the region: ", paste(round(range(share), 4), collapse = " to ")); say(all(few < .985), "   planted: radius for one trait too few: at most ", round(max(few), 4))

# 3. Rules, written out here and not taken from RULES. b, f: first and second score. b1, b2: baselines; f1, f2: follow-ups.
two <- expand.grid(b = 0:27, f = 0:27); four <- expand.grid(b1 = 0:27, b2 = 0:27, f1 = 0:27, f2 = 0:27)
MET <- list(drop5 = two$b - two$f >= 5, drop8 = two$b - two$f >= 8, drop10 = two$b - two$f >= 10,
            confirmed5 = (four$b1 + four$b2) / 2 - four$f1 >= 5 & (four$b1 + four$b2) / 2 - four$f2 >= 5)
direct <- function(p, r) if (r == "confirmed5") sum((p[four$b1 + 1] * p[four$b2 + 1] * p[four$f1 + 1] * p[four$f2 + 1])[MET[[r]]]) else sum((p[two$b + 1] * p[two$f + 1])[MET[[r]]])
PEOPLE <- lapply(setNames(MODELS, MODELS), function(x) { m <- read_model(x); lapply(1:5, function(n) { z <- inside(x, 1)[1, ]; p <- score_chances(tails(m, z)); list(m = m, z = z, truth = sapply(names(MET), function(r) direct(p, r))) }) })
rule_error <- function(r, rule = RULES[[r]], box = one_box) max(sapply(PEOPLE, function(g) max(sapply(g, function(a) max(abs(c(box(a$m, a$z, a$z, rule$drop, rule$confirmed)[1], if (identical(box, one_box)) rate(a$m, a$z, rule)) - a$truth[[r]]))))))
stopifnot(identical(names(RULES), names(MET)))
e <- sapply(names(MET), rule_error); say(max(e) < 1e-12, "3. all four rules agree with a direct sum over all score combinations; largest difference ", signif(max(e), 2))
e <- sapply(names(MET), function(r) rule_error(r, modifyList(RULES[[r]], list(drop = RULES[[r]]$drop + 1)))); say(min(e) > .001, "   planted: one point too many (6 for 5, 9 for 8, 11 for 10) is seen in every rule; differences ", paste(signif(100 * e, 2), collapse = ", "), " points")
text <- readLines("code/check_limits.cpp"); k <- grep("x += two * f * f;", text, fixed = TRUE); stopifnot(length(k) == 1)
text[k] <- "    x += two * f;"; one_follow_up <- new.env(); Rcpp::sourceCpp(code = paste(text, collapse = "\n"), env = one_follow_up)
e <- rule_error("confirmed5", box = one_follow_up$one_box); say(e > .001, "   planted: one follow-up instead of two in the C++ file; difference ", signif(100 * e, 2), " points")

# 4. Box bounds: random boxes of all sizes, three random people in each. No person may have a rate above the bound
# or a q below the box's smallest. A box shrunk to one person gives the rate found in plain R.
boxes <- function(x, plant = FALSE) { m <- read_model(x); out <- c(0, 0); wrong <- m; if (plant) wrong$w[, c(1, 3)] <- m$w[, c(3, 1)]
  if (plant && m$s == 0) wrong$a2 <- abs(m$a2) * .8
  for (n in 1:300) { rule <- RULES[[sample(4, 1)]]; a <- population(x, 1)[1, ]; h <- 10^runif(m$d, -4, .5) / 2
    b <- one_box(wrong, a - h, a + h, rule$drop, rule$confirmed)
    for (i in 1:3) { z <- a + h * runif(m$d, -1, 1); if (rate(m, z, rule) > b[1] + 1e-12 || q(x, t(z)) < b[2] - 1e-9) out[1] <- out[1] + 1 }
    out[2] <- max(out[2], abs(one_box(wrong, a, a, rule$drop, rule$confirmed)[1] - rate(m, a, rule))) }
  out }
b <- sapply(MODELS, boxes); p <- sapply(MODELS, boxes, plant = TRUE)
say(all(b[1, ] == 0) && max(b[2, ]) < 1e-12, "4. 9,900 people in 3,300 boxes: none above a bound; C++ and plain R differ by at most ", signif(max(b[2, ]), 2))
say(all(p[1, ] > 0), "   planted: style signs exchanged, or slopes 20% too small: people above a bound in every model, at least ", min(p[1, ]))
# The smallest q of a box is reached, not only a lower bound (two correlated traits; compared with a fine grid).
reach <- replicate(200, { m <- read_model("H"); a <- runif(2, -3, 3); h <- runif(2, 0, 2); g <- as.matrix(expand.grid(seq(-1, 1, .02), seq(-1, 1, .02)))
  min(q("H", t(a + h * t(g)))) - one_box(m, a - h, a + h, 5, FALSE)[2] })
say(min(reach) > -1e-9 && max(reach) < .01, "   smallest q of a box against a grid: differences ", signif(min(reach), 2), " to ", signif(max(reach), 2))

# 5. Verdicts and cover, 10-point drop, all models. PASS at the printed limit, with 300 random people from the region all in
# accepted boxes. FAIL at a limit 0.1% (of itself) below the highest rate seen; the person is checked in plain R. NO VERDICT with 100 boxes.
# Planted hole: the radius for one trait too few (one trait: the central 95%).
tab <- NULL
for (x in MODELS) { m <- read_model(x); rule <- RULES$drop10; L <- PRINTED[PRINTED$model == x, "drop10"]; z <- inside(x, 300); missed <- function(r) sum(r$held == 0)
  a <- check_limit(m, rule, L, people = z); f <- check_limit(m, rule, 99.9 * a$highest); n <- check_limit(m, rule, L, max_boxes = 100)
  hole <- cover(m, 10, FALSE, L / 100, if (m$d == 1) qchisq(.95, 1) else qchisq(.99, m$d - 1), 5e9, z)
  tab <- rbind(tab, data.frame(model = x, at_limit = a$verdict, below = f$verdict, person_ok = direct(score_chances(tails(m, f$person)), "drop10") > .999 * a$highest && q(x, t(f$person)) <= R2[[x]],
    few_boxes = n$verdict, missed = missed(a), missed_radius = missed(hole))) }
print(tab, row.names = FALSE)
say(all(tab$at_limit == "PASS"), "5. PASS at the printed limit"); say(all(tab$below == "FAIL" & tab$person_ok), "   FAIL below the highest rate, person confirmed by the direct sum")
say(all(tab$few_boxes == "NO VERDICT"), "   NO VERDICT with 100 boxes"); say(all(tab$missed == 0), "   every random person was in an accepted box")
say(all(tab$missed_radius > 0), "   planted: radius too small, people missed in every model")
# A tiny box around a person in the region must not count as outside. Planted: the wrong correlations of test 2. For F2 the full
# check is run too, with the ends of the ellipse among the people: at correlation 0.5 it still says PASS, but it misses people.
dropped <- function(x, m, z) sum(apply(z, 1, function(v) one_box(m, v - 1e-6, v + 1e-6, 5, FALSE)[2]) > radius2(m))
z <- lapply(setNames(MODELS, MODELS), inside, 300); right <- each(function(x) dropped(x, read_model(x), z[[x]]))
wrong <- vapply(CORRELATED, function(x) dropped(x, modifyList(read_model(x), list(rho = wrong_rho(x))), z[[x]]), 0)
say(all(right == 0), "   no random person's own small box is dropped, in any model"); say(all(wrong > 0), "   planted: wrong correlation, people dropped in every model that has one: ", paste(CORRELATED, wrong, collapse = ", "), " of 300")
m <- read_model("F2"); ends <- rbind(z$F2, c(1, 1), c(-1, -1), c(1, -1), c(-1, 1)); ends <- rbind(z$F2, ends[301:304, ] * sqrt(R2[["F2"]] / q("F2", ends[301:304, ])) * (1 - 1e-12))
a <- check_limit(m, RULES$drop10, .67, people = ends); b <- check_limit(modifyList(m, list(rho = .5)), RULES$drop10, .67, people = ends)
say(a$verdict == "PASS" && all(a$held == 1), "   F2 with the ends of the ellipse: everyone covered"); say(any(b$held == 0), "   planted: F2 with correlation 0.5: verdict ", b$verdict, ", but ", sum(b$held == 0), " of 304 people missed")
# FAIL for all four rules: a limit 0.1% (of itself) below the highest rate seen among the first million boxes.
fails <- sapply(MODELS, function(x) sapply(names(RULES), function(r) { m <- read_model(x); rule <- RULES[[r]]
  h <- check_limit(m, rule, PRINTED[PRINTED$model == x, r], max_boxes = 1e6)$highest; f <- check_limit(m, rule, 99.9 * h)
  f$verdict == "FAIL" && direct(score_chances(tails(m, f$person)), r) > .999 * h && q(x, t(f$person)) <= R2[[x]] }))
say(all(fails), "   FAIL in all 44 cases when the limit is set too low, each person confirmed by the direct sum: ", sum(fails))
# The confirmed drop covers everyone in the region, also below an expected score of 10.
low <- 0; ok <- sapply(setdiff(MODELS, "RB"), function(x) { m <- read_model(x); z <- inside(x, 300); low <<- low + sum(apply(z, 1, function(v) sum(tails(m, v))) < 10)
  a <- check_limit(m, RULES$confirmed5, PRINTED[PRINTED$model == x, "confirmed5"], people = z); a$verdict == "PASS" && all(a$held == 1) })
say(all(ok) && low > 100, "   confirmed drop: every random person covered in ten models (all but RB, for time), ", low, " of them with an expected score below 10")

# 6. Item values: the highest rate must equal the largest rate stored with the paper's results (8-point drop, within 0.002
# percentage point). The limit is set just above the stored rate, so that the million boxes close in on the highest rate.
# Planted: the slope of item 2 is 2% too large in the item file.
seen <- function(x, change = 1) { i <- read.csv(paste0("out/mirt_items_", x, ".csv")); k <- which(i$item == "DPQ020" & i$name %in% c("a1", "slope", "oftslope"))[1]; i$value[k] <- change * i$value[k]
  s <- read.csv(paste0("out/multi_limits_PHQ-9_", x, ".csv")); s <- s$value_pct[s$kind == "limit" & s$rule == "drop 8" & s$region == "central 99%"]
  100 * check_limit(read_model(x, i), RULES$drop8, s + .002, max_boxes = 1e6)$highest - s }
d <- each(seen); w <- each(function(x) seen(x, 1.02))
say(all(abs(d) < .002), "6. highest rates equal the stored ones; largest difference ", signif(max(abs(d)), 2), " point"); say(all(abs(w) > .002), "   planted: one slope 2% too large; smallest difference ", signif(min(abs(w)), 2), " point")

# 7. The rounding-error bound of check_limits.R is far below the margin; a planted slope of a million must stop the program.
e <- sapply(MODELS, function(x) rounding_error(read_model(x))); say(max(e) < 1e-10, "7. rounding error at most ", signif(max(e["bound", ]), 2), " for a box bound and ", signif(max(e["q", ]), 2), " for q; margin 1e-9")
m <- read_model("A"); m$a2[1, 1] <- 1e6; say(inherits(try(check_limit(m, RULES$drop10, .76), silent = TRUE), "try-error"), "   planted: a slope of a million is refused")
cat(if (bad) paste(bad, "TESTS WRONG") else "ALL TESTS AS EXPECTED", "\n"); quit(status = bad > 0)
