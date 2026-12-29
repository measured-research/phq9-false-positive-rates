# Our answer formulas (mirt_models.R) against published code, run as its authors wrote it. Output: out/reference_formulas.csv
# Authors' files, not redistributed here, go in data/reference/: MHurdle.R and MZIGRM.R (osf.io/frjm6, Magnus and Liu 2022), cppMultOrd.cpp (CRAN MultOrdRS 0.1-4, Schauberger), zirt/ (R package zirt 0.1.0, commit 9047672).
source("code/mirt_models.R"); T <- TRUE; F <- FALSE; set.seed(20261228); N <- 400; R <- "data/reference/"; out <- NULL
note <- function(models, code, part, d, planted) { out <<- rbind(out, data.frame(models = models, published_code = code, compared = part, probabilities = length(d), largest_difference = max(abs(d)), largest_difference_wrong_formula = max(abs(planted)))) }
Th <- cbind(runif(N, -4, 4), runif(N, -4, 4), rnorm(N), rnorm(N)); r <- function(lo, hi) runif(9, lo, hi)
# the trace-line functions of the authors' script, and nothing else of it
authors <- function(file, cats) { e <- new.env(); for (x in parse(paste0(R, file))) if (is.call(x) && identical(x[[1]], as.name("<-")) && grepl("^trace.line", as.character(x[[2]])[1])) eval(x, e); m <- matrix(0, 9, N); e$nitems <- e$nitemsgrm <- 9; e$ncatgrm <- cats; e$itemtraceGRM <- rep(list(m), cats); e$itemtrace2PL <- rep(list(m), 2); e$itemtrace <- rep(list(m), 5); e }
az <- r(.8, 4); bz <- r(-2, 2); a <- r(.8, 4); b1 <- r(-2, 1); g1 <- r(.3, 2); g2 <- r(.3, 2); C <- cbind
diffs <- function(q, f) unlist(lapply(1:9, function(j) f(j) - sapply(1:4, function(k) q[[k]][j, ])))
q <- authors("MHurdle.R", 3)$trace.line.pts(C(a), C(b1, b1 + g1), C(az), C(bz), Th[, 1:2])
ours <- function(j, s = 1) P_hurdle(c(az[j], -az[j] * bz[j], a[j], -a[j] * b1[j], s * a[j] * g1[j], 0, 0), Th[, 1:2], 4)
note("H", "MHurdle.R, osf.io/frjm6", "item probabilities", diffs(q, ours), diffs(q, function(j) ours(j, 1.05)))
q <- authors("MZIGRM.R", 4)$trace.line.pts(C(a), C(b1, b1 + g1, b1 + g1 + g2), C(az), C(bz), Th[, 1:2])
ours <- function(j, s = 1) P_zi2(c(az[j], -az[j] * bz[j], a[j], -a[j] * b1[j], s * a[j] * g1[j], a[j] * g2[j]), Th[, 1:2], 4)
note("MZ", "MZIGRM.R, osf.io/frjm6", "item probabilities", diffs(q, ours), diffs(q, function(j) ours(j, 1.05)))
ZI <- new.env(); for (f in list.files(paste0(R, "zirt"), full.names = TRUE)) sys.source(f, ZI)
q <- lapply(1:9, function(j) ZI$p_hurdle(Th[, 1], Th[, 2], az[j], bz[j], a[j], c(b1[j], b1[j] + g1[j]))); ours <- function(j, s = 1) P_hurdle(c(az[j], -az[j] * bz[j], a[j], -a[j] * b1[j], s * a[j] * g1[j], 0, 0), Th[, 1:2], 4)
flat <- function(s) unlist(lapply(1:9, function(j) ours(j, s) - if (nrow(q[[j]]) == N) q[[j]] else t(q[[j]]))); note("H, HZ", "zirt 0.1.0", "item probabilities", flat(1), flat(1.05))
# scaled thresholds: MultOrdRS likelihood with one node at 0 and one person: exp(-value) is the probability of one answer
src <- grep("plugins(openmp)", readLines(paste0(R, "cppMultOrd.cpp")), fixed = TRUE, invert = TRUE, value = TRUE); i <- grep("^double loglikMO_cumul2", src); tmp <- tempfile(fileext = ".cpp"); writeLines(append(src, "// [[Rcpp::export]]", i - 1), tmp); m <- new.env(); Sys.setenv(PKG_LIBS = "-framework Accelerate"); Rcpp::sourceCpp(tmp, env = m)
pack <- function(mid, lo, hi, trait, log_e) sapply(0:3, function(y) exp(-m$loglikMO_cumul2(c(mid, log(lo), log(hi), trait, log_e, 1, 0, 1), as.numeric(y <= 0:2), matrix(1), 1, 3, 1, 1, 8, 1, 1, 3, 0, 3, matrix(1), 0, 1, 1, 0)))
th <- cbind(Th[, 1], runif(N, -2.5, 2.5), Th[, 3:4]); it <- sample(9, N, TRUE); so <- rnorm(9); co <- rnorm(9); int <- r(-4, 2)
one <- function(fun, middle, s = 1, extra = FALSE) t(sapply(1:N, function(i) { j <- it[i]; e <- th[i, 2] / 2; x <- th[i, , drop = FALSE]; if (!extra) x <- x[, 1:2, drop = FALSE]; p <- c(a[j], int[j], s * g1[j], g2[j], if (extra) c(so[j], co[j]) else if (!identical(fun, P_center)) c(0, 0)); tr <- a[j] * th[i, 1] + if (extra) so[j] * th[i, 3] + co[j] * th[i, 4] else 0; fun(p, x, 4) - pack(-middle(j), g1[j], g2[j], -tr, e) }))
fixed <- function(j) int[j] - g1[j]      # one position per item, the same for every person: the middle threshold
note("RS", "MultOrdRS 0.1-4", "item probabilities, fixed point included", one(P_middle, fixed), one(P_middle, fixed, 1.05))
note("RT, RB", "MultOrdRS 0.1-4", "same, trait replaced by trait + content factors", one(P_middle, fixed, 1, TRUE), one(P_middle, fixed, 1.05, TRUE))
note("RS", "MultOrdRS 0.1-4", "wrong formula: lowest threshold fixed", one(P_middle, fixed), one(P_scaled, fixed))
out$agrees <- out$largest_difference < 1e-6; out$wrong_formula_caught <- out$largest_difference_wrong_formula > 1e-3
write.csv(out, "out/reference_formulas.csv", row.names = FALSE); print(out); if (!all(out$agrees, out$wrong_formula_caught)) quit(status = 1)
