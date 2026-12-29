# Table S1 of the paper: characteristics of the 41,714 adults with nine answers. Needs step 1 (prepare_data.R). Writes out/sample_characteristics.csv
rd <- function(f) if (requireNamespace("haven", quietly = TRUE)) as.data.frame(haven::read_xpt(f)) else foreign::read.xport(f)
d <- readRDS("data/phq9_nhanes_cc.rds"); w <- d$WTMEC2YR
lang <- unlist(lapply(c("D", "E", "F", "G", "H", "I", "J"), function(s) { m <- rd(sprintf("data/DEMO_%s.xpt", s)); setNames(m$MIALANG, m$SEQN) })); l <- unname(lang[as.character(d$SEQN)])
yr <- c(D = "2005-06", E = "2007-08", F = "2009-10", G = "2011-12", H = "2013-14", I = "2015-16", J = "2017-18", L = "2021-23")
v <- list("Age, years" = cut(d$RIDAGEYR, c(17, 39, 59, Inf), c("18 to 39", "40 to 59", "60 or older")), "Sex" = factor(d$RIAGENDR, 1:2, c("Male", "Female")),
  "Race and Hispanic origin" = factor(d$RIDRETH1, c(3, 4, 1, 2, 5), c("Non-Hispanic White", "Non-Hispanic Black", "Mexican American", "Other Hispanic", "Other or multiracial")), "Survey cycle" = factor(yr[d$cycle], yr),
  "Interview language" = factor(ifelse(d$cycle == "L", "Not recorded (2021-23)", c("English", "Spanish")[l]), c("English", "Spanish", "Not recorded (2021-23)")))
o <- do.call(rbind, lapply(names(v), function(k) data.frame(characteristic = k, level = levels(v[[k]]), n = as.vector(table(v[[k]])), pct = sprintf("%.1f", 100 * as.vector(table(v[[k]])) / nrow(d)), weighted_pct = sprintf("%.1f", 100 * as.vector(tapply(w, v[[k]], sum)) / sum(w)))))
stopifnot(all(tapply(o$n, o$characteristic, sum) == nrow(d))); print(o); write.csv(o, "out/sample_characteristics.csv", row.names = FALSE)
