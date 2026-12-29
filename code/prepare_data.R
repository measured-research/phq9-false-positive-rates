# NHANES files in data/ -> data/nhanes.csv (nine answers, weight, stratum, sampling unit, cycle) and data/phq9_nhanes_cc.rds. Adults 18 and over with nine answers; 7 (refused) and 9 (don't know) count as missing. Run from the main folder.
I <- sprintf("DPQ0%d0", 1:9); rd <- function(f) if (requireNamespace("haven", quietly = TRUE)) as.data.frame(haven::read_xpt(f)) else foreign::read.xport(f)
all <- do.call(rbind, lapply(c("D", "E", "F", "G", "H", "I", "J", "L"), function(s) {
  m <- merge(rd(sprintf("data/DPQ_%s.xpt", s))[, c("SEQN", I)], rd(sprintf("data/DEMO_%s.xpt", s))[, c("SEQN", "RIDAGEYR", "RIAGENDR", "RIDRETH1", "WTMEC2YR", "SDMVPSU", "SDMVSTRA")], by = "SEQN"); m$cycle <- s; m }))
all <- all[all$RIDAGEYR >= 18, ]; X <- as.matrix(all[, I]); X[!(X %in% 0:3)] <- NA; X[!is.na(X)] <- round(X[!is.na(X)]); all[, I] <- X; cc <- all[rowSums(is.na(X)) == 0, ]; stopifnot(nrow(cc) == 41714)
saveRDS(cc, "data/phq9_nhanes_cc.rds"); write.csv(data.frame(cc[, I], w = cc$WTMEC2YR / 8, stratum = cc$SDMVSTRA, psu = cc$SDMVPSU, cycle = as.integer(factor(cc$cycle))), "data/nhanes.csv", row.names = FALSE); print(table(cc$cycle))
