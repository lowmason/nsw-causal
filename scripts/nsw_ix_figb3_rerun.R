# Rerun of Imbens and Xu's Figure B3 sensitivity analysis (tutorial chapter 2), post-G5, exploratory.
#
# Reads Imbens and Xu's data, NOT this project's raw files:
#   tutorial/data/lalonde.RData from https://github.com/xuyiqing/lalonde
#   (repository head c179a80e397178185983c272e1c1105d7ca53bf3, read 2026-12-07;
#   SHA-256 of the file used: 253b6f3c6d5e230b9a8a6f5568f3d0d6592fc6a3af0b837f15d54689dd9ccba8).
# Repeats the steps of `sens_ana` in their tutorial/functions.R and the call in
# tutorial/02-LDW.Rmd, lines 439-455: a GRF probability forest (seed 1234, 4000 trees) on the
# ten covariates, keep 0.1 < score < 0.9, least squares of re78 on treat and the covariates, and
# sensemakr with benchmark re75 at kd = 1:3 (CPS) and kd = 1 (PSID).
# Run with R 4.6.1, grf 2.6.1, sensemakr 0.1.6 (their versions are not recorded).
#
# Usage: Rscript --vanilla scripts/nsw_ix_figb3_rerun.R <path to lalonde.RData> [<out dir>]
# Prints the sensemakr tables. With <out dir>, also writes the kept samples as CSV
# (<out dir>/ldw_cps_sens.csv, ldw_psid_sens.csv), which the check of src/nsw_causal/ovb.py
# against sensemakr read. The results are reported in reports/nsw/REPORT.md, section
# "Omitted-variable bias beside Figure B3".

suppressPackageStartupMessages({library(grf); library(sensemakr)})
args <- commandArgs(trailingOnly = TRUE)
load(args[1])
out_dir <- if (length(args) > 1) args[2] else NULL
covar <- c("age", "education", "black", "hispanic", "married", "nodegree", "re74", "re75", "u74", "u75")
run <- function(data, name, kd) {
  pf <- probability_forest(X = data[, covar], Y = as.factor(data[, "treat"]), seed = 1234, num.trees = 4000)
  d <- subset(data, pf$predictions[, 2] > 0.1 & pf$predictions[, 2] < 0.9)
  if (!is.null(out_dir)) write.csv(d[, c("re78", "treat", covar)], file.path(out_dir, paste0(name, "_sens.csv")), row.names = FALSE)
  mod <- lm(as.formula(paste("re78 ~ treat +", paste(covar, collapse = "+"))), data = d)
  s <- sensemakr(model = mod, treatment = "treat", benchmark_covariates = "re75", kd = kd, sensitivity.of = "t-value")
  cat("==", name, "n =", nrow(d), "treated =", sum(d$treat), "\n")
  print(s$sensitivity_stats, digits = 7)
  print(s$bounds, digits = 7)
}
run(ldw_cps, "ldw_cps", 1:3)
run(ldw_psid, "ldw_psid", 1)
cat(as.character(packageVersion("grf")), as.character(packageVersion("sensemakr")), R.version.string, "\n")
