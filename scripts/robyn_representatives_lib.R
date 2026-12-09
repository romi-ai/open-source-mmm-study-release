# S7 (docs/oss_laptop_v1/decisions.md D49): the checks and the identification of the cluster
# representatives used by scripts/robyn_representatives.R, as functions without Robyn so that
# tests/oss/test_s7.py can test them. Each copies the corresponding lines of the frozen adapter
# (osstudy/engines/robyn.R, unchanged) and returns what it found instead of stopping the script:
# a representative that fails a check is recorded as failed and excluded, not fatal to the refit.

# The frozen adapter's relative deviation of a rebuilt training series from Robyn's own:
# max |a - b| / max(1e-12, mean |b|)   (robyn.R, the media series and the prophet checks)
series_dev <- function(rebuilt, robyn) {
  max(abs(rebuilt - robyn)) / max(1e-12, mean(abs(robyn)))
}

# Check 1 (tolerance 1e-8) and check 2 (tolerance 1e-4): a rebuilt training series against Robyn's.
check_series <- function(rebuilt, robyn, tol) {
  d <- series_dev(rebuilt, robyn)
  list(pass = is.finite(d) && d <= tol, dev = d, tol = tol)
}

# Check 3 (tolerance REL_TOL = 1e-6 of the mean training KPI): the rebuilt fitted values and every
# term over the training weeks against Robyn's depVarHat and decomposition (xDecompVec columns).
# `terms` is a named list of rebuilt training-week series; `xdv` a data frame with depVarHat and a
# column per term name.
check_reconstruction <- function(fitted, terms, xdv, scale, tol) {
  missing <- setdiff(names(terms), names(xdv))
  if (length(missing)) {
    return(list(pass = FALSE, fit_dev = NA_real_, worst_term = missing[1], worst_dev = NA_real_, tol = tol,
                error = paste0("xDecompVec has no column ", missing[1])))
  }
  fit_dev <- max(abs(fitted - xdv$depVarHat)) / scale
  term_dev <- sapply(names(terms), function(v) max(abs(terms[[v]] - xdv[[v]])) / scale)
  ok <- is.finite(fit_dev) && fit_dev <= tol && all(is.finite(term_dev)) && all(term_dev <= tol)
  list(pass = ok, fit_dev = fit_dev, worst_term = names(term_dev)[which.max(term_dev)], worst_dev = max(term_dev),
       tol = tol, error = NULL)
}

# The cluster representatives (top_sol) of resultHypParam, in their order there, and the model the
# frozen rule selects: Robyn's own selectID when its clustering sets one; otherwise the
# representative with the lowest NRMSE (the validation NRMSE under ts_validation).
identify_representatives <- function(rhp, select_id, ts_validation) {
  top <- rhp[!is.na(rhp$top_sol) & rhp$top_sol == TRUE, ]
  sel <- select_id
  rule <- "selectID"
  if (is.null(sel) || length(sel) != 1 || is.na(sel) || sel == "") {
    if (nrow(top) == 0) stop("Robyn returned no cluster top solutions")
    err <- if (ts_validation && "nrmse_val" %in% names(top)) top$nrmse_val else top$nrmse
    sel <- as.character(top$solID[which.min(err)])
    rule <- "top_sol with the lowest NRMSE"
  }
  reps <- as.character(top$solID)
  list(representatives = reps, selected = as.character(sel), selection_rule = rule,
       selected_is_representative = as.character(sel) %in% reps)
}
