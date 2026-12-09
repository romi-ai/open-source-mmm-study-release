# S7 (docs/oss_laptop_v1/decisions.md D49): Robyn's national model refitted at the frozen settings,
# with every cluster representative rebuilt, checked and exported, not only the selected one.
# Driven by scripts/robyn_representatives_check.py, which passes exactly the arguments the frozen
# adapter (osstudy/engines/robyn.py) passes to osstudy/engines/robyn.R:
#
#   Rscript robyn_representatives.R --input in.csv --output out.json --channels ch01,ch02 --context ctl01 \
#                   --prophet-vars trend,season --trials 5 --iterations 2000 --adstock geometric \
#                   --seed 1 --cores 14 [--response-grid 0.5,0.55,...] [--ts-validation] [--quick]
#
# The input, the Robyn run and the clustering are the frozen adapter's, copied verbatim (its
# lines 38 to 135, below). The frozen adapter is not edited. Then, for each cluster representative
# (top_sol of resultHypParam), the adapter's rebuild over all weeks: the exposure series scaled by
# the training window's cost per exposure, geometric adstock, Hill with the inflexion fixed at its
# training value, the ridge coefficients, prophet refitted on the training weeks; its three checks
# (scripts/robyn_representatives_lib.R); the train and test windows; and the allocation response.
# A representative that fails a check is recorded as failed, with the check and the deviation, and
# exported without outputs. The model the frozen rule selects is identified with both branches of
# the frozen rule (identify_representatives).
#
# Output (JSON): selection (the selected model, the rule's branch, the representatives),
# shared_checks (checks 1 and 2 per series), representatives (one entry per representative: solID,
# cluster, nrmse, decomp.rssd, status, failed_check, checks, and for a passing one train, test,
# response and diagnostics in the frozen adapter's format), pareto (every Pareto model's
# hyperparameters, NRMSE and DECOMP.RSSD, stored as data), mean_train_kpi, timings.

suppressPackageStartupMessages({
  library(Robyn)
  library(jsonlite)
  library(dplyr)
  library(prophet)
})
options(warn = 1)
t_start <- Sys.time()

# ------------------------------------------------------------------------------ arguments
args <- commandArgs(trailingOnly = TRUE)
opt <- list(trials = 5L, iterations = 2000L, adstock = "geometric", seed = 1L, cores = 1L,
            ts_validation = FALSE, quick = FALSE, context = "", prophet_vars = "", response_grid = "")
i <- 1
while (i <= length(args)) {
  a <- args[i]
  if (a %in% c("--ts-validation", "--quick")) {
    opt[[gsub("-", "_", sub("^--", "", a))]] <- TRUE
    i <- i + 1
  } else {
    if (i == length(args)) stop("argument ", a, " needs a value")
    key <- gsub("-", "_", sub("^--", "", a))
    val <- args[i + 1]
    opt[[key]] <- if (key %in% c("trials", "iterations", "seed", "cores")) as.integer(val) else val
    i <- i + 2
  }
}
for (k in c("input", "output", "channels")) if (is.null(opt[[k]])) stop("--", k, " is required")
if (opt$adstock != "geometric") stop("the study freezes geometric adstock")
split_arg <- function(x) if (nzchar(x)) strsplit(x, ",", fixed = TRUE)[[1]] else character(0)
CHANNELS <- split_arg(opt$channels)
CONTEXT <- split_arg(opt$context)
PROPHET_VARS <- split_arg(opt$prophet_vars)
if (length(setdiff(PROPHET_VARS, c("trend", "season")))) stop("prophet_vars may only name trend and season, got: ", opt$prophet_vars)
REL_TOL <- 1e-6   # reconstruction vs Robyn, relative to mean training KPI

# ------------------------------------------------------------------------------ data
full <- read.csv(opt$input, check.names = FALSE)
full$DATE <- as.Date(full$DATE)
full <- full[order(full$DATE), ]
is_train <- full$is_train == 1
if (!all(diff(as.integer(is_train)) <= 0)) stop("training rows must precede test rows")
spend_all <- paste0("s_", CHANNELS)
media_all <- paste0("m_", CHANNELS)
need <- c(spend_all, media_all, CONTEXT)
if (length(setdiff(need, names(full)))) stop("columns missing from input: ", paste(setdiff(need, names(full)), collapse = ", "))
if (anyNA(full[, need]) || anyNA(full$dep_var[is_train])) stop("input has missing values")
n_train <- sum(is_train)
n_full <- nrow(full)

# Robyn cannot fit a channel with no training spend; it is dropped (reported, contribution 0).
keep <- colSums(full[is_train, spend_all, drop = FALSE]) > 0
dropped <- CHANNELS[!keep]
channels <- CHANNELS[keep]
spends <- paste0("s_", channels)
# a channel whose media variable is its spend is passed as spend alone
same <- unname(sapply(channels, function(ch) isTRUE(all.equal(full[[paste0("s_", ch)]], full[[paste0("m_", ch)]]))))
vars <- ifelse(same, spends, paste0("m_", channels))
train <- full[is_train, c("DATE", "dep_var", unique(c(spends, vars)), CONTEXT)]

# ------------------------------------------------------------------------------ Robyn
hyperparameters <- list()
for (v in vars) {   # the envelope of Robyn's documented ranges; channel types are not known to the model
  hyperparameters[[paste0(v, "_alphas")]] <- c(0.5, 3)
  hyperparameters[[paste0(v, "_gammas")]] <- c(0.3, 1)
  hyperparameters[[paste0(v, "_thetas")]] <- c(0, 0.8)
}
if (opt$ts_validation) hyperparameters[["train_size"]] <- c(0.5, 0.8)

InputCollect <- robyn_inputs(
  dt_input = train, dt_holidays = Robyn::dt_prophet_holidays, date_var = "DATE",
  dep_var = "dep_var", dep_var_type = "revenue",
  prophet_vars = if (length(PROPHET_VARS)) PROPHET_VARS else NULL,
  prophet_signs = if (length(PROPHET_VARS)) rep("default", length(PROPHET_VARS)) else NULL,
  prophet_country = NULL,
  paid_media_spends = spends, paid_media_vars = vars, paid_media_signs = rep("positive", length(vars)),
  context_vars = if (length(CONTEXT)) CONTEXT else NULL,
  context_signs = if (length(CONTEXT)) rep("default", length(CONTEXT)) else NULL,
  adstock = opt$adstock, hyperparameters = hyperparameters,
  window_start = as.character(min(train$DATE)), window_end = as.character(max(train$DATE))
)
t_inputs <- Sys.time()

OutputModels <- robyn_run(
  InputCollect = InputCollect, iterations = opt$iterations, trials = opt$trials,
  ts_validation = opt$ts_validation, add_penalty_factor = FALSE, seed = opt$seed,
  cores = opt$cores, quiet = FALSE, outputs = FALSE
)
t_run <- Sys.time()

plot_dir <- file.path(tempdir(), "robyn_plots")
dir.create(plot_dir, showWarnings = FALSE, recursive = TRUE)
OutputCollect <- robyn_outputs(
  InputCollect = InputCollect, OutputModels = OutputModels, pareto_fronts = "auto",
  plot_folder = plot_dir, plot_pareto = FALSE, csv_out = NULL,
  clusters = TRUE, select_model = "clusters", export = FALSE, quiet = FALSE
)
t_outputs <- Sys.time()

# ============================================================================== S7 from here on
# Everything above is lines 38 to 135 of osstudy/engines/robyn.R, unchanged. What follows copies the
# adapter's selection and rebuild (lines 137 to 264), applied to every cluster representative
# instead of the selected model only, with the checks recording a failure instead of stopping.
script_file <- sub("^--file=", "", grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)[1])
source(file.path(dirname(normalizePath(script_file)), "robyn_representatives_lib.R"))

rhp <- as.data.frame(OutputCollect$resultHypParam)
ident <- identify_representatives(rhp, OutputCollect$selectID, opt$ts_validation)
agg_all <- as.data.frame(OutputCollect$xDecompAgg)
xdv_all <- as.data.frame(OutputCollect$xDecompVec)

# ------------------------------------------------------------------------------ shared by every model
dt_mod <- as.data.frame(InputCollect$dt_mod)
dt_mod <- dt_mod[order(dt_mod$ds), ]
if (nrow(dt_mod) != n_train) stop("dt_mod does not cover exactly the training rows")

# check 1: the modelled media series of all weeks (spend, or exposure x the training window's cost
# per exposure) against Robyn's dt_mod; the same for every model, recorded for each
cpe <- as.data.frame(InputCollect$ExposureCollect$df_cpe)
series <- list()
media_checks <- list()
for (k in seq_along(channels)) {
  v <- vars[k]
  if (same[k]) {
    series[[v]] <- full[[v]]
  } else {
    c_w <- cpe$cpe_window[cpe$paid_media_selected == v]
    if (length(c_w) != 1) stop("no unique cost per exposure for ", v)
    series[[v]] <- full[[v]] * c_w
  }
  media_checks[[v]] <- check_series(series[[v]][1:n_train], dt_mod[[v]], 1e-8)
}

# check 2: prophet refitted as Robyn fits it (training rows only), predicted over all weeks
prophet_full <- list()
if (length(PROPHET_VARS)) {
  pm <- prophet(holidays = NULL, yearly.seasonality = "season" %in% PROPHET_VARS, weekly.seasonality = FALSE,
                daily.seasonality = FALSE)
  pm <- suppressMessages(fit.prophet(pm, data.frame(ds = train$DATE, y = train$dep_var)))
  pf <- predict(pm, data.frame(ds = full$DATE))
  prophet_full <- list(trend = pf$trend, season = if ("season" %in% PROPHET_VARS) pf$yearly else NULL)
}
prophet_checks <- list()
for (v in PROPHET_VARS) prophet_checks[[v]] <- check_series(prophet_full[[v]][1:n_train], dt_mod[[v]], 1e-4)

worst <- function(checks) {
  if (!length(checks)) return(list(pass = TRUE, dev = 0, var = NULL))
  d <- sapply(checks, function(x) x$dev)
  list(pass = all(sapply(checks, function(x) isTRUE(x$pass))), dev = max(d), var = names(d)[which.max(d)])
}
media_check <- worst(media_checks)
prophet_check <- worst(prophet_checks)
scale <- mean(train$dep_var)
tr <- 1:n_train
te <- if (n_full > n_train) (n_train + 1):n_full else integer(0)
if (!length(te)) stop("no test rows")
response_grid <- as.numeric(split_arg(opt$response_grid))
num_of <- function(hyp) function(name) if (name %in% names(hyp)) as.numeric(hyp[[name]]) else NULL
t_shared <- Sys.time()

# ------------------------------------------------------------------------------ one model
rebuild <- function(sel) {
  t0 <- Sys.time()
  hyp <- rhp[rhp$solID == sel, ]
  if (nrow(hyp) != 1) stop("model ", sel, " not found once in resultHypParam")
  agg <- agg_all[agg_all$solID == sel, ]
  coef_of <- function(name) {
    v <- agg$coef[agg$rn == name]
    if (length(v) != 1) stop("no unique coefficient for ", name, " in model ", sel)
    as.numeric(v)
  }
  xdv <- xdv_all[xdv_all$solID == sel, ]
  xdv <- xdv[order(as.Date(xdv$ds)), ]
  if (nrow(xdv) != n_train) stop("xDecompVec has ", nrow(xdv), " rows for ", n_train, " training weeks")

  hp <- function(v, what) as.numeric(hyp[[paste0(v, "_", what)]])
  adstocked <- function(v, x) Robyn:::transform_adstock(x, "geometric", theta = hp(v, "thetas"))$x_decayed
  inflexion <- sapply(vars, function(v) max(adstocked(v, series[[v]])[1:n_train]) * hp(v, "gammas"))
  media_term <- function(v, x) {   # coef * hill(adstock(x)) for all weeks
    a <- adstocked(v, x)
    al <- hp(v, "alphas")
    coef_of(v) * a^al / (a^al + inflexion[[v]]^al)
  }
  intercept <- if ("(Intercept)" %in% agg$rn) coef_of("(Intercept)") else 0
  terms <- list()
  for (v in PROPHET_VARS) terms[[v]] <- coef_of(v) * prophet_full[[v]]
  for (v in CONTEXT) terms[[v]] <- coef_of(v) * full[[v]]
  for (v in vars) terms[[v]] <- media_term(v, series[[v]])
  fitted <- intercept + Reduce(`+`, terms)

  # check 3: the fitted values and every term over the training weeks against Robyn's
  recon <- check_reconstruction(fitted[tr], lapply(terms, function(x) x[tr]), xdv, scale, REL_TOL)
  checks <- list(media = media_check, prophet = prophet_check, reconstruction = recon)
  failed <- if (!media_check$pass) "media" else if (!prophet_check$pass) "prophet" else if (!recon$pass) "reconstruction" else NULL
  if (is.null(failed) && any(!is.finite(fitted))) failed <- "non-finite fitted values"
  num <- num_of(hyp)
  head <- list(solID = sel, cluster = num("cluster"), top_sol = TRUE, selected = identical(sel, ident$selected),
               nrmse = num("nrmse"), decomp.rssd = num("decomp.rssd"), checks = checks)
  if (!is.null(failed)) return(c(head, list(status = "failed", failed_check = failed)))

  window <- function(idx) list(
    dates = format(full$DATE[idx], "%Y-%m-%d"),
    fitted = fitted[idx],
    contribution = lapply(setNames(vars, channels), function(v) sum(terms[[v]][idx]))
  )
  t_recon <- Sys.time()
  # the allocation response, as the adapter computes it, with its own status
  response <- tryCatch({
    values <- list()
    for (k in seq_along(channels)) {
      v <- vars[k]
      x <- series[[v]]
      x0 <- x
      x0[te] <- 0
      off <- sum(media_term(v, x0)[te])
      values[[channels[k]]] <- sapply(response_grid, function(m) {
        xm <- x
        xm[te] <- x[te] * m
        sum(media_term(v, xm)[te]) - off
      })
      if (1 %in% response_grid && abs(values[[channels[k]]][response_grid == 1] + off - sum(terms[[v]][te])) > REL_TOL * scale) {
        stop("the window-plan response at m = 1 does not reproduce the test-window term of ", v)
      }
    }
    list(status = "ok", values = values)
  }, error = function(e) list(status = "failed", error = conditionMessage(e), values = list()))
  t_end <- Sys.time()
  c(head, list(
    status = "ok", failed_check = NULL,
    train = window(tr), test = window(te),
    response = c(list(grid = response_grid), response),
    diagnostics = list(
      selected_model = sel, selection_rule = ident$selection_rule, frozen_rule_selects = ident$selected,
      rsq_train = num("rsq_train"), rsq_val = num("rsq_val"), rsq_test = num("rsq_test"),
      nrmse = num("nrmse"), nrmse_train = num("nrmse_train"), nrmse_val = num("nrmse_val"), nrmse_test = num("nrmse_test"),
      decomp.rssd = num("decomp.rssd"), lambda = num("lambda"), train_size = num("train_size"),
      n_pareto_models = length(unique(agg_all$solID)),
      n_clusters = length(unique(stats::na.omit(rhp$cluster))),
      convergence_messages = as.list(unlist(OutputModels$convergence$conv_msg)),
      intercept = intercept,
      coefficients = setNames(as.list(agg$coef), agg$rn),
      hyperparameters = lapply(setNames(vars, channels), function(v) list(
        alpha = hp(v, "alphas"), gamma = hp(v, "gammas"), theta = hp(v, "thetas"), inflexion = inflexion[[v]])),
      modelled_series = setNames(as.list(ifelse(same, "spend", "exposure x window cost per exposure")), channels),
      reconstruction_max_dev = list(fit = recon$fit_dev, worst_term = recon$worst_dev),
      prophet_vars = as.list(PROPHET_VARS), ts_validation = opt$ts_validation,
      trials = opt$trials, iterations = opt$iterations, cores = opt$cores,
      timing_s = list(inputs = secs(t_start, t_inputs), search = secs(t_inputs, t_run), outputs = secs(t_run, t_outputs),
                      reconstruction = secs(t0, t_recon), response = secs(t_recon, t_end))
    )
  ))
}

secs <- function(a, b) round(as.numeric(difftime(b, a, units = "secs")), 2)
reps <- lapply(ident$representatives, function(sel) tryCatch(rebuild(sel), error = function(e)
  list(solID = sel, top_sol = TRUE, selected = identical(sel, ident$selected), status = "failed",
       failed_check = "error", error = conditionMessage(e))))
for (r in reps) message(sprintf("representative %s: %s%s", r$solID, r$status,
                                if (r$status == "ok") sprintf(" (fit dev %.2g, worst term dev %.2g)", r$checks$reconstruction$fit_dev,
                                                              r$checks$reconstruction$worst_dev) else paste0(" (", r$failed_check, ")")))
t_end <- Sys.time()

# the Pareto models' hyperparameters, NRMSE and DECOMP.RSSD, stored as data (nothing reported from them)
keep_cols <- intersect(names(rhp), c("solID", "cluster", "top_sol", "nrmse", "nrmse_train", "decomp.rssd", "mape", "rsq_train",
                                     "lambda", "iterNG", "iterPar", "trial", grep("_(alphas|gammas|thetas)$", names(rhp), value = TRUE)))
out <- list(
  dropped_channels = as.list(dropped),
  mean_train_kpi = scale,
  selection = list(selected = ident$selected, selection_rule = ident$selection_rule,
                   selected_is_representative = ident$selected_is_representative,
                   representatives = as.list(ident$representatives)),
  shared_checks = list(media = media_checks, prophet = prophet_checks),
  representatives = reps,
  pareto = rhp[, keep_cols, drop = FALSE],
  n_pareto_models = length(unique(agg_all$solID)),
  n_clusters = length(unique(stats::na.omit(rhp$cluster))),
  convergence_messages = as.list(unlist(OutputModels$convergence$conv_msg)),
  timing_s = list(inputs = secs(t_start, t_inputs), search = secs(t_inputs, t_run), outputs = secs(t_run, t_outputs),
                  shared = secs(t_outputs, t_shared), representatives = secs(t_shared, t_end))
)
write_json(out, opt$output, auto_unbox = TRUE, digits = NA, null = "null", pretty = TRUE, dataframe = "rows", na = "null")
message("wrote ", opt$output)
