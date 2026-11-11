# Robyn (Meta) on one national weekly series, driven by osstudy/engines/robyn.py.
#
#   Rscript robyn.R --input in.csv --output out.json --channels ch01,ch02 --context ctl01 \
#                   --prophet-vars trend,season --trials 5 --iterations 2000 --adstock geometric \
#                   --seed 1 --cores 14 [--response-grid 0.5,0.55,...] [--ts-validation] [--quick]
#
# in.csv: DATE, dep_var (blank in the test rows: the adapter has no held-out KPI), is_train (1/0),
# and per channel s_<ch> (spend, dollars) and m_<ch> (the media variable: impressions, clicks, or
# the spend again where the family has no exposure metric), then the context variables. Robyn is
# given the training rows only, with paid_media_spends = s_<ch> and paid_media_vars = m_<ch>
# (its own exposure handling: a channel whose two series differ is modelled on the exposure series
# scaled to dollars by the window's cost per exposure).
#
# Robyn's model is additive in transformed media:
#
#   y^_t = intercept + sum_p coef_p * prophet_p,t + sum_c coef_c * z_c,t + sum_m coef_m * hill_m(adstock_m(x_m))_t
#
# so a channel's Robyn decomposition coef_m * hill_m(adstock_m(x_m))_t IS its removal contribution
# (hill(adstock(0)) = 0: setting the channel's media to zero in every week removes exactly that
# term, carryover included). The hill inflexion is max(adstocked training-window media) * gamma
# (Robyn's saturation_hill) and is a fitted quantity: it stays fixed when the model is applied to
# the test-window media.
#
# Out of sample: Robyn's own outputs (xDecompVec) stop at the end of the modelling window, so the
# test window is produced here from the selected model: its adstock and saturation hyperparameters
# and ridge coefficients applied to the media of all weeks (adstock runs across the train/test
# boundary), the context variables as observed, and the prophet terms from prophet refitted exactly
# as Robyn fits it (training rows only) and predicted forward. Before any of that is trusted, the
# same reconstruction over the training window must reproduce Robyn's own fitted values and
# per-variable decomposition, and the refitted prophet must reproduce Robyn's prophet series;
# otherwise the script stops. Every error stops the script with a non-zero exit status.
#
# Allocation response (--response-grid m1,m2,...; docs/oss_laptop_v1/decisions.md D11): per channel
# and multiplier m, the channel's term summed over the test rows with its test-row media multiplied
# by m, minus the same with it at zero; training rows as observed; the selected model's
# hyperparameters, inflexion and coefficient held fixed.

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

# Model selection, frozen: Robyn's own selectID when its clustering sets one; otherwise the cluster
# representative (top_sol) with the lowest NRMSE (the validation NRMSE under ts_validation).
rhp <- as.data.frame(OutputCollect$resultHypParam)
sel <- OutputCollect$selectID
selection_rule <- "selectID"
if (is.null(sel) || length(sel) != 1 || is.na(sel) || sel == "") {
  top <- rhp[!is.na(rhp$top_sol) & rhp$top_sol == TRUE, ]
  if (nrow(top) == 0) stop("Robyn returned no cluster top solutions")
  err <- if (opt$ts_validation && "nrmse_val" %in% names(top)) top$nrmse_val else top$nrmse
  sel <- as.character(top$solID[which.min(err)])
  selection_rule <- "top_sol with the lowest NRMSE"
}
hyp <- rhp[rhp$solID == sel, ]
if (nrow(hyp) != 1) stop("selected model ", sel, " not found once in resultHypParam")
agg <- as.data.frame(OutputCollect$xDecompAgg)
agg <- agg[agg$solID == sel, ]
coef_of <- function(name) {
  v <- agg$coef[agg$rn == name]
  if (length(v) != 1) stop("no unique coefficient for ", name, " in model ", sel)
  as.numeric(v)
}
xdv <- as.data.frame(OutputCollect$xDecompVec)
xdv <- xdv[xdv$solID == sel, ]
xdv <- xdv[order(as.Date(xdv$ds)), ]
if (nrow(xdv) != n_train) stop("xDecompVec has ", nrow(xdv), " rows for ", n_train, " training weeks")

# ------------------------------------------------------------------------------ reconstruction
dt_mod <- as.data.frame(InputCollect$dt_mod)
dt_mod <- dt_mod[order(dt_mod$ds), ]
if (nrow(dt_mod) != n_train) stop("dt_mod does not cover exactly the training rows")

# the modelled media series of all weeks: spend, or the exposure series scaled to dollars by the
# training window's cost per exposure, as Robyn's exposure_handling does
cpe <- as.data.frame(InputCollect$ExposureCollect$df_cpe)
series <- list()
for (k in seq_along(channels)) {
  v <- vars[k]
  if (same[k]) {
    series[[v]] <- full[[v]]
  } else {
    c_w <- cpe$cpe_window[cpe$paid_media_selected == v]
    if (length(c_w) != 1) stop("no unique cost per exposure for ", v)
    series[[v]] <- full[[v]] * c_w
  }
  d <- max(abs(series[[v]][1:n_train] - dt_mod[[v]])) / max(1e-12, mean(abs(dt_mod[[v]])))
  if (!is.finite(d) || d > 1e-8) stop(sprintf("modelled series of %s differs from Robyn's dt_mod by %.3g (relative)", v, d))
}

# prophet refit (Robyn's prophet_decomp: same specification, training rows only), predicted over
# all weeks; its training part must equal Robyn's own series.
prophet_full <- list()
if (length(PROPHET_VARS)) {
  pm <- prophet(holidays = NULL, yearly.seasonality = "season" %in% PROPHET_VARS, weekly.seasonality = FALSE,
                daily.seasonality = FALSE)
  pm <- suppressMessages(fit.prophet(pm, data.frame(ds = train$DATE, y = train$dep_var)))
  pf <- predict(pm, data.frame(ds = full$DATE))
  prophet_full <- list(trend = pf$trend, season = if ("season" %in% PROPHET_VARS) pf$yearly else NULL)
}
for (v in PROPHET_VARS) {
  d <- max(abs(prophet_full[[v]][1:n_train] - dt_mod[[v]])) / max(1e-12, mean(abs(dt_mod[[v]])))
  if (!is.finite(d) || d > 1e-4) stop(sprintf("refitted prophet %s differs from Robyn's by %.3g (relative)", v, d))
}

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

# Verify against Robyn: the fitted values and every variable's decomposition, training window.
scale <- mean(train$dep_var)
dev_fit <- max(abs(fitted[1:n_train] - xdv$depVarHat)) / scale
dev_terms <- sapply(names(terms), function(v) {
  if (!v %in% names(xdv)) stop("xDecompVec has no column ", v)
  max(abs(terms[[v]][1:n_train] - xdv[[v]])) / scale
})
if (!is.finite(dev_fit) || dev_fit > REL_TOL || any(!is.finite(dev_terms)) || any(dev_terms > REL_TOL)) {
  stop(sprintf("reconstruction does not reproduce Robyn: fit %.3g, worst term %s %.3g (tolerance %.0g of mean KPI)",
               dev_fit, names(which.max(dev_terms)), max(dev_terms), REL_TOL))
}
message(sprintf("reconstruction reproduces Robyn: fit dev %.2g, worst term dev %.2g", dev_fit, max(dev_terms)))
if (any(!is.finite(fitted))) stop("non-finite fitted values")

# ------------------------------------------------------------------------------ outputs
tr <- 1:n_train
te <- if (n_full > n_train) (n_train + 1):n_full else integer(0)
if (!length(te)) stop("no test rows")
window <- function(idx) list(
  dates = format(full$DATE[idx], "%Y-%m-%d"),
  fitted = fitted[idx],
  contribution = lapply(setNames(vars, channels), function(v) sum(terms[[v]][idx]))
)
num <- function(name) if (name %in% names(hyp)) as.numeric(hyp[[name]]) else NULL
all_models <- as.data.frame(OutputModels$resultHypParam %||% data.frame())
t_recon <- Sys.time()

response_grid <- as.numeric(split_arg(opt$response_grid))
# its own status: an error here is recorded and leaves the outputs above as they are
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
secs <- function(a, b) round(as.numeric(difftime(b, a, units = "secs")), 2)
out <- list(
  train = window(tr), test = window(te),
  response = c(list(grid = response_grid), response),
  dropped_channels = as.list(dropped),
  diagnostics = list(
    selected_model = sel, selection_rule = selection_rule,
    rsq_train = num("rsq_train"), rsq_val = num("rsq_val"), rsq_test = num("rsq_test"),
    nrmse = num("nrmse"), nrmse_train = num("nrmse_train"), nrmse_val = num("nrmse_val"), nrmse_test = num("nrmse_test"),
    decomp.rssd = num("decomp.rssd"), lambda = num("lambda"), train_size = num("train_size"),
    n_pareto_models = length(unique(as.data.frame(OutputCollect$xDecompAgg)$solID)),
    n_clusters = length(unique(stats::na.omit(rhp$cluster))),
    convergence_messages = as.list(unlist(OutputModels$convergence$conv_msg)),
    intercept = intercept,
    coefficients = setNames(as.list(agg$coef), agg$rn),
    hyperparameters = lapply(setNames(vars, channels), function(v) list(
      alpha = hp(v, "alphas"), gamma = hp(v, "gammas"), theta = hp(v, "thetas"), inflexion = inflexion[[v]])),
    modelled_series = setNames(as.list(ifelse(same, "spend", "exposure x window cost per exposure")), channels),
    reconstruction_max_dev = list(fit = dev_fit, worst_term = max(dev_terms)),
    prophet_vars = as.list(PROPHET_VARS), ts_validation = opt$ts_validation,
    trials = opt$trials, iterations = opt$iterations, cores = opt$cores,
    timing_s = list(inputs = secs(t_start, t_inputs), search = secs(t_inputs, t_run), outputs = secs(t_run, t_outputs),
                    reconstruction = secs(t_outputs, t_recon), response = secs(t_recon, t_end))
  )
)
write_json(out, opt$output, auto_unbox = TRUE, digits = NA, null = "null", pretty = TRUE)
message("wrote ", opt$output)
