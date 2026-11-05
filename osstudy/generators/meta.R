# siMMMulator runs for the Meta family, driven by osstudy/generators/meta.py.
#
#   Rscript meta.R <runs.json> <library: patched | upstream>
#
# runs.json: a list of runs; each run is one siMMMulator simulation (one market of one product)
# with its own seed and parameters, and the path its daily table is written to. Steps 0 to 7 of
# the package are called exactly as its step-by-step guide calls them; nothing is reimplemented.
# The daily table is step 7's (media, spend, conversions per channel, baseline and total revenue)
# with step 1's baseline components beside it.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("usage: Rscript meta.R <runs.json> <patched|upstream>")
root <- Sys.getenv("OSSTUDY_R_LIB")
if (!nzchar(root)) stop("OSSTUDY_R_LIB is not set")
.libPaths(c(file.path(root, args[2]), root, .libPaths()))
suppressPackageStartupMessages({
  library(siMMMulator)
  library(dplyr)
  library(msm)
  library(jsonlite)
})
options(warn = 1)
quiet <- function(expr) {   # the package prints a banner per step
  sink(tempfile())
  on.exit(sink())
  force(expr)
}
num <- function(x) as.numeric(unlist(x))
na_num <- function(x) as.numeric(sapply(x, function(v) if (is.null(v)) NA else v))

runs <- fromJSON(args[1], simplifyVector = FALSE)
for (run in runs) {
  p <- run$params
  set.seed(as.integer(run$seed))
  imp <- as.character(unlist(p$channels_impressions))
  clk <- as.character(unlist(p$channels_clicks))
  mv <- quiet(step_0_define_basic_parameters(
    years = as.numeric(p$years), channels_impressions = imp, channels_clicks = clk,
    frequency_of_campaigns = as.numeric(p$frequency_of_campaigns), true_cvr = num(p$true_cvr),
    revenue_per_conv = as.numeric(p$revenue_per_conv), start_date = p$start_date))
  baseline <- quiet(step_1_create_baseline(
    my_variables = mv, base_p = as.numeric(p$base_p), trend_p = as.numeric(p$trend_p), temp_var = as.numeric(p$temp_var),
    temp_coef_mean = as.numeric(p$temp_coef_mean), temp_coef_sd = as.numeric(p$temp_coef_sd),
    error_std = as.numeric(p$error_std)))
  s2 <- quiet(step_2_ads_spend(
    my_variables = mv, campaign_spend_mean = as.numeric(p$campaign_spend_mean),
    campaign_spend_std = as.numeric(p$campaign_spend_std),
    max_min_proportion_on_each_channel = num(p$max_min_proportion_on_each_channel)))
  s3 <- quiet(step_3_generate_media(
    my_variables = mv, df_ads_step2 = s2, true_cpm = na_num(p$true_cpm), true_cpc = na_num(p$true_cpc),
    mean_noisy_cpm_cpc = num(p$mean_noisy_cpm_cpc), std_noisy_cpm_cpc = num(p$std_noisy_cpm_cpc)))
  s4 <- quiet(step_4_generate_cvr(
    my_variables = mv, df_ads_step3 = s3, mean_noisy_cvr = num(p$mean_noisy_cvr), std_noisy_cvr = num(p$std_noisy_cvr)))
  s5a <- quiet(step_5a_pivot_to_mmm_format(my_variables = mv, df_ads_step4 = s4))
  s5b <- quiet(step_5b_decay(my_variables = mv, df_ads_step5a_before_mmm = s5a, true_lambda_decay = num(p$true_lambda_decay)))
  s5c <- quiet(step_5c_diminishing_returns(
    my_variables = mv, df_ads_step5b = s5b, alpha_saturation = num(p$alpha_saturation),
    gamma_saturation = num(p$gamma_saturation)))
  s6 <- quiet(step_6_calculating_conversions(my_variables = mv, df_ads_step5c = s5c))
  s7 <- as.data.frame(quiet(step_7_expanded_df(my_variables = mv, df_ads_step6 = s6, df_baseline = baseline)))
  daily <- cbind(s7, baseline[, c("base", "trend", "temp", "seasonality", "error", "baseline_sales")])
  if (isTRUE(run$weekly_check)) {   # the package's own weekly table, for the aggregation test
    s9 <- quiet(step_9_final_df(my_variables = mv, df_ads_step7 = s7))
    write.csv(s9[[2]], sub("\\.csv$", ".step9_weekly.csv", run$out), row.names = FALSE)
  }
  if (isTRUE(run$audit)) {          # step 6's table (adstocked media, saturation, conversion rates per day)
    data.table::fwrite(as.data.frame(s6), sub("\\.csv$", ".step6.csv", run$out))
  }
  daily$DATE <- format(as.Date(daily$DATE), "%Y-%m-%d")
  data.table::fwrite(daily, run$out)   # 15 significant digits
}
cat("wrote", length(runs), "runs\n")
