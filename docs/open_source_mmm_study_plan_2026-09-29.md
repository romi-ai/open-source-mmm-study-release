# Open-source MMM performance on a laptop: study plan

Date: 2026-09-29, revised 2026-10-01 (geographic scale reduced to 16 geographies; media complexity reduced to 16 variables; product-panel profile added; budget-allocation accuracy added as a secondary outcome, section 8). Status at drafting: proposed protocol; no datasets or fits had been run for this study. This extraction removes measurements and implementation notes from separate studies; the OSS protocol is retained. See `oss_laptop_v1/decisions.md` and `oss_laptop_v1/findings.md` for the executed study.

## 1. Purpose and scope

Compare Google Meridian, PyMC-Marketing and Meta Robyn on prediction, recovery of known media effects, and the time and memory needed for a complete model iteration. ROMI AI is excluded from the study's models, results and rankings. Disclose the authors' commercial affiliation; excluding their product does not by itself make the study independent of commercial interests.

The research question is: **What can these three platforms deliver on this laptop, within a practical iteration budget, across different generator families and dataset sizes?** This is a study of specified implementations and workflows, not a universal ranking of platforms or a demonstration of their maximum performance on other hardware.

Use a dedicated study namespace, configuration, environment locks, data and results. All publication results must come from this study's development and evaluation protocol. This document does not authorize publication or start a model run.

## 2. Is this laptop sufficient?

**The study uses a bounded development screen to establish feasibility on this laptop.** A slow or failed pilot is a recorded feasibility finding. Admission to evaluation depends on this study's measured iteration times and acceptance thresholds. The product-panel profile includes national PyMC-Marketing models; geographic product models are outside the configured scope.

Machine inspected on 2026-09-29:

| Resource | Observed value |
| --- | --- |
| Processor | Apple M5 Pro |
| Hardware identifier | Mac17,9 |
| Physical / logical CPU cores | 15 / 15 |
| Memory | 48 GiB (51,539,607,552 bytes) |
| OS | macOS 26.6.2, arm64 |
| Available disk space | Approximately 1.6 TiB at inspection |

Measurements came from `sysctl`, `sw_vers` and `df`, not an assumed laptop specification. Record them again at study launch, together with package versions, backend, precision, thread settings and power mode.

Google documents CPU/macOS installation but recommends GPU execution and states that there is no official macOS GPU support. Therefore the proposed comparison uses **CPU execution on this laptop**, without assuming Apple GPU acceleration. Any Meridian runtime conclusion must carry that qualification. [Meridian installation guidance](https://developers.google.com/meridian/docs/user-guide/installing)

Use an isolated development environment to evaluate the supported Meridian JAX backend before freezing versions; current documentation identifies JAX as the default and TensorFlow as deprecated. Google's reported GPU speedups are not laptop runtime estimates. [Meridian backend guidance](https://developers.google.com/meridian/docs/advanced-modeling/using-jax)

## 3. Generator families

Every platform is tested on every eligible generator family. Each generator's results are reported separately. Generator provenance is not evidence of neutrality: using a model's own response functions can make parameter recovery easier for that model.

| Family | Source | Intended use | Work required before admission |
| --- | --- | --- | --- |
| PyMC Labs | [`mmm-data-generator`](https://github.com/pymc-labs/mmm-param-recovery/tree/main/mmm_data_generator), Python | Configurable geographic spend patterns, adstock/saturation, known contributions | Pin source and dependencies; validate 8 and 16 geographies and 8 and 16 channels (both within the package's documented 1–50 regions); build and label a three-product extension; export window-specific counterfactual truth |
| Google | [Meridian RF simulation notebook](https://github.com/google/meridian/blob/main/demo/RF_Data_Simulation_for_Meridian.ipynb), Python | Geographic effects, population, media and known generating parameters | Convert notebook into a reproducible generator; validate current API compatibility; create and document an impressions-only branch with 8 and 16 geographies and 8 and 16 channels for the common-input profiles; build and label a three-product extension |
| Meta | [siMMMulator](https://github.com/facebookexperimental/siMMMulator), R | Baseline, spend, impressions/clicks, conversions, carryover and saturation | Export data and truth to common files; build and label a geographic extension (8 and 16 markets) and a three-product extension; verify daily-to-weekly aggregation and 16-channel support |

PyMC Labs distributes generation separately from its benchmarking package; use the generator without inheriting that project's fitting or selection rules. [Project overview](https://github.com/pymc-labs/mmm-param-recovery)

Google's notebook simulates 20 geographies over 156 weeks with parameterized channel counts (`n_imp_channels = 3`, `n_rf_channels = 1`), per-geography population drawn from a uniform range, and saved generating parameters and ground-truth ROI. Setting the reach/frequency count to zero is the natural impressions-only branch, but audit that the notebook runs and reconciles at zero rather than assuming it. Its varying population must reach the fitting adapters correctly; an equal-population assumption is invalid for unequal-population data.

Meta's documented workflow produces daily data, weekly aggregates and true channel ROI. It does not establish a ready-made geographic panel API. The geographic extension must generate distinct markets with seeded effects and spend variation; copying one national series 16 times is not an acceptable geography test. Preserve the original generator and document the extension.

The same rule applies to the product-panel profile in every family: none of the three generators natively supplies a product dimension, so each needs a labelled three-product extension that gives every product its own media spend, response parameters and truth while sharing the geographies, calendar and seasonal pattern of the draw, with a documented degree of cross-product demand correlation. Three independent draws stacked under product labels, or one draw copied three times, are not acceptable product panels. Document how each platform receives product-specific media (one model per product, or a product dimension). [siMMMulator workflow](https://facebookexperimental.github.io/siMMMulator/docs/step_by_step_guide)

Keep R for Meta's generator and export CSV/Parquet plus JSON truth; there is no requirement to translate its mathematics into Python. Lock generator environments separately from fitting environments.

Before inclusion, verify reproducibility, units, date alignment, real channel activity, finite positive sales, absence of accidental duplicate media series, and exact reconciliation of sales/contributions/spend across aggregation views. Test counterfactual truth independently of model estimates. Fix generator defects transparently, pin patches, and identify adapted families by name. Do not tune generator parameters to favor any fitted platform.

If a family's adaptation fails validation, record it as a generator limitation before inspecting evaluation results. Do not silently substitute another generator or claim a complete three-family comparison. Generator-development compute counts against the study budget below.

## 4. Initial scenario matrix

Use four size profiles, crossed with the three admitted generator families. Retain each family's response mechanism rather than rewriting all three into one generator.

| Profile | Geographies | Products / KPIs | Media variables | Training rows at geographic grain | Purpose |
| --- | ---: | ---: | ---: | ---: | --- |
| Reference | 8 | 1 | 8 | 832 | Common small-panel reference |
| Geographic scale | **16** | 1 | 8 | **1,664** | Scale geography without increasing channel count |
| Media complexity | 8 | 1 | **16** | 832 | Increase channel count without increasing geography count |
| Product panel | 8 | **3** | 8 | **2,496** | Add a product dimension without increasing geography or channel count |

Each profile has **130 scored weeks: 104 training and 26 held-out**. Generate an additional unscored initialization period sufficient for the family's carryover, retain that media history, and document how every engine receives or handles it. All national views contain 104 training observations; aggregation does not increase the number of weeks.

**Product-panel profile.** Three products share 8 geographies and the calendar; each has its own media spend, response parameters and truth (section 3's product-extension rule). Its views are national-product (3 products x 104 weeks) and geo-product (3 x 8 x 104). The initial plan does not cross 16 geographies with 16 media variables or with three products.

Use neutral geographic, product and channel identifiers. The 16 geographies are synthetic markets, not a claim to reproduce actual US DMAs, and the three products are synthetic lines, not a claim about any category. Maintain comparable per-market noise and total media contribution shares within each family as scale changes; increasing channel count must not inadvertently multiply total media signal. Document that distributing a fixed media effect over 16 channels makes individual effects harder to identify, and that three products with shared geographies triple the rows without tripling the independent calendar information. Do not force identical truth across different generator families.

Document each family's generated seasonality, controls, spend correlation, sparsity and response variation. The first study establishes size/aggregation sensitivity in those specified worlds. Omitted confounders, structural breaks, null-effect media, longer histories and product-specific media are worthwhile follow-ups but are outside this initial compute commitment.

## 5. Comparisons and fit counts

Fit these five configurations to each single-product dataset where supported:

| Configuration | Input view | Shared comparison |
| --- | --- | --- |
| Meridian national | National-brand | All three platforms |
| PyMC-Marketing national | National-brand | All three platforms |
| Robyn national | National-brand | All three platforms |
| Meridian geographic | Geo-brand | Meridian vs PyMC-Marketing |
| PyMC-Marketing geographic | Geo-brand | Meridian vs PyMC-Marketing |

and these four to the product-panel datasets:

| Configuration | Input view | Shared comparison |
| --- | --- | --- |
| Meridian per-product national | National-product | All three platforms |
| PyMC-Marketing product | National-product | All three platforms |
| Robyn per-product national (one model per product; the iteration is the three together) | National-product | All three platforms |
| Meridian per-product geographic | Geo-product | Meridian only |

No 16-model Robyn per-geo workaround is included. Report its absence from the configured geographic track explicitly, without pretending that a national fit estimates local effects. A PyMC-Marketing geographic product model is outside the configured scope; report it as unconfigured, and revisit it only with a documented sampling setting that meets the laptop budget. Meridian's per-product configurations fit one component model per product; their iteration time is the sum.

Configuration cells, one per generator/profile/platform/view (a fit additionally has a dataset seed and model seed):

| Profile | Families | Configurations per family | Cells |
| --- | ---: | ---: | ---: |
| Reference | 3 | 5 | 15 |
| Geographic scale | 3 | 5 | 15 |
| Media complexity | 3 | 5 | 15 |
| Product panel | 3 | 4 | 12 |
| Total | | | **57** |

- **Development screen:** two dataset seeds per configuration cell, at the intended sampling/search budget: at most **114 fits**. Early rejection can reduce this count. They do not enter final accuracy tables.
- **Evaluation:** ten new dataset seeds per admitted configuration cell: at most **570 fits**. Ten replicates are a practical initial target, not a claim of high statistical power.
- **Total planned main fits:** at most **684**, before any separately logged development repairs. Repairs still consume the fixed total compute allowance; they do not enlarge it.

Every engine sees identical observations, dates and declared controls at a given view. Fit national and geographic models from the same underlying geographic draw, and national-product and geo-product models from the same product-panel draw. The primary all-platform accuracy table is national vs national (and national-product vs national-product for the product panel); the geographic table compares the two configured panel models.

Also report a practical-workflow comparison: each platform's configuration chosen during development for that profile, under the same operating budget. Roll geographic predictions and effects up to national totals and score the same national outcomes. Select workflows using a preregistered validation/quality/runtime rule, never evaluation truth. Keep this table separate from same-input comparisons; its differences combine model and aggregation choices.

Local effect recovery is evaluated only for geographic configurations, and per-product recovery only for product configurations. National models have no local estimate, rather than a local error of zero. Reach/frequency advantages are deferred to a separate capability experiment; all three platforms receive the same declared observable information in this study.

## 6. Fitting protocol and quality

Before final seeds are generated, freeze platform versions, backend, priors, transformations, calendar terms, search rules, selection rules and seed lists. Use native, defensible configurations with equivalent available information; matching draw counts or numerical priors alone does not make the models equivalent. Review each adapter against that platform's documented workflow. Expert review is desirable but does not authorize contacting maintainers automatically.

Use a small, declared development allowance for implementation choices. For example, compare at most two supported CPU samplers for PyMC on fixed development datasets, then freeze one. Document sampler selection and all development attempts. Do not search across generators, platforms or evaluation seeds for a favorable configuration.

Initial Bayesian sampling candidates are four chains with roughly 1,000 retained draws per chain and adequate warmup/adaptation. Sequential chain batches may be used to fit memory limits. Final settings are determined on development data and frozen.

Proposed Bayesian acceptance criteria: finite rank-normalized split R-hat ≤ 1.01, bulk and tail ESS ≥ 400 for monitored free parameters and decision-relevant channel quantities, and zero divergent transitions. At 4,000 kept draws a single divergent transition fails the fit. Some hierarchical 16-geography and per-product fits may fail these criteria; that is a finding, not a reason to relax the rule after results are seen. Record tree-depth saturation and other sampler warnings. Diagnostic aggregation must cover every model component, including per-geo parameters; missing diagnostics fail acceptance. Any exceptions need a documented protocol revision before evaluation, not a relaxed threshold after seeing results.

Robyn has different diagnostics. Freeze its trials, iteration budget, optimizer seed, validation split and Pareto/model-selection rule; require finite outputs, successful optimization and verified reconstruction of fitted predictions and channel counterfactuals. Examine search stability during development. Do not invent an R-hat equivalent or describe completion alone as proof that its search found the optimum.

Observed holdout sales are unavailable to training, preprocessing, priors and candidate selection. Calendar and known/planned holdout media/control inputs may be used consistently; label the resulting prediction metric as conditional on those covariates. Do not pass true ROI, simulated coefficients, latent demand or noiseless sales into fitting. Recompute transformations with correct historical carryover and fixed fitted scaling during scoring interventions.

## 7. Laptop execution budget

The laptop is the required execution environment. No cloud/GPU phase is needed to complete the bounded study; hardware-specific limitations are part of its findings.

| Limit | Proposed rule |
| --- | --- |
| Frequent iteration | Complete iteration ≤ 10 minutes |
| Usable, costly iteration | More than 10 and ≤ 30 minutes |
| Per-fit deadline | **30 minutes**, identical for all three platforms |
| Development-screen allowance | Up to **18 active machine-hours**, within the total below |
| Overall computational allowance | **72 active machine-hours**, including generation, development attempts, evaluation and scoring |
| Reserved non-fitting allowance | **6 of those hours** for generation/audits/reporting; if they prove insufficient, reduce the fit schedule rather than the reserve |
| Parallel model fits | **One at a time** for comparable runtime and laptop usability |
| Threads within a fit | Each platform's native intra-fit parallelism, fixed and declared before the screen: four chains in parallel for Meridian and PyMC-Marketing, Robyn's core count set to a declared value. One fit at a time removes cross-fit contention; it does not equalize CPU across platforms, so report utilization beside runtime |
| Memory stop | Process-tree memory above **24 GiB**, or sustained system memory pressure; record the reason |
| Artifact allowance | Initially 50 GiB, with measured retention estimates before expansion |

Timing begins before the fitting subprocess starts and ends after diagnostics and common output artifacts are persisted. Include imports, compilation, fitting/search, prediction, attribution and diagnostics. Report these components separately where measurable. Warm-cache timings may be secondary; the primary measurement uses a fresh process under the same protocol for every platform. Record actual CPU utilization against the declared thread policy rather than treating 15 cores as 15 simultaneous fits.

Run plugged in with a fixed power setting, prevent scheduled sleep for a controlled session, and avoid concurrent heavy workloads during measured runs. Sample process-tree memory and machine pressure throughout; instantaneous RAM use or CSV size does not establish peak fitting memory.

Terminate the entire subprocess group on timeout or memory breach; save an atomic failure record. No automatic retry on unchanged settings. During development, one documented repaired configuration can be tried within the same budget; after freezing, failed evaluation fits remain failed. Reserve the full per-fit deadline before scheduling another job so the global limit cannot be exceeded by starting an unfinishable batch.

After the two pilot fits, admit a configuration cell only when both meet quality requirements, avoid resource breaches and have mean complete-iteration time ≤ 10 minutes. A cell that needs 10–30 minutes is reported as usable but costly on the screening evidence and is not expanded in this laptop study. Do not extrapolate its accuracy from faster cells. Failed pilot cells stop individually; they must not block another generator, profile or platform from being screened.

Screen each profile and generator in a fixed balanced order so the 16-geography, 16-media and product-panel requirements cannot be displaced by easy reference fits. One hundred and fourteen pilot fits at the 30-minute deadline could take 57 machine-hours; 36 timeouts alone exhaust the 18-hour allowance. Unattempted cells are therefore expected, not exceptional: record them as budget-limited, distinct from model failures. The study can report partial feasibility but cannot claim full matrix coverage in that event.

Before evaluation, forecast cost per admitted cell as **10 × 1.5 × the slower pilot time**, summed across cells, plus remaining generation/reporting needs. This is a conservative scheduling estimate, not a statistical upper bound; the global watchdog remains authoritative. Freeze an evaluation roster that fits the remaining budget. If necessary, omit whole comparison blocks using the fixed priority Reference → Media complexity → Product panel → Geographic scale (the geographic profile is last because it holds the likely costly cells); retain their pilot outcomes and label them unexpanded. Preserve generator balance within each retained block. Do not selectively drop unfavorable accuracy results or silently reduce replicates for one platform.

For perspective, if all 684 planned fits ran serially:

| Average complete iteration | Fitting time alone |
| --- | ---: |
| 1 minute | 11 hours |
| 3 minutes | 34 hours |
| 5 minutes | 57 hours |
| 10 minutes | 114 hours — exceeds the study allowance |
| 30 minutes | 342 hours — deliberately not the planned schedule |

At an average of 3–5 minutes, the full matrix needs approximately **40–63 active machine-hours** including the reserved six-hour non-fitting allowance: roughly four to seven nine-hour overnight sessions, within the 72-hour allowance. This arithmetic is a planning scenario, not a measured forecast. The realistic schedule is the roster that survives the development screen. Human implementation/review time and periods when the laptop is unavailable add calendar time. The pilot decides which scope is feasible; the hard ceiling prevents an open-ended run.

## 8. Outcomes and statistical reporting

Primary outcomes are (a) acceptable completion within budget, (b) total and channel-level incremental effect recovery, and (c) complete iteration time and peak memory. Held-out national sales error is a separate prediction outcome; good prediction does not establish correct attribution.

Define incremental channel contribution as the noiseless outcome difference when that channel's relevant spend/exposure history is removed, holding other inputs fixed. Export that truth by channel, week and geography, and aggregate consistently. Define ROI as incremental revenue per spend dollar with an explicitly fixed revenue convention. Audit that each family's published ROI matches this estimand; do not equate differently defined upstream metrics merely because they share the name ROI.

Report contribution error scaled by total sales or total true media effect, media-share misallocation, and channel ROI error with a preregistered near-zero denominator rule. Use national forecast MAPE and a scale-normalized error; include geographic prediction/effect metrics separately where available. Summarize Bayesian interval coverage and width for common estimands where exported; lack of comparable intervals in another workflow is a capability limitation, not zero coverage.

Response-curve and budget-allocation claims are secondary. Only score them when every admitted generator supports validated interventions with fixed generating parameters and full joint counterfactual evaluation. Raw half-life or Hill parameters may not be comparable across daily/weekly generators, adstock normalization or different function families.

**Revision, 2026-10-01 (before the freeze; no accuracy result had been computed): budget allocation is scored.** All three families meet the condition above once their response functions are evaluated with every generating parameter and every data-derived constant held at its realized value, and Meta's generator exports its daily response inputs; implementation decisions.md D11. The scenario: for each product, the 26 held-out weeks' plan is reallocated across channels by per-channel multipliers of the window's media and spend between 0.5 and 1.5, the window's total spend fixed, weekly flighting and geographic split kept, the window's KPI the objective. Each platform's estimated window-plan response (the window KPI its window media produces, earlier media as observed; posterior mean, or Robyn's point estimate) is turned into a plan by one optimizer common to every model, in whole units of 1/4,000 of the budget; the plan is valued exactly on the true response, jointly, every channel at its own multiplier, never from interpolated or summed proxy curves, and compared with a numerical oracle: the best plan in whole units valued exactly on the true response, or the status quo where that is better (the optimum over plans in whole units, not of the continuous problem; a preregistered refinement at twice the units flags products where it is not stable to 0.01%). Outcomes: realized regret against the oracle, %; the share of the achievable gain realized (not computed where the achievable gain is under 1% of the actual plan's window media revenue, with the eligible counts reported); the achievable, realized and model-predicted gains on one denominator, the true window media revenue of the actual plan, also in KPI units; and, descriptively, the distance between the model's and the oracle's spend split. Before the freeze, the true response is checked against independent calculations at 0.5x, 1.5x and mixed plans (the generators' own upstream transforms where they can hold the constants fixed). The allocation step runs after the primary outputs and diagnostics, under a deadline guard, with its own completion status; it cannot change a fit's acceptance or primary outcomes. The platforms' own budget optimizers are not run: their objectives, constraints and planning horizons differ, so a common optimizer keeps the comparison on the models' response estimates; native-optimizer workflows are a stated limitation. Allocation remains a secondary outcome; the primary outcomes are unchanged.

Report medians and tails, paired per-dataset differences, and uncertainty intervals across independent dataset seeds, separately by generator and size profile. The same draw viewed nationally and geographically is one underlying replicate. Channels, weeks and geographies do not multiply the independent sample size. With ten evaluation seeds, show individual results and broad uncertainty; avoid narrow significance or universal-superiority claims.

Accuracy comparisons use a clearly identified common successful subset, accompanied by all-attempt completion counts and failure reasons. Pairwise subsets may be added with their own denominators. An engine with no successful fits remains visible; do not drop it from the required comparison group and rename the survivors an all-platform comparison. Do not compare a two-pilot accuracy estimate against another platform's ten evaluation fits.

Timeouts are censored durations (at least 30 minutes without acceptable completion), not successful 30-minute fits. Separate numerical nonconvergence, timeout, memory limit, adapter error, unsupported input, unattempted and unexpanded states. Publish both conditional-on-success accuracy and coverage so survivor bias is visible. Weight generator/profile summaries equally if providing an aggregate; freeze weights before evaluation and retain disaggregated tables as the main evidence.

## 9. Implementation sequence and deliverables

1. **Isolate and freeze the draft design.** Create a dedicated configuration and dataset version such as `oss_laptop_v1`; record authorship, source commits/licenses, schema and development/evaluation seeds. Source-control this protocol before evaluation. Do not commit or modify unrelated work in the current repositories.
2. **Build generator adapters.** Export observed data and a separate scorer-only truth bundle. Test determinism, unique seed streams, dimensions, exact channel mapping (including channels 10–16), product mapping, time units, carryover initialization, aggregation and counterfactual accounting. Generate one validated draw for each family/profile before scaling generation.
3. **Audit fitting adapters in isolated environments.** Check population, spend/exposure units, control visibility, prior scaling, initialization and holdout isolation. Reconstruct predictions and interventions against native outputs. Make native CPU backends and calendar treatment explicit. Reuse only components that pass these audits.
4. **Implement the study runner.** Select the new configuration explicitly and propagate it to child processes. Derive paths from its version. Add process-tree memory monitoring, complete-iteration timing, the global budget ledger, per-cell screening decisions, immutable attempt IDs and resumable atomic results.
5. **Run development screens.** Serial, fixed balanced order, under the 18-hour sub-budget. Archive failures and timings, determine the evaluation roster and document development changes before freezing settings. Expand only on the evidence from this study's development screen.
6. **Run fresh evaluation replicates.** Execute only admitted cells, honor remaining runtime/memory budgets, and preserve every outcome. Do not increase the cap to obtain a preferred result. If the global cap interrupts evaluation, label incomplete blocks and do not present a full-study ranking.
7. **Score, review and publish artifacts.** Regenerate reports from current raw results, validate row counts and matched keys, and prepare a methods/results manuscript. Publish the protocol, patches, environment locks, reproducible seeds/data or generation instructions, result manifest, failures and scoring code, subject to source licenses. Publication is a separate later action.

Completion means a reproducible account of the planned scope, admitted scope, all attempts and excluded configurations, with conclusions limited to observed evidence. A defensible finding that a particular configuration is unsuitable for repeated iteration on this laptop is an acceptable result; failure to implement or validate its adapter is a separate limitation.
