# Open-source MMM study

Code, protocol and paper for *Open-source marketing mix models on each other's data: a pre-specified comparison of Meridian, PyMC-Marketing and Robyn* (Daren Brush, December 2026). The study compares Meridian, PyMC-Marketing and Robyn on synthetic data from Google, PyMC Labs and Meta generators.

**Read the paper on SSRN:** https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7808668

To cite it: Brush, Daren (2026). *Open-source marketing mix models on each other's data: a pre-specified comparison of Meridian, PyMC-Marketing and Robyn*. SSRN. https://doi.org/10.2139/ssrn.7808668

The protocol is `docs/open_source_mmm_study_plan_2026-09-29.md`. The synthetic datasets, ground truth and results are archived separately at https://doi.org/10.5281/zenodo.23817380.

## Contents

- `osstudy/`: study code: generator adapters, patches and audits, fitting adapters, scoring, allocation, reports and sensitivity analyses
- `frozen_adapters/`: the fitting adapters as they stood at the freeze, which reproduce the adapter fingerprints of the freeze record and of the evaluation fits (`tests/oss/test_frozen_adapters.py`); kept for audit and not imported by the study code
- `configs/`: the study configuration
- `docs/`: the protocol
- `envs/`: environment locks and the pinned generator source commits
- `tests/`: tests
- `paper/`: the source copy of the manuscript (`open-source-mmm-study.pdf`), its LaTeX source and the script that builds its tables and figures; the full record of the deviations from the protocol and of the changes after the freeze (`deviations-record.pdf`), which the paper's Appendix A gives as a table; and the supplement (`supplement.pdf`), with the sections and tables that the paper cites as Supplementary
- `scripts/oss_fetch_sources.sh`: fetches the generator sources at their pinned commits and applies the study's patches
- `scripts/pymc_geo_saturation_diagnostic.py`: the exploratory refits of one dataset behind the paper's finding on PyMC-Marketing's straight-line response curves (PyMC-Marketing environment; writes under the results tree's sensitivity/s5/)
- `scripts/true_marginal_returns.py`: the true marginal returns of the channels at the existing plan, behind the paper's explanation of the small achievable gain on Google data (study environment; writes the true_marginal_returns*.csv files under the results tree's sensitivity/)
- `scripts/pymc_national_bias_diagnostic.py`: the refits of the four Google media16 fits and the two prior variants behind the paper's diagnosis of the national media bias on Google data (PyMC-Marketing environment; writes under the results tree's diagnostics/pymc_national_bias/)
- `scripts/scoring_input_audit.py`: the read-only audit of every stored fit record's inputs to the scorer (prediction, channel and product keys against the truth bundles; settings variants against the roster), behind the paper's Appendix A; driver environment; writes scoring_input_audit.csv under the results tree
- `scripts/pymc_geo_totals_check.py`: the labelled check behind the paper's Appendix A item 19: refits of the 56 accepted geographic PyMC-Marketing evaluation fits at their frozen settings and seeds, reporting the convergence of their national totals and the sampler's tree-depth saturation, which the frozen adapter did not assess (PyMC-Marketing environment; writes under the results tree's sensitivity/s6/ and the s6_pymc_geo_totals*.csv files beside it)
- `scripts/pymc_geo_draws_check.py`: the later check named in the note to the same item: why those refits did not repeat the stored draws. Eleven fits of one dataset, each in a fresh process, varying Python's hash seed, the adapter files (released or frozen) and the state of PyTensor's cache of compiled code (driver environment, which starts each fit in the PyMC-Marketing environment; writes under the results tree's sensitivity/s6_draws/ and s6_draws_check.json beside it). Its last run rebuilds the cache as it stood before the frozen fit from the cache of the machine the study ran on, so that run cannot be repeated elsewhere
- `scripts/robyn_representatives_check.py`, with its R companions `scripts/robyn_representatives.R` and `scripts/robyn_representatives_lib.R`: the analysis behind the paper's Appendix A item 30 (S7): refits of Robyn's national model on the 30 reference evaluation datasets at the frozen settings and seed, keeping every cluster representative and not only the selected one (driver environment, with R as for the Robyn fits; writes under the results tree's sensitivity/s7/ and the s7_robyn_representatives*.csv files beside it)
- `scripts/revision_report.py`: the tables of the analyses added after the internal referee reviews, which the paper reports among its sensitivity analyses and, for the spend-share baseline, with its attribution results (Appendix A items 23 to 29): the intermediate convergence standard, the Monte Carlo error of the scored totals, the total media share each prior implies, Meridian's national model under five priors, five fitting seeds, the convergence of the scored totals of rejected fits, the spend-share baseline, and PyMC-Marketing's national model under a spend-share prior and its geographic model under the package's default pooling (driver environment; reads the stored results and the fit records of `python -m osstudy revision run` and `python -m osstudy revision pymc`, which are kept in their own trees with their own ledger under the results tree's revision/; writes CSV files there)
- `scripts/pymc_geo_per_capita_check.py`: the exploratory test behind the paper's Appendix A item 32: refits of PyMC-Marketing's geographic model on the ten Google reference evaluation datasets at the frozen settings and seed, with each geography's media and sales divided by its population (driver environment, which starts each fit in the PyMC-Marketing environment; writes under the results tree's exploration/pymc_geo_per_capita/, with a ledger of its own). Its verification repeats a run of `scripts/pymc_geo_draws_check.py` and, like that run, depends on the cache of the machine the study ran on
- `licenses/`: upstream license notices
- `LICENSE`: the license of the code (Apache-2.0)
- `NOTICE`: the copyright notice (Copyright 2026 ROMI AI, LLC)

## Get the artifacts

Download the files of the archive deposit at https://doi.org/10.5281/zenodo.23817380 into a directory of your choice:

| Archive | Contents | Files | Unpacked | Download |
|---|---|---:|---:|---:|
| `open-source-mmm-study-data.tar.gz` | Observed datasets (development and evaluation) | 576 | 83 MB | 34 MB |
| `open-source-mmm-study-truth.tar.gz` | Generator draws, parameters, audits and ground truth | 1,440 | 510 MB | 92 MB |
| `open-source-mmm-study-results.tar.gz` | Freeze record, development screens and repairs, fit records, attempt index, machine-time ledgers, runtime-exclusion records, scorecards, report tables, sensitivity analyses, the analyses added after the internal referee reviews (revision/) and the exploratory per-capita test (exploration/) | 2,024 | 219 MB | 34 MB |

The archives' SHA-256 checksums are:

```
6778b0267c13c21467c9d590d5b7c4c088689083a89e1aef33dc71df72bf0ae4  open-source-mmm-study-data.tar.gz
7016af14c493e7c46178b7796ad1d85add002204c70ae859081b514915822e7a  open-source-mmm-study-truth.tar.gz
834fd939a8616ff60a6e9db5209b8fdf9a2c052df9804ffeb9a8c8a52d4fa7d3  open-source-mmm-study-results.tar.gz
```

Check the download, then unpack the archives and check every unpacked file:

```sh
cd /path/to/artifacts
shasum -a 256 -c SHA256SUMS                 # or: sha256sum -c SHA256SUMS
for f in open-source-mmm-study-*.tar.gz; do tar xzf "$f"; done
shasum -a 256 -c contents.sha256 --quiet    # verifies all 4,040 unpacked files
```

Unpacking creates `data/`, `truth/` and `results/`. Rebuilding the paper's tables and figures needs all three archives. To fit models to the datasets without seeing the answers, unpack the data archive alone.

## Reproduce tables and figures from saved results

From this directory, create a Python 3.12 driver environment, install the study and point it at the unpacked artifacts:

```sh
python3.12 -m venv .venv-oss
.venv-oss/bin/python -m pip install -r envs/oss_laptop_v1/driver.lock.txt
.venv-oss/bin/python -m pip install 'pillow==13.0.0' 'setuptools==84.1.0'   # security updates, see below
.venv-oss/bin/python -m pip install -e '.[test]'
A=/path/to/artifacts                        # absolute path of the unpacked archives
export OSSTUDY_DATA="$A/data" OSSTUDY_TRUTH="$A/truth" OSSTUDY_RESULTS="$A/results"
.venv-oss/bin/python -m osstudy status
.venv-oss/bin/python -m pytest
.venv-oss/bin/python paper/build_assets.py
(cd paper && latexmk -pdf open-source-mmm-study.tex && latexmk -pdf supplement.tex && latexmk -pdf deviations-record.tex)
```

The tests need Git and R on the path, and R's jsonlite package: the tests of S7 run its R functions through `Rscript`. They need no engine. Paper building additionally requires LaTeX with latexmk and BibTeX. The supplement and the record of deviations are built after the paper, because they take its section, table, figure and finding numbers from the paper's build. The paper and the record cite the supplement by the numbers listed in `paper/supplement-numbers.tex`. The saved results suffice for the paper asset builder; no engine fits are needed.

## Rescore from the fit records

`python -m osstudy score` and `python -m osstudy report` recompute the scorecard and report tables from the fit records and the ground truth, and `python -m osstudy sensitivity report` does the same for the sensitivity analyses. `python scripts/revision_report.py` rebuilds the tables of the analyses added after the referee review (reported among the paper's sensitivity analyses and, for the spend-share baseline, with its attribution results) from the stored results and the fit records under the results tree's revision/; it runs no fit and writes only into revision/. The allocation check runs the PyMC Labs and Google generators' own transform code, so scoring also needs those two generator environments and the fetched sources (below). These commands write into the results tree and add their time to its ledger, so run them on a writable copy.

For S8, the rerun of Meridian with the settings suggested in the pre-publication review of its configuration, there are three levels:

- The paper's tables and figures are rebuilt from the shipped summaries, the four s8_*.csv files under the results tree's sensitivity/, as in the section above. No S8 command is needed.
- `python -m osstudy s8 summarize` recomputes those four files from the stored S8 fit records. It scores every record again, so it needs what scoring needs and a writable copy of the results, and it took about half an hour on the study's laptop.
- Fresh fits: `python -m osstudy s8 checks`, then `python -m osstudy s8 run`, with the Meridian environment of the next section. `checks` makes eight short verification fits; `run` makes the 210 evaluation fits in the recorded order, under S8's own cap of 105 machine-hours, and can be resumed. Both stamp each fit with the commit of the code, so they start only in a clone of this repository, with the code at the top of the repository and nothing uncommitted in osstudy/ or configs/; `run` also starts only on mains power and after the checks have passed. The shipped results hold all 210 fits. With the code and the configuration unchanged, `run` finds them and makes none; after a change to the configuration, the Meridian adapter or the code that launches a fit, it stops at the first of them. For fresh fits, use a copy of the results without `sensitivity/s8/`. `python -m osstudy s8 status` reports where a run stands.

## Rerun generators and models

Each environment is created in this directory from its lock in envs/oss_laptop_v1/ (Python 3.12.13 for every Python environment):

| Purpose | Environment | Lock |
| --- | --- | --- |
| Driver, scoring and Robyn's Nevergrad | `.venv-oss` | `driver.lock.txt` |
| Meridian fits | `.venv-oss-meridian` | `meridian.lock.txt` |
| PyMC-Marketing fits | `.venv-oss-pymc` | `pymc.lock.txt` |
| Robyn fits | site R 4.6.0 with Robyn 3.12.1 and prophet 1.1.7 | `r.lock.txt` |
| PyMC Labs generator | `.venv-oss-gen-pymc` | `gen-pymc.lock.txt` |
| Google generator | `.venv-oss-gen-google` | `gen-google.lock.txt` |
| Meta generator | `.r-lib-oss/` (siMMMulator, upstream and patched) | `sources.json` |

Install the R packages at the versions recorded in r.lock.txt, then run scripts/oss_fetch_sources.sh to fetch the pinned source commits, apply the supplied patches and install the Meta generator. The script installs siMMMulator's dependency msm only if it is missing, and then at CRAN's current version; the study used msm 1.8.2.

To regenerate the datasets, point `OSSTUDY_DATA` and `OSSTUDY_TRUTH` at empty directories and `OSSTUDY_RESULTS` at a writable copy of the archived results (generation checks the freeze record and adds its time to the ledger), then run `python -m osstudy generate --stage dev` and `python -m osstudy generate --stage eval`. On 2026-10-29, a fresh installation from these locks on macOS on Apple silicon, with msm 1.9, regenerated all 144 datasets: every data and truth file matched the archive byte for byte, apart from the time recorded in each `audit.json` (`audited_at`). The released generator has since changed one file: for the 48 PyMC Labs datasets, `params.json` now records each control's realized effect per unit by geography beside the preset value the archived files carry (decision D33); checked on one dataset (`pymclabs-reference-e01`), whose `panel.csv` and `contributions.csv` remained byte-identical.

The frozen evaluation must not be overwritten; use separate output roots for reruns and keep a copy of the frozen roster and configuration. `evaluate` refuses to dispatch unless the configuration's fingerprint, the settings every adapter reports it would run with (which an inherited `OSSTUDY_*` variable such as `OSSTUDY_QUICK` changes), the engine versions and the adapter code all match the freeze record; `fit --set` without `--development` still stores its result as the fit's primary result, so use it only on a separate results root. Each fit record keeps its configuration and adapter fingerprints, engine version and settings, and `osstudy.freeze.verify_fits` checks every archived record against the freeze: all 310 archived evaluation fits match it (the test suite runs this check whenever the frozen results are present). All tests marked slow need the corresponding fitting or generator environments and R libraries. The default test command runs the tests that use the driver environment.

## Security updates to the locked environments

The locks in envs/oss_laptop_v1/ record the package versions the study ran with on 2 October 2026 and are kept unchanged. Four of those versions have since received security advisories:

| Package | Locked | Fixed in | Environments | Advisory |
| --- | --- | --- | --- | --- |
| Pillow | 12.3.0 | 13.0.0 | all five Python environments | [GHSA-5x8w-8jj5-q52h](https://github.com/advisories/GHSA-5x8w-8jj5-q52h) (critical) |
| certifi | 2026.7.22 | 2026.10.18 | `.venv-oss-meridian`, `.venv-oss-gen-google` | [GHSA-6q48-6c7w-9gw2](https://github.com/advisories/GHSA-6q48-6c7w-9gw2) (critical) |
| filelock | 4.0.8 | 4.2.1 | `.venv-oss-pymc`, `.venv-oss-gen-pymc` | [GHSA-69hj-f68j-2879](https://github.com/advisories/GHSA-69hj-f68j-2879) (medium) |
| setuptools | 84.0.0 | 84.1.0 | all five Python environments | [GHSA-xmj3-9gf7-h52w](https://github.com/advisories/GHSA-xmj3-9gf7-h52w) (low, Windows only) |

After creating an environment from its lock, upgrade the affected packages:

```sh
.venv-oss/bin/python -m pip install 'pillow==13.0.0' 'setuptools==84.1.0'
.venv-oss-meridian/bin/python -m pip install 'pillow==13.0.0' 'certifi==2026.10.18' 'setuptools==84.1.0'
.venv-oss-gen-google/bin/python -m pip install 'pillow==13.0.0' 'certifi==2026.10.18' 'setuptools==84.1.0'
.venv-oss-pymc/bin/python -m pip install 'pillow==13.0.0' 'filelock==4.2.1' 'setuptools==84.1.0'
.venv-oss-gen-pymc/bin/python -m pip install 'pillow==13.0.0' 'filelock==4.2.1' 'setuptools==84.1.0'
```

The study's results were produced with the locked versions, and no fit was rerun with the upgraded ones. None of the four packages does the study's numerical work: they handle image files, supply the TLS trust store, lock PyTensor's compile directory and package Python code. The upgrades were checked on 5 November 2026 on macOS on Apple silicon. Every environment, installed from its lock and then upgraded, reports no dependency conflicts. The upgraded driver environment passes the default test command. Each of the other four imports its modelling packages and completes a short run: a small PyMC model sampled with the study's PyTensor setting, or a TensorFlow operation with Meridian imported. Advisories published after that date are not covered, and the R packages were not scanned.

## Known limitations of the released code

Found in a pre-release review and left as released, because these files are part of the adapter fingerprints the archived fit records and the freeze record carry; none affected a stored result, as far as was checked.

- `osstudy/engines/_diag.py` deviates from ArviZ in three cases (decision D35): the tail-ESS upper indicator is `s >= hi` where ArviZ uses `s <= hi`, which differs only at draws exactly equal to the 95% quantile and can differ a lot when many draws tie there; a single chain receives a finite R-hat where ArviZ returns NaN; and four to seven draws per chain give NaN ESS where ArviZ accepts them. Every Bayesian study fit ran 4 chains with at least 1,000 draws per chain, which rules out the last two cases. For the tie case, no material difference was observed in the checked refits (two PyMC-Marketing fits, one of which reproduced the stored diagnostics exactly while the other did not and so speaks only for its own draws); equivalence across all frozen fits was not established.
- The allocation step's deadline guard (`osstudy/engines/_common.py`) is heuristic (decision D34): the first sub-step starts without a reservation for its duration, later ones are admitted on twice the longest earlier one, and none runs under an enforced timeout, so a sub-step overrunning the per-fit deadline would lose the completed fit. In the study the step took at most 82 s with more than 1,100 s left when it began.
- Robyn's allocation response is computed inside `robyn.R`, before the primary outputs leave the R process, so that guard does not cover it (decision D31); the step took at most 0.04 s in the study. R's serializer also writes a one-week window as a scalar the adapter cannot ingest, so the configuration validator rejects training or test windows under two weeks when Robyn is configured.

## What is not included

The study's internal working notes (its decision log, interim findings and revision plans), console and machine-activity logs, and each fit attempt's raw output and memory samples are not published. The archived results keep the stored fit outputs and diagnostics, with each fit's runtime and peak memory, summary records of every attempt and the runtime-exclusion records. Material deviations from the protocol and analyses chosen after the results were seen are described in the paper (Appendix A and the sensitivity analyses), and `paper/deviations-record.pdf` gives every item of Appendix A in full. Code comments cite entries (D1 to D44) of the decision log; the original configuration and adapter fingerprints are retained in the archived fit records, and the adapter files they describe are in `frozen_adapters/`.

## Redactions

Personal paths are replaced with placeholders, and the identities of unrelated external processes in the runtime-exclusion records are generalized. Scientific outputs and numerical JSON fields are unchanged. The deposit's `release-manifest.json` records the source and original hash of every file in the archives and of every file in this repository except `README.md`, `.gitignore` and `licenses/README.md`, which were written for the release and have no source file.

## Licenses

The code is licensed under the Apache License 2.0 (`LICENSE`). The paper (the source, tables, figures and PDF in `paper/`, apart from `build_assets.py`) and the protocol in `docs/` are licensed under the Creative Commons Attribution 4.0 International license (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/), as are the datasets, ground truth and results in the archive deposit.

Generator sources are fetched at pinned commits and used under their own licenses (Apache-2.0 and MIT); their notices are in `licenses/`.
