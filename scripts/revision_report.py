"""Tables of the revisions after the referee reviews (docs/oss_laptop_v1/decisions.md D38 to D44).

Reads the frozen results, the sensitivity summaries and the revision trees
(results/<version>/revision/<name>/<version>/, written by osstudy/revision.py); writes CSVs to
results/<version>/revision/. Nothing here runs a fit or changes a stored result, and every table is
post hoc. A part whose inputs do not exist yet is skipped and says so.

  intermediate_fits.csv, intermediate_counts.csv, intermediate_accuracy_<group>.csv
        D40: the 460 evaluation fits (frozen and practitioner tree) judged by the intermediate
        convergence standard (INTERMEDIATE) on their stored diagnostics, with the frozen and the
        practitioner verdicts beside it, and the accuracy tables on that standard's common
        accepted subsets, built by the report's own function
  mc_error_stored.csv
        D40, tier 2: R-hat and ESS of the scored totals where they are already stored (the S1
        refits of Meridian's evaluation fits; the S6 refits of PyMC-Marketing's geographic fits)
  mc_error_approx.csv
        D40, tier 3: for every accepted Bayesian fit of the frozen evaluation, the approximate
        Monte Carlo error of its training-window channel totals, interval width / 3.29 / sqrt(ESS),
        summed over channels, as % of the true media effect and in points of sales
  mc_error_exact.csv
        D38, tier 1: the Monte Carlo error the revision's fits stored, in the same units, with
        the tier-3 approximation on the same fits for comparison
  prior_predictive.csv
        D38: prior total media share of the training window against the true share
  prior_sensitivity_fits.csv, prior_sensitivity_summary.csv
        D38: every fit of the five prior settings and the frozen fits, and per cell and setting the
        medians and the paired differences from the matched baseline, over all fits and (D42)
        over the datasets where both fits were accepted
  prior_sensitivity_ordering.csv
        D41: under each prior setting, Meridian's contribution error beside PyMC-Marketing's and
        Robyn's national models on the same datasets, and beside an estimate of zero
  seeds_fits.csv, seeds_datasets.csv, seeds_summary.csv
        D39: every fitting-seed fit, the spread within each dataset, and per cell the within- and
        between-dataset spread and the verdict changes
  rejected_totals.csv
        D43: for every Meridian evaluation fit, from its S1 refit: R-hat and ESS of the scored totals,
        whether they meet the frozen thresholds, and which monitored variables do not
  spend_share_baseline.csv, spend_share_split.csv
        D43: per evaluation dataset, the misallocation of crediting channels in proportion to spend;
        per brand-level evaluation fit, the distance of its estimated split from the truth and from
        spend shares
  robyn_selection.csv
        D43: the Robyn fit records by recorded selection rule
  pymc_prior_predictive.csv, pymc_sensitivity_fits.csv, pymc_sensitivity_summary.csv
        D44: PyMC-Marketing's national model under the documented spend-share prior and its
        geographic model under the package's default pooling, beside their baselines: the prior
        total media share, every fit, and per cell and setting the medians, the allocation
        outcomes and the paired differences from the baseline
  hours.csv
        D37: machine-hours per revision tree, and split between the first and the second revision

    .venv-oss/bin/python scripts/revision_report.py
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from osstudy import report as rep, results, revision, scoring          # noqa: E402
from osstudy.config import Cell, Dataset, Fit, Study, load             # noqa: E402

INTERMEDIATE = {'rhat_max': 1.05, 'ess_bulk_min': 100, 'ess_tail_min': 100, 'divergences_max': 0}      # D40
Z90 = 3.29                                                             # width of a normal 90% interval in standard deviations
ERR = ['train_contrib_err_media', 'train_contrib_err_kpi', 'train_media_err', 'train_media_err_rel', 'train_misallocation']


def _score(study: Study, fit: Fit, res: dict) -> dict:
    """The attribution metrics of a completed fit, whatever its verdict (the allocation step is not scored here)."""
    light = {**res, 'engine': {k: v for k, v in res['engine'].items() if k != 'response'}}
    return {k: v for k, v in scoring.score_fit(study, fit, light).items() if k.startswith(('train_', 'test_'))}


def _true_share(study: Study, fit: Fit) -> float:
    """True total media contribution of the training window as % of its KPI (products averaged, as the scorer does)."""
    truth, actual = scoring._truth(study, fit.dataset, study.view_of(fit.cell.configuration))
    t = truth[truth['window'] == 'train'].groupby('product')['contribution'].sum()
    a = actual[actual['window'] == 'train'].groupby('product')['kpi'].sum()
    return float((100 * t / a).mean())


def _row(fit: Fit) -> dict:
    c = fit.cell
    return {'cell': c.key, 'family': c.family, 'profile': c.profile, 'configuration': c.configuration, 'platform': c.platform,
            'dataset': fit.dataset.key, 'seed_index': fit.dataset.index, 'settings_variant': fit.variant}


# ---------------------------------------------------------------- D40: intermediate standard

def intermediate(study: Study, out: Path) -> list:
    pf = pd.read_csv(revision.frozen_dir(study) / 'sensitivity' / 'practitioner_fits.csv')
    raw = copy.deepcopy(study.raw)
    raw['acceptance']['bayesian'] = dict(INTERMEDIATE)
    rule = Study(raw, study.path)
    trees = {True: revision.frozen_dir(study) / 'sensitivity' / 'practitioner' / study.version, False: revision.frozen_dir(study)}
    verdicts, whys = [], []
    for r in pf.to_dict('records'):
        fit = Fit(Cell.parse(r['cell']), Dataset.parse(r['dataset']), r['settings_variant'])
        res = revision.read_at(trees[r.get('analysis') == 'practitioner'], fit)
        v, why = results.verdict(rule, res)
        verdicts.append(v)
        whys.append(why)
    ev = pf.rename(columns={'verdict': 'verdict_practitioner_rule'})
    ev['verdict'], ev['why_intermediate'] = verdicts, whys
    nested = ((~ev['strict_accepted']) | (ev['verdict'] == 'accepted')).all() and ((ev['verdict'] != 'accepted') | (ev['verdict_practitioner_rule'] == 'accepted')).all()
    if not nested:
        raise SystemExit('the three standards are not nested on the stored diagnostics; check before reporting')
    ev.to_csv(out / 'intermediate_fits.csv', index=False)
    paths = [out / 'intermediate_fits.csv']
    counts = ev.groupby(['family', 'profile', 'configuration'], sort=False).agg(
        fits=('dataset', 'size'), strict=('strict_accepted', 'sum'), intermediate=('verdict', lambda v: int((v == 'accepted').sum())),
        practitioner=('verdict_practitioner_rule', lambda v: int((v == 'accepted').sum()))).reset_index()
    counts.to_csv(out / 'intermediate_counts.csv', index=False)
    paths.append(out / 'intermediate_counts.csv')
    rng = np.random.default_rng(20261109)
    for gname, members in rep.GROUPS.items():
        a, _ = rep.group_tables(ev, study, gname, members, rng)
        if len(a):
            a.to_csv(out / f'intermediate_accuracy_{gname}.csv', index=False)
            paths.append(out / f'intermediate_accuracy_{gname}.csv')
    b = ev[ev['platform'] != 'robyn']
    print(f"intermediate standard: of {len(ev)} fits ({len(b)} Bayesian), accepted {int(ev['strict_accepted'].sum())} strict, "
          f"{int((ev['verdict'] == 'accepted').sum())} intermediate, {int((ev['verdict_practitioner_rule'] == 'accepted').sum())} practitioner")
    return paths


# ---------------------------------------------------------------- D40 and D38: Monte Carlo error of the scored totals

def _approx_units(study: Study, fit: Fit, res: dict, ess_by_model: dict | None = None) -> dict:
    """Tier 3 on one fit: sum over channels of width / Z90 / sqrt(ESS) for the training-window totals,
    as % of the true media effect and in points of sales; products averaged with equal weights."""
    truth, actual = scoring._truth(study, fit.dataset, study.view_of(fit.cell.configuration))
    totals = pd.DataFrame(res['engine']['totals'])
    totals = totals[totals['window'] == 'train']
    d = res['engine']['diagnostics']
    models = d.get('models') or {}
    rows = []
    for product, g in totals.groupby('product'):
        m = models.get(product, d)
        ess = (ess_by_model or {}).get(product) or float(m['ess_bulk_min'])
        width = (pd.to_numeric(g['hi']) - pd.to_numeric(g['lo'])).to_numpy(float)
        approx = float((width / Z90 / np.sqrt(ess)).sum())
        tm = float(truth[(truth['product'] == product) & (truth['window'] == 'train')]['contribution'].sum())
        kpi = float(actual[(actual['product'] == product) & (actual['window'] == 'train')]['kpi'].sum())
        rows.append({'approx_pct_media': 100 * approx / tm, 'approx_pts_sales': 100 * approx / kpi, 'ess_used': ess})
    return pd.DataFrame(rows).mean().to_dict()


def _stored_ess(study: Study) -> tuple[pd.DataFrame, dict]:
    """Tier 2: per fit, R-hat and ESS of the scored totals from the S1 refits (Meridian) and the S6 refits
    (PyMC-Marketing's geographic fits); and, per fit key, the bulk ESS of the training totals per model."""
    rows, ess = [], {}
    s1 = revision.frozen_dir(study) / 'sensitivity' / 's1' / study.version / 'fits' / 'eval'
    for p in sorted(s1.glob('*/*/*/*.json')):
        res = json.loads(p.read_text())
        if res['run']['status'] != 'ok':
            continue
        per = {name: m.get('per_variable') or {} for name, m in res['engine']['diagnostics']['models'].items()}
        if not all('contribution_train' in v for v in per.values()):
            continue
        key = res['run']['fit']
        ess[key] = {name: v['contribution_train']['ess_bulk_min'] for name, v in per.items()}
        both = [v[w] for v in per.values() for w in ('contribution_train', 'contribution_test')]
        rows.append({'source': 'S1 refit (reproduces the frozen fit)', 'fit': key, 'cell': res['run']['cell'], 'dataset': res['run']['dataset'],
                     'totals_rhat_max': max(v['rhat_max'] for v in both), 'totals_ess_bulk_min': min(v['ess_bulk_min'] for v in both),
                     'totals_ess_tail_min': min(v['ess_tail_min'] for v in both)})
    s6 = revision.frozen_dir(study) / 'sensitivity' / 's6_pymc_geo_totals.csv'
    if s6.exists():
        t = pd.read_csv(s6)
        for r in t.to_dict('records'):
            rows.append({'source': 'S6 refit (not the frozen draws)', 'fit': r['fit'], 'cell': r['cell'], 'dataset': r['dataset'],
                         'totals_rhat_max': r['totals_rhat_max'], 'totals_ess_bulk_min': r['totals_ess_bulk_min'],
                         'totals_ess_tail_min': r['totals_ess_tail_min']})
            ess[r['fit']] = {'all': r['totals_ess_bulk_min']}
    return pd.DataFrame(rows), ess


def mc_error(study: Study, out: Path) -> list:
    stored, ess = _stored_ess(study)
    stored.to_csv(out / 'mc_error_stored.csv', index=False)
    paths = [out / 'mc_error_stored.csv']
    sc = pd.read_csv(revision.frozen_dir(study) / 'scorecard.csv')
    acc = sc[(sc['stage'] == 'eval') & (sc['verdict'] == 'accepted') & (sc['platform'] != 'robyn')]
    rows = []
    for r in acc.to_dict('records'):
        fit = Fit(Cell.parse(r['cell']), Dataset.parse(r['dataset']), r['settings_variant'])
        res = revision.read_at(revision.frozen_dir(study), fit)
        rows.append({**_row(fit), 'ess_source': 'scored totals (tier 2)' if fit.key in ess else 'fit minimum',
                     **_approx_units(study, fit, res, ess.get(fit.key)),
                     'train_contrib_err_media': r['train_contrib_err_media'], 'train_contrib_err_kpi': r['train_contrib_err_kpi']})
    pd.DataFrame(rows).to_csv(out / 'mc_error_approx.csv', index=False)
    paths.append(out / 'mc_error_approx.csv')
    # tier 1: the revision's fits
    rows = []
    for name in sorted(p.name for p in revision.root(study).iterdir() if p.is_dir() and p.name.startswith(('prior_m', 'seed'))):
        for p in sorted((revision.tree_dir(study, name) / 'fits').glob('*/*/*/*/*.json')):
            res = json.loads(p.read_text())
            if res['run']['status'] != 'ok':
                continue
            d = res['engine']['diagnostics']
            models = d.get('models') or {'all': d}
            if not all('mcse_totals' in m for m in models.values()):
                continue
            run = res['run']
            fit = Fit(Cell.parse(run['cell']), Dataset.parse(run['dataset']), run.get('settings_variant', 'base'))
            truth, actual = scoring._truth(study, fit.dataset, study.view_of(fit.cell.configuration))
            totals = pd.DataFrame(res['engine']['totals'])
            per = []
            for product, m in models.items():
                mt = m['mcse_totals']['train']
                mt = mt.get(product, mt) if 'channels' not in mt else mt          # PyMC-Marketing nests by product
                tm = float(truth[(truth['product'] == product) & (truth['window'] == 'train')]['contribution'].sum())
                kpi = float(actual[(actual['product'] == product) & (actual['window'] == 'train')]['kpi'].sum())
                g = totals[(totals['product'] == product) & (totals['window'] == 'train')].set_index('channel')
                exact = {ch: v['mcse'] for ch, v in mt['channels'].items() if v['mcse'] is not None}
                width = (pd.to_numeric(g['hi']) - pd.to_numeric(g['lo']))
                pv = (m.get('per_variable') or {}).get('contribution_train') or {}
                ratio_fit = [float(width[ch]) / Z90 / np.sqrt(float(m['ess_bulk_min'])) / e for ch, e in exact.items() if e > 0]
                ratio_tot = [float(width[ch]) / Z90 / np.sqrt(float(pv['ess_bulk_min'])) / e for ch, e in exact.items() if e > 0] if pv.get('ess_bulk_min') else []
                per.append({'exact_pct_media': 100 * sum(exact.values()) / tm, 'exact_pts_sales': 100 * sum(exact.values()) / kpi,
                            'exact_sum_pct_media': 100 * mt['sum']['mcse'] / tm if mt['sum']['mcse'] is not None else np.nan,
                            'exact_sum_pts_sales': 100 * mt['sum']['mcse'] / kpi if mt['sum']['mcse'] is not None else np.nan,
                            'ess_mean_min': min(v['ess_mean'] for v in mt['channels'].values() if v['ess_mean'] is not None),
                            'approx_over_exact_fit_ess_median': float(np.median(ratio_fit)) if ratio_fit else np.nan,
                            'approx_over_exact_fit_ess_min': min(ratio_fit) if ratio_fit else np.nan,
                            'approx_over_exact_fit_ess_max': max(ratio_fit) if ratio_fit else np.nan,
                            'approx_over_exact_totals_ess_median': float(np.median(ratio_tot)) if ratio_tot else np.nan,
                            'approx_over_exact_totals_ess_min': min(ratio_tot) if ratio_tot else np.nan,
                            'approx_over_exact_totals_ess_max': max(ratio_tot) if ratio_tot else np.nan})
            rows.append({'tree': name, **_row(fit), 'verdict': results.verdict(study, res)[0], **pd.DataFrame(per).mean().to_dict()})
    if rows:
        pd.DataFrame(rows).to_csv(out / 'mc_error_exact.csv', index=False)
        paths.append(out / 'mc_error_exact.csv')
    else:
        print('mc_error_exact.csv: no revision fit with stored Monte Carlo error yet')
    return paths


# ---------------------------------------------------------------- D38: prior-predictive shares and the prior sensitivity

def prior_predictive(study: Study, out: Path) -> list:
    rows = []
    for fit in revision.prior_predictive_fits(study):
        res = revision.read_at(revision.tree_dir(study, 'prior_predictive'), fit)
        if res is None or res['run']['status'] != 'ok':
            continue
        pp = res['engine']['prior_predictive']
        s = pd.DataFrame([m['total_media_share'] for m in pp.values()]).mean()
        rows.append({**_row(fit), 'draws': int(next(iter(pp.values()))['draws']), **{f'prior_share_{k}': 100 * float(v) for k, v in s.items()},
                     'true_share': _true_share(study, fit)})
    if not rows:
        print('prior_predictive.csv: no prior-predictive run yet')
        return []
    pd.DataFrame(rows).to_csv(out / 'prior_predictive.csv', index=False)
    return [out / 'prior_predictive.csv']


def _fit_row(study: Study, fit: Fit, res: dict) -> dict:
    v, why = results.verdict(study, res)
    row = {**_row(fit), 'status': res['run']['status'], 'verdict': v, 'why': why, 'runtime_min': res['run']['runtime_s'] / 60.0}
    d = (res.get('engine') or {}).get('diagnostics') or {}
    row.update({k: d.get(k) for k in ('rhat_max', 'ess_bulk_min', 'ess_tail_min', 'divergences')})
    if res['run']['status'] == 'ok':
        row.update(_score(study, fit, res))
        row['true_share'] = _true_share(study, fit)
        row['estimated_share'] = row['true_share'] + row['train_media_err']
    return row


def prior_sensitivity(study: Study, out: Path) -> list:
    rows = []
    n = int(study.raw['stages']['eval'])
    for label, mean, sd in (('frozen', np.nan, np.nan),) + revision.PRIOR_SETTINGS:
        d = revision.frozen_dir(study) if label == 'frozen' else revision.tree_dir(study, f'prior_{label}')
        for cell_key, variant in revision.PRIOR_CELLS:
            for k in range(1, n + 1):
                fit = revision._prior_fit(cell_key, variant, k)
                res = revision.read_at(d, fit)
                if res is not None and res['run']['status'] != 'void_sleep':
                    rows.append({'setting': label, 'prior_mean': mean, 'prior_sd': sd, **_fit_row(study, fit, res)})
    f = pd.DataFrame(rows)
    if not (f['setting'] != 'frozen').any():
        print('prior_sensitivity_*.csv: no prior-sensitivity fit yet')
        return []
    f.to_csv(out / 'prior_sensitivity_fits.csv', index=False)
    metrics = ERR + ['estimated_share']
    base = f[f['setting'] == revision.BASELINE[0]].set_index(['cell', 'dataset'])
    base_accepted = base.index[base['verdict'] == 'accepted']
    summary = []
    for (cell, setting), g in f.groupby(['cell', 'setting'], sort=False):
        done = g[g['status'] == 'ok']
        row = {'cell': cell, 'setting': setting, 'prior_mean': g['prior_mean'].iloc[0], 'prior_sd': g['prior_sd'].iloc[0], 'fits': len(g),
               'completed': len(done), 'accepted': int((g['verdict'] == 'accepted').sum()), 'true_share': done['true_share'].median(),
               **{f'{m}_median': done[m].median() for m in metrics}}
        paired = done.set_index(['cell', 'dataset']).join(base[metrics], rsuffix='_base', how='inner')
        row['paired_datasets'] = len(paired)
        for m in metrics:
            diff = (paired[m] - paired[f'{m}_base']).dropna()
            row.update({f'{m}_diff_median': diff.median(), f'{m}_diff_min': diff.min(), f'{m}_diff_max': diff.max()})
        # D42: the same difference on the datasets where both the default-prior fit and this fit were accepted
        both = paired[(paired['verdict'] == 'accepted') & paired.index.isin(base_accepted)]
        diff = (both['estimated_share'] - both['estimated_share_base']).dropna()
        row.update({'accepted_pairs': len(diff), 'estimated_share_diff_accepted_median': diff.median(),
                    'estimated_share_diff_accepted_min': diff.min(), 'estimated_share_diff_accepted_max': diff.max(),
                    'divergences_median': g['divergences'].median(), 'divergences_max': g['divergences'].max(), 'rhat_max_max': g['rhat_max'].max()})
        summary.append(row)
    pd.DataFrame(summary).to_csv(out / 'prior_sensitivity_summary.csv', index=False)
    _prior_ordering(study, f).to_csv(out / 'prior_sensitivity_ordering.csv', index=False)
    return [out / 'prior_sensitivity_fits.csv', out / 'prior_sensitivity_summary.csv', out / 'prior_sensitivity_ordering.csv']


def _prior_ordering(study: Study, f: pd.DataFrame) -> pd.DataFrame:
    """D41: Meridian's contribution error under each prior setting beside the other platforms' national
    models on the same datasets (every completed fit, as the practitioner analysis scored it), and the
    number of datasets on which it is below 100%, the error of an estimate of zero."""
    m = 'train_contrib_err_media'
    pf = pd.read_csv(revision.frozen_dir(study) / 'sensitivity' / 'practitioner_fits.csv')
    rows = []
    for (cell, setting), g in f[(f['setting'] != 'frozen') & (f['status'] == 'ok')].groupby(['cell', 'setting'], sort=False):
        mer = g.set_index('dataset')[m].dropna()
        for other in ('pymc/national', 'robyn/national'):
            o = pf[(pf['family'] == g['family'].iloc[0]) & (pf['profile'] == g['profile'].iloc[0]) & (pf['configuration'] == other)]
            j = pd.concat([mer.rename('meridian'), o.set_index('dataset')[m].rename('other')], axis=1, join='inner').dropna()
            rows.append({'cell': cell, 'setting': setting, 'other': other, 'datasets': len(j),
                         'meridian_median': j['meridian'].median(), 'other_median': j['other'].median(),
                         'meridian_lower': int((j['meridian'] < j['other']).sum()),
                         'meridian_fits': len(mer), 'meridian_below_100': int((mer < 100).sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- D39: fitting seeds

def seeds(study: Study, out: Path) -> list:
    sources = {'frozen': revision.frozen_dir(study), 'practitioner': revision.frozen_dir(study) / 'sensitivity' / 'practitioner' / study.version}
    rows = []
    for cell_key, variant, source in revision.SEED_CELLS:
        cell = Cell.parse(cell_key)
        for k in revision.SEED_DATASETS:
            fit = Fit(cell, Dataset(cell.family, cell.profile, 'eval', k), variant)
            for seed in revision.SEEDS:
                d = sources[source] if seed == 1 and source != 'new' else revision.tree_dir(study, f'seed{seed}')
                res = revision.read_at(d, fit)
                if res is not None and res['run']['status'] != 'void_sleep':
                    rows.append({'fitting_seed': seed, 'seed1_source': source, **_fit_row(study, fit, res)})
    f = pd.DataFrame(rows)
    if not len(f) or f['fitting_seed'].max() < 2:
        print('seeds_*.csv: no fitting-seed fit yet')
        return []
    f.to_csv(out / 'seeds_fits.csv', index=False)
    per_ds, per_cell = [], []
    for (cell, ds), g in f.groupby(['cell', 'dataset'], sort=False):
        done = g[g['status'] == 'ok']
        per_ds.append({'cell': cell, 'dataset': ds, 'seeds': len(g), 'completed': len(done), 'accepted': int((g['verdict'] == 'accepted').sum()),
                       'verdicts_differ': g['verdict'].nunique() > 1,
                       **{f'{m}_{s}': getattr(done[m], s)() for m in ERR for s in ('mean', 'min', 'max')},
                       **{f'{m}_range': done[m].max() - done[m].min() for m in ERR}})
    pds = pd.DataFrame(per_ds)
    pds.to_csv(out / 'seeds_datasets.csv', index=False)
    for cell, g in pds.groupby('cell', sort=False):
        per_cell.append({'cell': cell, 'datasets': len(g), 'fits': int(g['seeds'].sum()), 'accepted': int(g['accepted'].sum()),
                         'datasets_verdicts_differ': int(g['verdicts_differ'].sum()),
                         **{f'{m}_within_median_range': g[f'{m}_range'].median() for m in ERR},
                         **{f'{m}_within_max_range': g[f'{m}_range'].max() for m in ERR},
                         **{f'{m}_between_range': g[f'{m}_mean'].max() - g[f'{m}_mean'].min() for m in ERR},
                         **{f'{m}_mean': g[f'{m}_mean'].mean() for m in ERR}})
    pd.DataFrame(per_cell).to_csv(out / 'seeds_summary.csv', index=False)
    return [out / 'seeds_fits.csv', out / 'seeds_datasets.csv', out / 'seeds_summary.csv']


# ---------------------------------------------------------------- D43: reporting from the stored results

SECOND_REVISION_FROM = '2026-11-10T17:00:00+00:00'      # ledger entries from here on belong to D44 (its development attempts included)
STRICT = {'rhat_max': 1.01, 'ess_bulk_min': 400.0, 'ess_tail_min': 400.0}      # the frozen thresholds, for the scored totals
TOTALS = ('contribution_train', 'contribution_test')


def _fails(v: dict) -> bool:
    return v['rhat_max'] is not None and (v['rhat_max'] > STRICT['rhat_max'] or v['ess_bulk_min'] < STRICT['ess_bulk_min']
                                           or v['ess_tail_min'] < STRICT['ess_tail_min'])


def rejected_totals(study: Study, out: Path) -> list:
    """Every Meridian evaluation fit, from its S1 refit (which reproduced the frozen fit and stored
    per-variable diagnostics): the diagnostics of the scored totals, whether they meet the frozen
    thresholds, and the monitored variables that do not (the totals themselves aside)."""
    sc = pd.read_csv(revision.frozen_dir(study) / 'scorecard.csv')
    ev = sc[(sc['stage'] == 'eval') & (sc['platform'] == 'meridian')].set_index(['cell', 'dataset'])
    rows = []
    s1 = revision.frozen_dir(study) / 'sensitivity' / 's1' / study.version / 'fits' / 'eval'
    for p in sorted(s1.glob('*/*/*/*.json')):
        res = json.loads(p.read_text())
        if res['run']['status'] != 'ok':
            continue
        models = res['engine']['diagnostics']['models']
        per = {name: m.get('per_variable') or {} for name, m in models.items()}
        if not all(w in v for v in per.values() for w in TOTALS):
            continue
        frozen = ev.loc[(res['run']['cell'], res['run']['dataset'])]
        totals = [v[w] for v in per.values() for w in TOTALS]
        failing = sorted({name for v in per.values() for name, x in v.items() if name not in TOTALS and _fails(x)})
        worst = {k: sorted({m['worst'][k].split('[')[0] for m in models.values()}) for k in ('rhat_max', 'ess_bulk_min')}
        rows.append({'cell': res['run']['cell'], 'dataset': res['run']['dataset'], 'verdict': frozen['verdict'], 'why': frozen['why'],
                     'divergences': int(sum(m['divergences'] for m in models.values())),
                     'monitored_scalars_model_min': int(min(m['n_scalars'] for m in models.values())),
                     'monitored_scalars_model_max': int(max(m['n_scalars'] for m in models.values())),
                     'totals_rhat_max': max(v['rhat_max'] for v in totals), 'totals_ess_bulk_min': min(v['ess_bulk_min'] for v in totals),
                     'totals_ess_tail_min': min(v['ess_tail_min'] for v in totals), 'totals_meet_strict': not any(_fails(v) for v in totals),
                     'failing_variables': ';'.join(failing), 'worst_rhat_variable': ';'.join(worst['rhat_max']),
                     'worst_ess_variable': ';'.join(worst['ess_bulk_min'])})
    f = pd.DataFrame(rows)
    assert (f['divergences'] == [int(ev.loc[(c, ds), 'divergences']) for c, ds in zip(f['cell'], f['dataset'])]).all()
    f.to_csv(out / 'rejected_totals.csv', index=False)
    r = f[f['verdict'] != 'accepted']
    print(f"scored totals of Meridian's rejected evaluation fits: {int(r['totals_meet_strict'].sum())} of {len(r)} meet the frozen thresholds; "
          f"{int((r['totals_meet_strict'] & (r['divergences'] == 0)).sum())} of those without divergent transitions")
    return [out / 'rejected_totals.csv']


def _split_distance(a: pd.Series, b: pd.Series) -> float:
    """The scorer's misallocation between two splits over the same channels: half the summed absolute difference of shares, points."""
    a, b = a.sort_index(), b.sort_index()
    assert a.index.equals(b.index)
    return float(50 * np.abs(a / a.sum() - b / b.sum()).sum())


def spend_share(study: Study, out: Path) -> list:
    """Per evaluation dataset of the three brand-level profiles: the misallocation of a split in
    proportion to spend. Per brand-level evaluation fit: the distance of its estimated split from the
    truth (the scorecard's misallocation, recomputed and checked) and from spend shares."""
    sc = pd.read_csv(revision.frozen_dir(study) / 'scorecard.csv')
    ev = sc[(sc['stage'] == 'eval') & (sc['profile'] != 'product')]
    base, fits = {}, []
    for r in ev.to_dict('records'):
        fit = Fit(Cell.parse(r['cell']), Dataset.parse(r['dataset']), r['settings_variant'])
        truth, _ = scoring._truth(study, fit.dataset, study.view_of(fit.cell.configuration))
        t = truth[truth['window'] == 'train'].groupby('channel')[['contribution', 'spend']].sum()
        b = _split_distance(t['spend'], t['contribution'])
        assert abs(base.setdefault(r['dataset'], b) - b) < 1e-6          # the same in every view of a dataset, up to the files' rounding
        res = revision.read_at(revision.frozen_dir(study), fit)
        tot = pd.DataFrame(res['engine']['totals'])
        e = tot[tot['window'] == 'train'].groupby('channel')['contribution'].sum().reindex(t.index)
        vs_truth = _split_distance(e, t['contribution'])
        assert pd.isna(r['train_misallocation']) or abs(vs_truth - r['train_misallocation']) < 1e-6, fit.key      # the scorecard scores accepted fits only
        fits.append({**_row(fit), 'verdict': r['verdict'], 'split_vs_truth': vs_truth, 'split_vs_spend': _split_distance(e, t['spend']),
                     'spend_vs_truth': b, 'beats_spend_share': bool(vs_truth < b)})
    b = pd.DataFrame([{'dataset': k, 'family': k.split('-')[0], 'profile': k.split('-')[1], 'spend_vs_truth': v} for k, v in sorted(base.items())])
    b.to_csv(out / 'spend_share_baseline.csv', index=False)
    pd.DataFrame(fits).to_csv(out / 'spend_share_split.csv', index=False)
    return [out / 'spend_share_baseline.csv', out / 'spend_share_split.csv']


def robyn_selection(study: Study, out: Path) -> list:
    """Robyn's fit records by the selection rule they recorded, per results tree."""
    root = revision.frozen_dir(study)
    trees = {'frozen': root / 'fits', 'practitioner': root / 'sensitivity' / 'practitioner' / study.version / 'fits',
             'S4': root / 'sensitivity' / 's4' / study.version / 'fits',
             **{f'revision {p.parent.parent.name}': p for p in sorted(revision.root(study).glob(f'*/{study.version}/fits'))}}
    rows = []
    for name, d in trees.items():
        for p in sorted(d.glob('*/*/*/robyn__*/*.json')) if d.exists() else []:
            res = json.loads(p.read_text())
            for model, m in ((res.get('engine') or {}).get('diagnostics') or {}).get('models', {}).items():
                rows.append({'tree': name, 'stage': res['run']['stage'], 'fit': res['run']['fit'], 'model': model, 'selection_rule': m.get('selection_rule')})
    f = pd.DataFrame(rows)
    f.groupby(['tree', 'stage', 'selection_rule'], dropna=False).agg(models=('fit', 'size'), fits=('fit', 'nunique')).reset_index().to_csv(out / 'robyn_selection.csv', index=False)
    print(f"Robyn selection rules recorded: {f['selection_rule'].value_counts(dropna=False).to_dict()} (models) over "
          f"{len(f.drop_duplicates(['tree', 'fit']))} fit records in {f['tree'].nunique()} trees")
    return [out / 'robyn_selection.csv']


# ---------------------------------------------------------------- D44: PyMC-Marketing's priors and geographic pooling

ALLOC = ['alloc_gain_true_pct', 'alloc_gain_predicted_pct', 'alloc_gain_realized_pct', 'alloc_regret_pct', 'alloc_gain_predicted_abs',
         'alloc_base_model', 'alloc_capture_pct']


def _alloc(study: Study, fit: Fit, res: dict) -> dict:
    """The allocation outcomes of a completed fit whose allocation step completed, as the scorer computes them."""
    if res['run']['status'] != 'ok' or ((res['engine'].get('response') or {}).get('status') != 'ok'):
        return {}
    s = scoring.score_fit(study, fit, res)
    out = {k: s.get(k) for k in ALLOC}
    if out.get('alloc_base_model'):
        out['alloc_gain_predicted_own_pct'] = 100 * out['alloc_gain_predicted_abs'] / out['alloc_base_model']      # D43
    return out


def _bends(res: dict) -> dict:
    """The bend of the saved response curves, as in the paper's finding on straight-line response curves (sensitivity._curve_bend): its median over the non-zero curves."""
    from osstudy import sensitivity
    resp = (res.get('engine') or {}).get('response') or {}
    if resp.get('status') != 'ok':
        return {}
    grid = np.asarray(resp['grid'], float)
    idx = [int(np.flatnonzero(np.isclose(grid, m))[0]) for m in sensitivity.S5_MULTIPLIERS]
    b = [sensitivity._curve_bend(np.asarray(c['values'], float)[idx]) for c in resp['curves'] if c['values'][-1] > 0]
    b = [x for x in b if np.isfinite(x)]
    return {'bend_median': float(np.median(b)), 'bend_min': float(min(b)), 'bend_max': float(max(b)), 'curves': len(b)} if b else {}


def _mcse(study: Study, fit: Fit, res: dict) -> dict:
    """The Monte Carlo standard error of the scored training-window totals of a brand-level fit that stored it
    (decisions.md D44), in points of sales: summed over the channels, as in mc_error, and of the total itself."""
    d = (res.get('engine') or {}).get('diagnostics') or {}
    models = d.get('models') or {'all': d}
    if len(models) != 1 or not all('mcse_totals' in m for m in models.values()):
        return {}
    (product, m), = models.items()
    mt = m['mcse_totals']['train']
    mt = mt.get(product, mt) if 'channels' not in mt else mt
    _, actual = scoring._truth(study, fit.dataset, study.view_of(fit.cell.configuration))
    kpi = float(actual[(actual['product'] == product) & (actual['window'] == 'train')]['kpi'].sum())
    exact = [v['mcse'] for v in mt['channels'].values() if v['mcse'] is not None]
    return {'mcse_channels_pts_sales': 100 * sum(exact) / kpi,
            'mcse_total_pts_sales': 100 * mt['sum']['mcse'] / kpi if mt['sum']['mcse'] is not None else np.nan}


def _pymc_sources(study: Study) -> list:
    """(analysis, cell, variant, setting, [directories searched in order]) for D44's fits and their baselines."""
    frozen = revision.frozen_dir(study)
    out = []
    for cell_key, variant, source in revision.PYMC_PRIOR_CELLS:
        base = [frozen] if revision._pymc_baseline_source(study, cell_key, source) == 'frozen' else \
            [revision.tree_dir(study, 'pymc_default'), revision.tree_dir(study, 'seed1')]
        out.append(('national prior', cell_key, variant, 'default', base))
        out.append(('national prior', cell_key, variant, 'spend_share', [revision.tree_dir(study, 'pymc_spend_share')]))
    cell_key, variant = revision.PYMC_GEO_CELL
    out.append(('geographic pooling', cell_key, variant, 'shared_shape', [frozen]))
    out.append(('geographic pooling', cell_key, variant, 'per_cell', [revision.tree_dir(study, 'pymc_geo_per_cell')]))
    return out


PYMC_BASELINE = {'national prior': 'default', 'geographic pooling': 'shared_shape'}
PYMC_METRICS = ERR + ['estimated_share', 'alloc_gain_predicted_pct', 'alloc_gain_realized_pct', 'alloc_gain_predicted_own_pct', 'alloc_regret_pct',
                      'bend_median']


def pymc_sensitivity(study: Study, out: Path) -> list:
    paths = []
    # the prior total media share under each prior, first evaluation dataset of each national cell
    rows = []
    for cell_key, variant, _ in revision.PYMC_PRIOR_CELLS:
        fit = revision._prior_fit(cell_key, variant, 1)
        for setting, d, f in (('default', revision.tree_dir(study, 'prior_predictive'), Fit(fit.cell, fit.dataset)),      # D38 ran these at base settings
                              ('spend_share', revision.tree_dir(study, 'pymc_prior_predictive'), fit)):
            res = revision.read_at(d, f)
            if res is None or res['run']['status'] != 'ok':
                continue
            pp = res['engine']['prior_predictive']
            s = pd.DataFrame([m['total_media_share'] for m in pp.values()]).mean()
            rows.append({**_row(fit), 'setting': setting, 'draws': int(next(iter(pp.values()))['draws']),
                         **{f'prior_share_{k}': 100 * float(v) for k, v in s.items()}, 'true_share': _true_share(study, fit)})
    if rows:
        pd.DataFrame(rows).to_csv(out / 'pymc_prior_predictive.csv', index=False)
        paths.append(out / 'pymc_prior_predictive.csv')
    rows = []
    n = int(study.raw['stages']['eval'])
    for analysis, cell_key, variant, setting, dirs in _pymc_sources(study):
        for k in range(1, n + 1):
            fit = revision._prior_fit(cell_key, variant, k)
            res = next((r for r in (revision.read_at(d, fit) for d in dirs) if r is not None and r['run']['status'] != 'void_sleep'), None)
            if res is None:
                continue
            row = {'analysis': analysis, 'setting': setting, **_fit_row(study, fit, res), **_alloc(study, fit, res), **_bends(res),
                   **_mcse(study, fit, res)}
            d = (res.get('engine') or {}).get('diagnostics') or {}
            row['tree_depth_saturated'] = d.get('tree_depth_saturated')
            rows.append(row)
    f = pd.DataFrame(rows)
    if not len(f) or not f['setting'].isin(['spend_share', 'per_cell']).any():
        print('pymc_sensitivity_*.csv: no fit of D44 yet')
        return paths
    f.to_csv(out / 'pymc_sensitivity_fits.csv', index=False)
    metrics = [m for m in PYMC_METRICS if m in f.columns]
    summary = []
    for (analysis, cell), gc in f.groupby(['analysis', 'cell'], sort=False):
        base = gc[gc['setting'] == PYMC_BASELINE[analysis]].set_index('dataset')
        base_accepted = base.index[base['verdict'] == 'accepted']
        for setting, g in gc.groupby('setting', sort=False):
            done = g[g['status'] == 'ok']
            row = {'analysis': analysis, 'cell': cell, 'setting': setting, 'fits': len(g), 'completed': len(done),
                   'accepted': int((g['verdict'] == 'accepted').sum()), 'true_share': done['true_share'].median(),
                   **{f'{m}_median': done[m].median() for m in metrics},
                   'worse_pct': 100 * float((done['alloc_gain_realized_pct'].dropna() < 0).mean()) if done['alloc_gain_realized_pct'].notna().any() else np.nan,
                   'alloc_fits': int(done['alloc_gain_realized_pct'].notna().sum()),
                   'achievable_median': done['alloc_gain_true_pct'].median(),
                   'divergences_median': g['divergences'].median(), 'divergences_max': g['divergences'].max(), 'rhat_max_max': g['rhat_max'].max(),
                   'ess_bulk_min_min': g['ess_bulk_min'].min()}
            paired = done.set_index('dataset').join(base[metrics], rsuffix='_base', how='inner')
            row['paired_datasets'] = len(paired)
            both = paired[(paired['verdict'] == 'accepted') & paired.index.isin(base_accepted)]
            row['accepted_pairs'] = len(both)
            for m in metrics:
                diff = (paired[m] - paired[f'{m}_base']).dropna()
                row.update({f'{m}_diff_median': diff.median(), f'{m}_diff_min': diff.min(), f'{m}_diff_max': diff.max()})
                da = (both[m] - both[f'{m}_base']).dropna()
                row.update({f'{m}_diff_accepted_median': da.median(), f'{m}_diff_accepted_min': da.min(), f'{m}_diff_accepted_max': da.max()})
            row['lower_error'] = int(((paired['train_contrib_err_media'] - paired['train_contrib_err_media_base']).dropna() < 0).sum())
            summary.append(row)
    pd.DataFrame(summary).to_csv(out / 'pymc_sensitivity_summary.csv', index=False)
    return paths + [out / 'pymc_sensitivity_fits.csv', out / 'pymc_sensitivity_summary.csv']


def main() -> None:
    study = load()
    out = revision.root(study)
    out.mkdir(parents=True, exist_ok=True)
    paths = intermediate(study, out) + mc_error(study, out) + prior_predictive(study, out) + prior_sensitivity(study, out) + seeds(study, out)
    paths += rejected_totals(study, out) + spend_share(study, out) + robyn_selection(study, out) + pymc_sensitivity(study, out)
    h = revision.hours(study)
    entries = [e for p in sorted(revision.root(study).glob(f'*/{study.version}/ledger.jsonl')) for e in results.read_jsonl(p)]
    second = sum(e['seconds'] for e in entries if e['recorded_at'] >= SECOND_REVISION_FROM) / 3600.0
    pd.DataFrame([{'tree': k, 'hours': v} for k, v in h.items()]
                 + [{'tree': 'first revision (D37 to D39)', 'hours': sum(h.values()) - second}, {'tree': 'second revision (D44)', 'hours': second},
                    {'tree': 'total', 'hours': sum(h.values())}]).to_csv(out / 'hours.csv', index=False)
    for p in paths + [out / 'hours.csv']:
        print(f'wrote {p.relative_to(revision.FROZEN_RESULTS)}')


if __name__ == '__main__':
    main()
