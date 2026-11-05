"""Generator validation (protocol section 3), run before a dataset is admitted to any fit.

`audit_dataset` checks one dataset and returns a list of findings ({check, ok, detail}); a
dataset with a failed check is not fitted. The checks use the raw draw and the bundles only,
never a model estimate:

  structure       every product x geography x week present once, in the study calendar
  kpi             finite and positive everywhere
  media, spend    finite, non-negative; spend positive exactly where media is
  activity        every channel has media in at least MIN_ACTIVE_WEEKS training weeks of every
                  product and geography ("real channel activity")
  duplicates      no two media series of the draw are copies (|correlation| under EXACT_CORR), and
                  series that share neither channel nor market stay under DUPLICATE_CORR: they come
                  from separate random streams, so a higher value is an accidental copy of one
  contributions   finite, non-negative, one per product x geography x week x channel
  views           the written bundles of both views (observed, columns, actual, truth) equal, row by
                  row and column by column, the bundles computed here from the raw draw without the
                  writer's transform: KPI, media, spend, controls, contributions and window labels;
                  observed bundles carry no KPI outside the training window
  holdout         the observed test-window media and controls equal the raw draw's (the forecast
                  is conditional on them)
  truth           the exported contributions are recomputed independently, from the exported
                  generating parameters and the observed media alone, by a NumPy implementation of
                  the family's response written here (not the generator's code), and must agree
  counterfactual  the response that scores budget allocation (osstudy/allocation.py), evaluated at the
                  observed media, reproduces the exported contributions of every product, geography,
                  week and channel (for Meta from the exported daily inputs, every market)
  interventions   the same response at 0.5x, 1.5x and a mixed plan of the window media agrees with an
                  independent calculation from whole modified series (the generator's own upstream
                  transforms for PyMC Labs and Google, constants held fixed; a separate day-by-day
                  implementation for Meta), and the media before the window carries into it: the
                  calculation with that media at zero differs, and the response agrees with the one
                  that keeps it
  roi             the family's own published ROI figure is recomputed from the exports and compared
                  with the study's estimand (incremental revenue per spend dollar); a family whose
                  ROI is defined differently is reported with the relation, not equated
  determinism     regenerating the dataset from its key reproduces the raw draw byte for byte

`audit_seeds` checks that every dataset of the study has its own seed.
"""
from __future__ import annotations

import filecmp
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import bundle
from .config import ENVS, ROOT, Dataset, Study, child_env, load

MIN_ACTIVE_WEEKS = 5
DUPLICATE_CORR = 0.9      # between series from separate random streams
EXACT_CORR = 0.999        # between any two series: a copy
RTOL = 1e-6          # recomputed truth vs exported (the exports carry 10 significant digits)


def _finding(check, ok, detail=''):
    return {'check': check, 'ok': bool(ok), 'detail': detail}


# ---------------------------------------------------------------- independent response functions

def _geometric_adstock_unnormalised(x, alpha, l_max):
    """sum_{l < l_max} alpha^l x[t - l] (PyMC-Marketing geometric_adstock, normalize=False)."""
    out = np.zeros_like(x, dtype=float)
    for lag in range(l_max):
        out[lag:] += alpha ** lag * x[:len(x) - lag]
    return out


def _geometric_adstock_normalised(x, alpha, max_lag):
    """sum_{l <= max_lag} alpha^l x[t - l] / sum_{l <= max_lag} alpha^l (Meridian), zero history before week 0."""
    w = alpha ** np.arange(max_lag + 1)
    out = np.zeros_like(x, dtype=float)
    for lag in range(max_lag + 1):
        out[lag:] += w[lag] * x[:len(x) - lag]
    return out / w.sum()


def _hill(x, half, slope):
    x = np.asarray(x, float)
    with np.errstate(divide='ignore', invalid='ignore'):
        out = x ** slope / (x ** slope + half ** slope)
    return np.where(x > 0, out, 0.0)


def recompute_pymclabs(panel, params) -> pd.DataFrame:
    rows = []
    for (product, geo), g in panel.groupby(['product', 'geography']):
        g = g.sort_values('date')
        for ch, p in params['channels'][product].items():
            if ch == '_run':
                continue
            x = g[f'm_{ch}'].to_numpy(float)
            a = _geometric_adstock_unnormalised(x / x.max(), p['adstock']['alpha'], p['adstock']['l_max'])
            c = p['base_effectiveness'] * p['scale'] * _hill(a, p['saturation']['kappa'], p['saturation']['slope'])
            rows.append(pd.DataFrame({'product': product, 'geography': geo, 'date': g['date'].to_numpy(), 'channel': ch, 'recomputed': c}))
    return pd.concat(rows, ignore_index=True)


def recompute_google(panel, aux, params) -> pd.DataFrame:
    rows = []
    for product, pp in panel.groupby('product'):
        size = params['channels'][product]['_run']['size']
        uv = aux[aux['product'] == product].set_index(['geography', 'date'])['unit_value']
        for ch, p in params['channels'][product].items():
            if ch == '_run':
                continue
            per_capita = pp[f'm_{ch}'] / pp['population']
            scale = np.median(per_capita[per_capita > 0])
            for geo, g in pp.groupby('geography'):
                g = g.sort_values('date')
                x = (g[f'm_{ch}'] / g['population']).to_numpy(float) / scale
                h = _hill(_geometric_adstock_normalised(x, p['adstock']['alpha'], p['adstock']['max_lag']),
                          p['saturation']['ec'], p['saturation']['slope'])
                u = uv.reindex(pd.MultiIndex.from_product([[geo], g['date']])).to_numpy()
                c = size * g['population'].to_numpy() * u * p['beta_gm'][geo] * h
                rows.append(pd.DataFrame({'product': product, 'geography': geo, 'date': g['date'].to_numpy(), 'channel': ch, 'recomputed': c}))
    return pd.concat(rows, ignore_index=True)


def recompute_meta(study: Study, ds: Dataset, panel, contributions, params) -> tuple[list, dict]:
    """Re-run one market (the first product's first geography) through siMMMulator with its recorded
    seed and arguments, keeping step 6's daily table; recompute every channel's conversions in NumPy
    from the daily media, decay, saturation and conversion-rate columns; compare the weekly sums
    with the exported contributions, the package's own weekly table with ours, and its ROI formula
    with the study's estimand."""
    from .generators import meta
    runs = json.loads((bundle.raw_dir(study, ds) / 'runs.json').read_text())
    run = runs[0]
    product, geo = run['product'], run['geography']
    findings, roi = [], {}
    with tempfile.TemporaryDirectory(prefix='simmm_audit_') as tmp:
        out = Path(tmp) / 'daily.csv'
        meta.simulate([{'seed': run['seed'], 'params': run['params'], 'out': str(out), 'audit': True, 'weekly_check': True}])
        daily = pd.read_csv(out)
        s6 = pd.read_csv(out.with_name('daily.step6.csv'))
        s9 = pd.read_csv(out.with_name('daily.step9_weekly.csv'))
    p = run['params']
    chans = p['channels_impressions'] + p['channels_clicks']
    n_weeks = study.n_weeks
    worst, worst_week = 0.0, 0.0
    exported = contributions[(contributions['product'] == product) & (contributions['geography'] == geo)]
    for i, ch in enumerate(chans):
        kind = 'impressions' if ch in p['channels_impressions'] else 'clicks'
        x = daily[f'{kind}_{ch}'].to_numpy(float)
        a = np.zeros_like(x)
        for d in range(len(x)):
            a[d] = x[d] + (p['true_lambda_decay'][i] * a[d - 1] if d else 0.0)
        grid = np.linspace(a.min(), a.max(), 100)
        g = round(float(np.quantile(grid, p['gamma_saturation'][i])), 4)
        al = p['alpha_saturation'][i]
        conv = s6[f'cvr_{ch}_this_day'].to_numpy(float) * a * (a ** al / (a ** al + g ** al))
        scale = max(float(np.abs(daily[f'conv_{ch}']).max()), 1e-12)
        worst = max(worst, float(np.abs(conv - daily[f'conv_{ch}'].to_numpy(float)).max()) / scale)
        week = meta.weekly(pd.DataFrame({'c': conv}), n_weeks, ['c'])['c'].to_numpy() * p['revenue_per_conv']
        ex = exported[exported['channel'] == ch].sort_values('date')['contribution'].to_numpy()
        worst_week = max(worst_week, float(np.abs(week - ex).max()) / max(float(np.abs(ex).max()), 1e-12))
        # the package's ROI (step 8): (revenue per conversion - cost per conversion) / cost per conversion
        spend, convs = float(daily[f'spend_{ch}'].sum()), float(daily[f'conv_{ch}'].sum())
        upstream = (p['revenue_per_conv'] - spend / convs) / (spend / convs)
        roi[ch] = {'upstream_step8': upstream, 'study_estimand_all_days': convs * p['revenue_per_conv'] / spend}
    findings.append(_finding('truth', worst < RTOL and worst_week < RTOL,
                             f'{product} {geo}: daily conversions recomputed in NumPy, max relative deviation {worst:.1e}; '
                             f'weekly sums vs exported {worst_week:.1e}'))
    if p['error_std'] > 0:        # single-product draws use the package's own revenue
        kpi = panel[(panel['product'] == product) & (panel['geography'] == geo)].sort_values('date')['kpi'].to_numpy()
        ours = meta.weekly(daily, n_weeks, ['total_revenue'])['total_revenue'].to_numpy()
        dev = float(np.abs(ours - kpi).max() / np.abs(kpi).max())
        dev9 = float(np.abs(s9['total_revenue'].to_numpy()[:n_weeks] - kpi).max() / np.abs(kpi).max())
        findings.append(_finding('truth', dev < RTOL and dev9 < RTOL,
                                 f'weekly revenue: rerun vs exported {dev:.1e}; the package\'s step 9 weekly table vs ours {dev9:.1e}'))
    dev = max(abs(v['study_estimand_all_days'] - 1.0 - v['upstream_step8']) for v in roi.values())
    findings.append(_finding('roi', dev < 1e-9,
                             f'siMMMulator step 8 defines ROI as net (revenue - cost) / cost: study ROI = upstream + 1 '
                             f'(max deviation {dev:.1e}); the two are NOT the same quantity'))
    return findings, roi


# ---------------------------------------------------------------- the audit

def audit_dataset(ds: Dataset, study: Study | None = None, determinism: bool = True) -> list:
    study = study or load()
    spec = study.profiles[ds.profile]
    panel, contributions, params = bundle.read_raw(study, ds)
    channels, controls = bundle._columns(panel)
    weeks = study.weeks()
    window = dict(zip(weeks, study.window_of_week()))
    f = []

    n = spec['products'] * spec['geos'] * len(weeks)
    ok = (len(panel) == n and not panel.duplicated(bundle.KEY).any() and panel['geography'].nunique() == spec['geos']
          and panel['product'].nunique() == spec['products'] and sorted(panel['date'].unique()) == list(weeks)
          and len(channels) == spec['media'])
    f.append(_finding('structure', ok, f'{len(panel)} rows for {spec["products"]} x {spec["geos"]} x {len(weeks)}; {len(channels)} channels'))

    kpi = panel['kpi'].to_numpy(float)
    f.append(_finding('kpi', np.isfinite(kpi).all() and (kpi > 0).all(), f'min {kpi.min():.4g}'))

    m = panel[[f'm_{c}' for c in channels]].to_numpy(float)
    s = panel[[f's_{c}' for c in channels]].to_numpy(float)
    f.append(_finding('media, spend', np.isfinite(m).all() and np.isfinite(s).all() and (m >= 0).all() and (s >= 0).all()
                      and ((m > 0) == (s > 0)).all(), f'{(m == 0).mean():.1%} zero media cells'))

    train = panel[panel['date'].map(window) == 'train']
    active = (train[[f'm_{c}' for c in channels]] > 0).groupby([train['product'], train['geography']]).sum()
    f.append(_finding('activity', int(active.min().min()) >= MIN_ACTIVE_WEEKS,
                      f'fewest active training weeks of a channel in a product x geography: {int(active.min().min())} '
                      f'({active.min().idxmin()[2:]})'))

    wide = panel.pivot_table(index='date', columns=['product', 'geography'], values=[f'm_{c}' for c in channels])
    wide = wide.loc[:, wide.std() > 0]
    corr = np.abs(np.corrcoef(wide.to_numpy(float), rowvar=False))
    np.fill_diagonal(corr, 0.0)
    ch_, pr_, ge_ = (np.array(wide.columns.get_level_values(k)) for k in range(3))
    # series that share neither the channel nor the product x geography come from separate random
    # streams in every family; pairs within a channel share its national pattern, and pairs within
    # a market can share the generator's spend model (siMMMulator splits one campaign budget)
    unrelated = (ch_[:, None] != ch_[None, :]) & ((pr_[:, None] != pr_[None, :]) | (ge_[:, None] != ge_[None, :]))
    cross = np.where(unrelated, corr, 0.0)
    i, j = np.unravel_index(np.nanargmax(corr), corr.shape)
    a, b = np.unravel_index(np.nanargmax(cross), cross.shape)
    f.append(_finding('duplicates', np.nanmax(corr) < EXACT_CORR and np.nanmax(cross) < DUPLICATE_CORR,
                      f'largest |correlation| between two media series {np.nanmax(corr):.3f} ({wide.columns[i]} ~ {wide.columns[j]}); '
                      f'between unrelated series (other channel and other market or product) {np.nanmax(cross):.3f} '
                      f'({wide.columns[a]} ~ {wide.columns[b]})'))

    c = contributions['contribution'].to_numpy(float)
    ok = (np.isfinite(c).all() and (c >= 0).all() and len(contributions) == n * len(channels)
          and not contributions.duplicated(bundle.KEY + ['channel']).any())
    f.append(_finding('contributions', ok, f'{len(contributions)} records, min {c.min():.4g}'))

    # views: reconcile the written bundles against the raw draw, every row and column
    worst, at, leak = reconcile_views(study, ds)
    f.append(_finding('views', worst < 1e-8 and not leak, f'largest relative difference between a written bundle and the raw '
                      f'draw {worst:.1e} ({at}); KPI outside training in an observed bundle: {leak}'))

    vg, vn = bundle.views_of(study, ds)
    obs = pd.read_csv(study.data_dir / ds.key / vg / 'observed.csv', parse_dates=['date']).sort_values(bundle.KEY)
    raw_sorted = panel.sort_values(bundle.KEY)
    cols = [f'm_{ch}' for ch in channels] + [f'c_{k}' for k in controls]
    test = (obs['window'] == 'test').to_numpy()
    dev = float(np.abs(obs.loc[test, cols].to_numpy(float) - raw_sorted.loc[test, cols].to_numpy(float)).max()) if cols else 0.0
    scale = float(np.abs(raw_sorted.loc[test, cols].to_numpy(float)).max()) if cols else 1.0
    f.append(_finding('holdout', dev / scale < 1e-8, 'test-window media and controls as generated; test KPI withheld'))

    # truth: independent recomputation
    if ds.family == 'pymclabs':
        rec = recompute_pymclabs(panel, params)
    elif ds.family == 'google':
        aux = pd.read_csv(bundle.raw_dir(study, ds) / 'aux.csv', parse_dates=['date'])
        rec = recompute_google(panel, aux, params)
    else:
        rec = None
    if rec is not None:
        mrg = contributions.merge(rec, on=bundle.KEY + ['channel'], validate='one_to_one')
        dev = float((mrg['contribution'] - mrg['recomputed']).abs().max() / mrg['contribution'].abs().max())
        f.append(_finding('truth', len(mrg) == len(contributions) and dev < RTOL,
                          f'contributions recomputed in NumPy from exported parameters and observed media: max relative deviation {dev:.1e}'))
    from . import allocation
    try:
        dev = allocation.validate(study, ds)
        f.append(_finding('counterfactual', dev < RTOL, f'the allocation response at the observed media vs the exported contributions, '
                                                        f'every product, geography, week and channel: max relative deviation {dev:.1e}'))
    except (OSError, KeyError, ValueError) as e:
        f.append(_finding('counterfactual', False, f'{type(e).__name__}: {e}'))
    try:
        chk = allocation.check_interventions(study, ds)
        f.append(_finding('interventions', chk['max_rel_dev'] < RTOL and chk['matches_prior_observed'],
                          f'plans at 0.5x, 1.5x and mixed vs the independent calculation: max relative deviation '
                          f'{chk["max_rel_dev"]:.1e}; media before the window changes the window response by up to '
                          f'{chk["carryover_effect"]:.1%} and the response keeps it: {chk["matches_prior_observed"]}'))
    except (OSError, KeyError, ValueError, RuntimeError) as e:
        f.append(_finding('interventions', False, f'{type(e).__name__}: {e}'))
    # roi: the family's published figure against the study's estimand
    if ds.family == 'pymclabs':
        worst = 0.0
        for product, chs in params['channels'].items():
            up = chs['_run']['upstream_roas']
            sub = contributions[contributions['product'] == product].groupby(['geography', 'channel'])['contribution'].sum()
            sp = panel[panel['product'] == product].groupby('geography')[[f's_{c}' for c in channels]].sum()
            for (geo, ch), v in sub.items():
                worst = max(worst, abs(v / sp.loc[geo, f's_{ch}'] - up[geo][ch]) / up[geo][ch])
        f.append(_finding('roi', worst < RTOL, f'upstream roas_values (contribution / spend per region over all weeks) = '
                                               f'the study\'s estimand over the same span: max relative deviation {worst:.1e}'))
    elif ds.family == 'google':
        worst = 0.0
        for product, chs in params['channels'].items():
            sub = contributions[contributions['product'] == product].groupby('channel')['contribution'].sum()
            sp = panel[panel['product'] == product][[f's_{c}' for c in channels]].sum()
            for ch in channels:
                worst = max(worst, abs(sub[ch] / sp[f's_{ch}'] - chs[ch]['notebook_roi']) / chs[ch]['notebook_roi'])
        f.append(_finding('roi', worst < RTOL, f'the notebook\'s ground-truth ROI (incremental revenue / cost over all geos and '
                                               f'weeks) = the study\'s estimand over the same span: max relative deviation {worst:.1e}'))
    else:
        more, _ = recompute_meta(study, ds, panel, contributions, params)
        f += more

    if determinism:
        f.append(_determinism(ds, study))
    return f


def expected_bundles(study: Study, ds: Dataset) -> dict:
    """What the written bundles must contain, computed here from the raw draw without the writer's
    transform (bundle.to_view): view -> {'observed', 'columns', 'actual', 'truth'}. The geographic
    view is the raw panel; the national view sums KPI, population, media and spend over the
    geographies of a product and week and averages the controls, unweighted. Observed bundles
    carry KPI in the training window only; truth leaves out the initialization window."""
    panel, contributions, params = bundle.read_raw(study, ds)
    channels, controls = bundle._columns(panel)
    window = dict(zip(study.weeks(), study.window_of_week()))
    key = bundle.KEY
    out = {}
    for view in bundle.views_of(study, ds):
        if view.startswith('geo-'):
            vp, vc = panel.copy(), contributions.copy()
        else:
            agg = {'kpi': 'sum', 'population': lambda v: v.sum() if v.notna().any() else np.nan}
            agg.update({f'm_{c}': 'sum' for c in channels}, **{f's_{c}': 'sum' for c in channels}, **{f'c_{c}': 'mean' for c in controls})
            vp = panel.groupby(['product', 'date'], sort=True).agg(agg).reset_index()
            vp.insert(1, 'geography', 'national')
            vp = vp[panel.columns.tolist()]
            vc = contributions.groupby(['product', 'date', 'channel'], sort=True)['contribution'].sum().reset_index()
            vc.insert(1, 'geography', 'national')
            vc = vc[contributions.columns.tolist()]
        vp.insert(3, 'window', vp['date'].map(window))
        observed = vp.copy()
        observed.loc[observed['window'] != 'train', 'kpi'] = np.nan
        if observed['population'].isna().all():
            observed = observed.drop(columns='population')
        cell = ['product', 'geography', 'channel', 'window']
        spend = vp.melt(id_vars=key + ['window'], value_vars=[f's_{c}' for c in channels], var_name='channel', value_name='spend')
        spend['channel'] = spend['channel'].str[2:]
        vc['window'] = vc['date'].map(window)
        truth = (vc.groupby(cell)['contribution'].sum().to_frame()
                 .join(spend.groupby(cell)['spend'].sum(), how='outer').reset_index())
        out[view] = {
            'observed': observed.sort_values(key).reset_index(drop=True),
            'actual': vp[key + ['window', 'kpi']].sort_values(key).reset_index(drop=True),
            'truth': truth[truth['window'] != 'init'].reset_index(drop=True),
            'columns': {'dataset': ds.key, 'family': ds.family, 'profile': ds.profile, 'view': view, 'channels': channels,
                        'controls': controls, 'media_unit': {c: params['channels'][params['products'][0]][c]['media_unit'] for c in channels},
                        'products': sorted(vp['product'].unique()), 'geographies': sorted(vp['geography'].unique()),
                        'has_population': 'population' in observed.columns,
                        'weeks': {w: [d.strftime('%Y-%m-%d') for d, k in window.items() if k == w] for w in ('init', 'train', 'test')}}}
    return out


def reconcile_views(study: Study, ds: Dataset) -> tuple[float, str, bool]:
    """The written bundles of every view against expected_bundles: every file, row and column
    (observed.csv, columns.json, actual.csv, truth.csv). Returns the largest relative difference of
    a numeric column (scaled by the column's largest magnitude; a text column or a missing-value
    pattern that differs counts as 1), where it is, and whether an observed bundle carries KPI
    outside the training window."""
    worst, at, leak = 0.0, 'none', False
    for view, built in expected_bundles(study, ds).items():
        files = {'observed': pd.read_csv(study.data_dir / ds.key / view / 'observed.csv', parse_dates=['date']),
                 'actual': pd.read_csv(study.truth_dir / ds.key / view / 'actual.csv', parse_dates=['date']),
                 'truth': pd.read_csv(study.truth_dir / ds.key / view / 'truth.csv')}
        leak |= bool(files['observed'].loc[files['observed']['window'] != 'train', 'kpi'].notna().any())
        if json.loads((study.data_dir / ds.key / view / 'columns.json').read_text()) != built['columns']:
            worst, at = 1.0, f'{view}/columns.json'
        for name, written in files.items():
            expected = built[name]
            if list(written.columns) != list(expected.columns) or len(written) != len(expected):
                worst, at = 1.0, f'{view}/{name}.csv: columns or rows'
                continue
            key = [c for c in ('product', 'geography', 'channel', 'date', 'window') if c in written.columns]
            written, expected = (d.sort_values(key).reset_index(drop=True) for d in (written, expected))
            for col in written.columns:
                a, b = written[col], expected[col]
                if pd.api.types.is_numeric_dtype(b):
                    if not a.isna().equals(b.isna()):
                        dev = 1.0
                    else:
                        dev = float(np.nanmax(np.abs(a.to_numpy(float) - b.to_numpy(float)) / max(np.nanmax(np.abs(b.to_numpy(float))), 1e-12)))
                else:
                    dev = 0.0 if a.equals(b) else 1.0
                if dev > worst:
                    worst, at = dev, f'{view}/{name}.csv {col}'
    return worst, at, leak


def generate_raw(ds: Dataset, study: Study, truth_root: Path | None = None) -> subprocess.CompletedProcess:
    """Run the family's adapter for one dataset in its own environment, under the study's configuration."""
    fam = study.families[ds.family]
    env = child_env(OSSTUDY_CONFIG=study.path, **({'OSSTUDY_TRUTH': truth_root} if truth_root else {}))
    return subprocess.run([str(ENVS[fam['env']]), '-m', fam['adapter'], ds.key], cwd=ROOT, env=env, capture_output=True, text=True)


def _determinism(ds: Dataset, study: Study) -> dict:
    with tempfile.TemporaryDirectory(prefix='osstudy_regen_') as tmp:
        proc = generate_raw(ds, study, Path(tmp))
        if proc.returncode != 0:
            return _finding('determinism', False, f'regeneration failed: {proc.stderr[-300:]}')
        again = Path(tmp) / study.version / ds.key / 'raw'
        first = bundle.raw_dir(study, ds)
        names = sorted(p.name for p in first.iterdir())
        _, mismatch, errors = filecmp.cmpfiles(first, again, names, shallow=False)
    return _finding('determinism', not mismatch and not errors, f'regenerated {len(names)} raw files; differing: {mismatch + errors or "none"}')


def audit_seeds(study: Study | None = None) -> dict:
    study = study or load()
    seeds = {ds.key: study.dataset_seed(ds) for stage in ('dev', 'eval') for ds in study.datasets(stage)}
    return _finding('seeds', len(set(seeds.values())) == len(seeds), f'{len(seeds)} datasets, {len(set(seeds.values()))} distinct seeds')
