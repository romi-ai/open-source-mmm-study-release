"""Score every fit against the truth, identically for every platform (protocol section 8).

One scorecard row per fit (cell x dataset): its status and verdict, the complete iteration time,
peak memory and CPU use, and, for accepted fits, the metrics below. A fit that was not accepted
has no metrics: a timeout is a censored duration, never a 30-minute fit, and nothing is zero-filled.

Estimand. A channel's contribution in a window is the KPI (revenue) the channel's whole media
history adds to that window (truth: osstudy/bundle.py; estimate: the adapter's removal
contribution). ROI = contribution in the window / spend in the window.

Metrics, per window w in (train, test); a product panel is scored per product and the product
values averaged with equal weights (its channels are product-specific, so there is no
cross-product channel total):

  prediction (the test window is a forecast conditional on its media and controls)
    <w>_mape              mean |fitted - actual| / actual of the NATIONAL weekly KPI, %
    <w>_nrmse             RMSE of the national weekly KPI / its mean, %
    <w>_geo_mape          the same MAPE per geography, averaged (geographic configurations only)
  effect recovery
    <w>_media_err         (sum of estimated - sum of true contributions) / KPI, points of total KPI (signed)
    <w>_media_err_rel     the same / sum of true contributions, % of the true media effect (signed)
    <w>_contrib_err_kpi   sum over channels |estimated - true| / KPI, %
    <w>_contrib_err_media sum over channels |estimated - true| / sum of true contributions, %
    <w>_misallocation     half the sum over channels of |estimated - true| share of media, points:
                          the share of the media effect attributed to the wrong channels
    <w>_roi_mdape         median over channels of |estimated - true| ROI / true ROI, %; channels
                          under scoring.roi_min_spend_share of the window's spend are left out
                          (the near-zero denominator rule), their number recorded (<w>_roi_n)
    <w>_roi_rank          Spearman correlation of estimated and true channel ROI
  uncertainty (Bayesian platforms; blank where the workflow exports no interval: a capability
  limitation, not zero coverage)
    <w>_coverage          share of channels whose true contribution is inside the interval, %
    <w>_width             median interval width / true contribution, %
  local recovery (geographic configurations only; a national model has no local estimate)
    <w>_geo_contrib_err_media  sum over geography x channel |estimated - true| / sum of true, %
    <w>_geo_roi_mdape     median over geography x channel cells (same spend rule, within the cell's
                          geography) of the ROI error, %
    <w>_geo_coverage      interval coverage over the cells, %
  budget allocation (osstudy/allocation.py), for fits whose allocation step completed (alloc_status
  ok; failed and skipped_deadline are counted, never scored, and never change the fit's verdict)
    alloc_regret_pct, alloc_capture_pct, alloc_gain_true_pct, alloc_gain_realized_pct,
    alloc_gain_predicted_pct, alloc_level_ratio, the gains and baselines in KPI units (*_abs,
    alloc_base_*), alloc_share_dist (descriptive), alloc_oracle_refine_pct, and the counts
    alloc_products, alloc_products_flagged, alloc_capture_products

Iteration time: runtime_min is the complete iteration as measured (protocol section 7);
runtime_ex_alloc_min leaves out the time the adapter spent computing the allocation response
(added after the screen; the screen's pilots did not compute it), so it is the like-for-like
counterpart of the pilot times. runtime_flagged marks a fit that ran at least partly off AC power
or beside another CPU-bound workload (its own record, or `off_ac_attempts`); its accuracy stands, its time is not a measurement under
the protocol's conditions, and runtime_timed_min, the column every runtime summary uses, is blank
for it (decisions.md D13).
"""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy import stats

from . import allocation, results, screen
from .config import VARIANTS, WINDOWS, Cell, Dataset, Fit, Study, load


def _truth(study: Study, ds: Dataset, view: str):
    d = study.truth_dir / ds.key / view
    return pd.read_csv(d / 'truth.csv'), pd.read_csv(d / 'actual.csv')


def _channel_metrics(est: pd.DataFrame, tru: pd.DataFrame, kpi: float, min_share: float, prefix: str) -> dict:
    """est: channel, contribution, lo, hi; tru: channel, contribution, spend; one row per channel
    (or per geography x channel cell, when `prefix` says so)."""
    on = [c for c in ('geography', 'channel') if c in est.columns and c in tru.columns]
    kt, ke = set(map(tuple, tru[on].to_numpy())), set(map(tuple, est[on].to_numpy()))
    if kt != ke:
        raise ValueError(f'estimated contributions do not match the truth\'s {"/".join(on)} keys: '
                         f'{len(kt - ke)} missing, {len(ke - kt)} unexpected (e.g. {sorted(ke - kt)[:3] or sorted(kt - ke)[:3]})')
    m = tru.merge(est, on=on, suffixes=('_true', '_est'), validate='one_to_one')         # and no duplicate key on either side
    t, e, sp = m['contribution_true'].to_numpy(float), m['contribution_est'].to_numpy(float), m['spend'].to_numpy(float)
    out = {}
    abs_err = np.abs(e - t).sum()
    out[f'{prefix}contrib_err_media'] = 100 * abs_err / t.sum()
    if prefix == '':
        out['media_err'] = 100 * (e.sum() - t.sum()) / kpi                     # points of total KPI
        out['media_err_rel'] = 100 * (e.sum() - t.sum()) / t.sum()             # % of the true media contribution
        out['contrib_err_kpi'] = 100 * abs_err / kpi
        out['misallocation'] = 50 * np.abs(e / e.sum() - t / t.sum()).sum() if e.sum() > 0 else np.nan
    if 'geography' in m.columns and prefix:
        share = sp / m.groupby('geography')['spend'].transform('sum').to_numpy(float)
    else:
        share = sp / sp.sum()
    ok = (share >= min_share) & (sp > 0) & (t > 0)
    roi_t, roi_e = t[ok] / sp[ok], e[ok] / sp[ok]
    out[f'{prefix}roi_mdape'] = 100 * float(np.median(np.abs(roi_e - roi_t) / roi_t)) if ok.any() else np.nan
    out[f'{prefix}roi_n'] = int(ok.sum())
    if prefix == '':
        out['roi_rank'] = float(stats.spearmanr(roi_e, roi_t).statistic) if ok.sum() > 2 and len(set(roi_e)) > 1 else np.nan
    lo, hi = m['lo'].to_numpy(float), m['hi'].to_numpy(float)
    if np.isfinite(lo).all() and np.isfinite(hi).all():
        out[f'{prefix}coverage'] = 100 * float(np.mean((t >= lo) & (t <= hi)))
        pos = t > 0
        out[f'{prefix}width'] = 100 * float(np.median((hi[pos] - lo[pos]) / t[pos])) if pos.any() else np.nan
    else:
        out[f'{prefix}coverage'] = out[f'{prefix}width'] = np.nan
    return out


def _require_same_keys(expected: pd.DataFrame, got: pd.DataFrame, key: list, where: str) -> None:
    """`got` carries each key of `expected` exactly once: a missing or unexpected key (a geography,
    a week, a channel, a product the truth does not have) or a duplicate row fails the scoring,
    where a join would drop or ignore it silently and score the rest."""
    if got.duplicated(key).any():
        raise ValueError(f'{where}: {int(got.duplicated(key).sum())} duplicate rows on {"/".join(key)}')
    ka, kg = set(map(tuple, expected[key].to_numpy())), set(map(tuple, got[key].to_numpy()))
    if ka != kg:
        raise ValueError(f'{where}: {"/".join(key)} keys do not match the truth: {len(ka - kg)} missing, {len(kg - ka)} unexpected '
                         f'(e.g. {sorted(ka - kg)[:2] or sorted(kg - ka)[:2]})')


def heldout_prediction(engine: dict) -> bool:
    """Whether the record holds a held-out prediction. Every record does, except one that says it
    does not: S8's Meridian models hold the training weeks only (decisions.md D50), and the adapter
    then writes engine['heldout_prediction'] = {'computed': False, ...}."""
    return (engine.get('heldout_prediction') or {}).get('computed') is not False


def _require_complete(fit, truth: pd.DataFrame, actual: pd.DataFrame, fitted: pd.DataFrame, totals: pd.DataFrame, cells: pd.DataFrame,
                      heldout: bool = True) -> None:
    """Per window, over every product at once (before the scorer splits by the truth's products, which
    would hide a product the truth does not have): the fitted values cover the actual product x
    geography x week cells, the totals the truth's product x channel cells and the cells its
    product x geography x channel cells, each exactly once. With `heldout` False (a record that
    says its held-out prediction was not computed) the test weeks must have no fitted value at
    all; the training weeks' fitted values and both windows' totals and cells are required as ever."""
    for w in WINDOWS:
        tw, aw = truth[truth['window'] == w], actual[actual['window'] == w]
        if w == 'test' and not heldout:
            if len(fitted[fitted['window'] == w]):
                raise ValueError(f'{fit.key}: the record says the held-out prediction was not computed, and holds '
                                 f"{len(fitted[fitted['window'] == w])} fitted values of the test weeks")
        else:
            _require_same_keys(aw, fitted[fitted['window'] == w], ['product', 'geography', 'date'], f'{fit.key}: fitted, {w}')
        _require_same_keys(tw[['product', 'channel']].drop_duplicates(), totals[totals['window'] == w], ['product', 'channel'], f'{fit.key}: totals, {w}')
        _require_same_keys(tw, cells[cells['window'] == w], ['product', 'geography', 'channel'], f'{fit.key}: cells, {w}')


def score_fit(study: Study, fit: Fit, result: dict) -> dict:
    """Metrics of one accepted fit."""
    view = study.view_of(fit.cell.configuration)
    truth, actual = _truth(study, fit.dataset, view)
    engine = result['engine']
    totals = pd.DataFrame(engine['totals'])
    cells = pd.DataFrame(engine['cells'])
    fitted = pd.DataFrame(engine['fitted'])
    for df in (totals, cells):
        for c in ('lo', 'hi'):
            df[c] = pd.to_numeric(df[c], errors='coerce')
    min_share = float(study.raw['scoring']['roi_min_spend_share'])
    geographic = view.startswith('geo-')
    heldout = heldout_prediction(engine)      # False only for S8's records (decisions.md D50): their test prediction metrics stay empty
    _require_complete(fit, truth, actual, fitted, totals, cells, heldout)
    products = sorted(truth['product'].unique())
    per_product = []
    for product in products:
        row = {}
        for w in WINDOWS:
            tru = truth[(truth['product'] == product) & (truth['window'] == w)]
            act = actual[(actual['product'] == product) & (actual['window'] == w)]
            fit_w = fitted[(fitted['product'] == product) & (fitted['window'] == w)]
            nat_a = act.groupby('date')['kpi'].sum().sort_index()
            a = nat_a.to_numpy(float)
            predicted = heldout or w != 'test'
            if predicted:
                nat_f = fit_w.groupby('date')['fitted'].sum().sort_index()
                if list(nat_a.index) != list(nat_f.index):
                    raise ValueError(f'{fit.key}: fitted weeks differ from the actual weeks ({w}, {product})')
                f = nat_f.to_numpy(float)
                row[f'{w}_mape'] = 100 * float(np.mean(np.abs(f - a) / a))
                row[f'{w}_nrmse'] = 100 * float(np.sqrt(np.mean((f - a) ** 2)) / a.mean())
            kpi = float(a.sum())
            nat_t = tru.groupby('channel')[['contribution', 'spend']].sum().reset_index()
            est = totals[(totals['product'] == product) & (totals['window'] == w)][['channel', 'contribution', 'lo', 'hi']]
            row.update({f'{w}_{k}': v for k, v in _channel_metrics(est, nat_t, kpi, min_share, '').items()})
            if geographic:
                if predicted:
                    g = act.merge(fit_w, on=['product', 'geography', 'date'], validate='one_to_one')
                    row[f'{w}_geo_mape'] = 100 * float((np.abs(g['fitted'] - g['kpi']) / g['kpi']).groupby(g['geography']).mean().mean())
                est_c = cells[(cells['product'] == product) & (cells['window'] == w)][['geography', 'channel', 'contribution', 'lo', 'hi']]
                row.update({f'{w}_{k}': v for k, v in
                            _channel_metrics(est_c, tru[['geography', 'channel', 'contribution', 'spend']], kpi, min_share, 'geo_').items()})
        per_product.append(row)
    out = pd.DataFrame(per_product).mean(numeric_only=True).to_dict()
    out['n_products'] = len(products)
    if (engine.get('response') or {}).get('status') == 'ok':
        out.update(allocation.score(study, fit.dataset, engine['response']))
    return out


def _native_not_converged(res: dict):
    """Robyn only: whether any of its own convergence messages says NOT converged (recorded, never an
    acceptance rule: decisions.md D6); None for the Bayesian platforms."""
    d = (res.get('engine') or {}).get('diagnostics') or {}
    if d.get('bayesian', True):
        return None
    return 'NOT converged' in json.dumps([m.get('convergence_messages') for m in (d.get('models') or {}).values()])


def off_ac_attempts(study: Study) -> set:
    """Attempts whose time was not measured under the protocol's conditions although their record
    does not say so: results/<version>/battery_window_*.json (ran partly on battery, from the pmset
    log; a fit records the power source only when it starts) and contention_window_*.json (ran
    beside another CPU-bound workload). decisions.md D13."""
    ids = set()
    for pattern in ('battery_window_*.json', 'contention_window_*.json'):
        for p in study.results_dir.glob(pattern):
            ids |= {f['attempt_id'] for f in json.loads(p.read_text())['fits']}
    return ids


def scorecard(study: Study | None = None, stages=('dev', 'eval')) -> pd.DataFrame:
    """One row per attempted fit of every cell and settings variant, both stages. Cells and seeds never
    attempted are in `coverage`, not here."""
    study = study or load()
    off_ac = off_ac_attempts(study)
    rows = []
    for stage in stages:
        for fit in (replace(f, variant=v) for f in study.fits(stage) for v in VARIANTS):
            res = results.read(study, fit)
            if res is None:
                continue
            run = res['run']
            v, why = results.verdict(study, res)
            row = {'cell': fit.cell.key, 'family': fit.cell.family, 'profile': fit.cell.profile,
                   'configuration': fit.cell.configuration, 'platform': fit.cell.platform, 'settings_variant': fit.variant,
                   'view': study.view_of(fit.cell.configuration), 'dataset': fit.dataset.key, 'stage': stage,
                   'seed_index': fit.dataset.index, 'status': run['status'], 'verdict': v, 'why': why,
                   'runtime_min': run['runtime_s'] / 60.0,
                   'runtime_ex_alloc_min': (run['runtime_s'] - float(((res.get('engine') or {}).get('response') or {}).get('seconds') or 0.0)) / 60.0,
                   'censored': run['status'] == 'timeout',
                   'power': run.get('power'), 'runtime_flagged': run.get('power') != 'ac' or run['attempt_id'] in off_ac,
                   'loadavg_1m_mean': run.get('loadavg_1m_mean'), 'loadavg_1m_max': run.get('loadavg_1m_max'),
                   'native_not_converged': _native_not_converged(res),
                   'alloc_status': ((res.get('engine') or {}).get('response') or {}).get('status'),
                   'peak_rss_gib': run['peak_rss_gib'], 'cpu_cores_used': run['cpu_cores_used'], 'attempt_id': run['attempt_id']}
            d = (res.get('engine') or {}).get('diagnostics') or {}
            for k in ('rhat_max', 'ess_bulk_min', 'ess_tail_min', 'divergences'):
                row[k] = d.get(k)
            t = (res.get('engine') or {}).get('timing_s') or {}
            for k in ('startup', 'import', 'data', 'fit', 'predict', 'response', 'diagnostics'):
                row[f'time_{k}_s'] = t.get(k)
            row['runtime_timed_min'] = np.nan if row['runtime_flagged'] else row['runtime_min']
            if v == 'accepted':
                row.update(score_fit(study, fit, res))
            rows.append(row)
    return pd.DataFrame(rows)


def coverage(study: Study, df: pd.DataFrame) -> pd.DataFrame:
    """Per cell: the effective screening decision (osstudy/screen.py: the repair's where one completed)
    and its settings variant, whether it is on the evaluation roster, and evaluation fits by state:
    accepted, each failure category, unattempted. The denominators of every accuracy table."""
    decisions = screen.effective_decisions(study)
    rp = screen.roster_path(study)
    frozen_roster = json.loads(rp.read_text()) if rp.exists() else {'cells': []}
    roster = set(frozen_roster['cells'])
    variants = frozen_roster.get('variants', {})                   # the roster's settings variant per cell; base where omitted
    n_eval = int(study.raw['stages']['eval'])
    xp = study.results_dir / 'excluded_datasets.json'
    excluded = set(json.loads(xp.read_text())['datasets']) if xp.exists() else set()
    rows = []
    ev = df[df['stage'] == 'eval'] if len(df) else df
    for cell in study.cells():
        d = decisions.get(cell.key, {})
        on_roster = cell.key in roster
        variant = variants.get(cell.key, 'base')
        mine = ev[ev['cell'] == cell.key] if len(ev) else ev
        sub = mine[mine['settings_variant'] == variant] if len(mine) and 'settings_variant' in mine else mine
        counts = sub['verdict'].value_counts().to_dict() if len(sub) else {}
        n_excluded = sum(1 for ds in study.datasets('eval', cell.family, cell.profile) if ds.key in excluded) if on_roster else 0
        state = d.get('decision', 'not screened')
        if state == 'admitted' and rp.exists() and not on_roster:
            state = 'admitted, unexpanded (budget)'
        rows.append({'cell': cell.key, 'family': cell.family, 'profile': cell.profile, 'configuration': cell.configuration,
                     'screen': state, 'screen_reason': d.get('reason'), 'settings_variant': d.get('settings_variant'),
                     'screen_before_repair': d.get('screen_decision'), 'repair': d.get('repair_decision'),
                     'pilot_min': ' / '.join(f"{e['runtime_min']:.1f}" for e in d.get('evidence', [])),
                     'eval_planned': n_eval if on_roster else 0, 'eval_attempted': len(sub),
                     'eval_accepted': int(counts.get('accepted', 0)),
                     **{f'eval_{k}': int(counts.get(k, 0)) for k in ('unconverged', 'failed_checks', 'timeout', 'memory', 'memory_pressure', 'adapter_error')},
                     'eval_dataset_excluded': n_excluded,
                     'eval_unattempted': (n_eval - len(sub) - n_excluded) if on_roster else 0,
                     'eval_variant': variant,                                   # the variant the counts above are of (the roster's)
                     'eval_other_variant_fits': len(mine) - len(sub)})          # fits of another variant: visible, outside the denominator
    return pd.DataFrame(rows)


def write_scorecard(study: Study) -> list:
    import time
    t0 = time.monotonic()
    df = scorecard(study)
    out = []
    p = study.results_dir / 'scorecard.csv'
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    out.append(p)
    p = study.results_dir / 'coverage.csv'
    coverage(study, df).to_csv(p, index=False)
    out.append(p)
    results.ledger_add(study, 'scoring', time.monotonic() - t0)
    return out
