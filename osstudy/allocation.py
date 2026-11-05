"""Budget-allocation accuracy (protocol section 8, revised 2026-10-01; docs/oss_laptop_v1/decisions.md D11).

Scenario (configs allocation:). For each product of a draw, the media plan of the test window (the
26 held-out weeks) is reallocated across channels: channel c's media and spend in every window week
and every geography are multiplied by m_c, so its weekly flighting and geographic split are kept,
with bounds[0] <= m_c <= bounds[1] and the window's total spend unchanged (sum_c m_c S_c = sum_c S_c,
S_c the channel's window spend). The objective is the window's KPI. The status quo is m = 1.

Quantity. Every curve, true or estimated, is the channel's WINDOW-PLAN RESPONSE

    V_c(m) = window KPI with the channel's window media x m  -  window KPI with its window media at 0,

media before the window as observed in both (its carryover into the window, and through saturation
its effect on how the window media responds, is the same under every plan); effects of window media
after the window are not counted. V_c is the window revenue produced by the window's own media. It is
not the channel's ordinary test-window contribution (truth.csv, the adapters' `totals`), which
removes the channel's whole media history and so also counts the carryover of earlier media.
Meridian selects the scaled media (media_selected_times) and the counted outcome (selected_times)
separately; both are the window here. R(m) = sum_c V_c(m_c) is a plan's window-plan revenue.

Truth. The family's response function (the independent NumPy implementations of osstudy/audit.py)
with every generating parameter, and every constant the generator derives from its realized data,
held at its realized value: the series maximum that normalises PyMC Labs media, the median
per-capita media that normalises Google media, the saturation inflexion siMMMulator places in the
range of each simulation's adstocked series. The response is then one fixed function of absolute
media. Channel terms are additive in all three families, so a plan's true value is evaluated jointly,
every channel at its own multiplier at once, as the exact sum of the channel terms (`value`). Checks
(also audit checks): at the observed media the response reproduces every exported contribution
(`validate`); at 0.5x, 1.5x and a mixed plan it agrees with an independent calculation from whole
modified media series, by the generator's own upstream transform code where it can hold the
constants fixed (`check_interventions`).

Model. Each adapter exports, per product and channel, its estimate of V_c on allocation.model_grid
(the posterior mean for Meridian and PyMC-Marketing, the point estimate for Robyn), with the
platform's own prediction code and its fitted media scaling held fixed, and an allocation status;
the allocation step runs after the primary outputs and diagnostics and cannot discard them.

Plans. The budget is divided into allocation.budget_units equal units; a plan gives every channel a
whole number of units within its bounds, so it spends exactly the budget. A model's plan m^ is the
plan with the highest value of its curves, interpolated linearly between grid points, found exactly
by dynamic programming over the units (no concavity assumed; `optimize`). The NUMERICAL ORACLE m* is
the best plan in whole units of 1/allocation.oracle_units of the budget valued exactly on the true
response, or the status quo where that is better (`oracle`): the optimum over plans on that grid,
not of the continuous problem. oracle_units is a multiple of budget_units, so every model plan is
also a plan of the oracle's grid, and R(m*) >= R(m^) and R(m*) >= R(1). The oracle is recomputed
with half the units, and a product whose oracle value improves by more than
allocation.oracle_refine_tol_pct from half to full resolution is flagged and left out of the
allocation summaries (preregistered tolerance; the oracle's resolution was raised from budget_units
to oracle_units on 2026-10-03, decisions.md D14). alloc_grid_floor_pct is the regret a perfect model
cannot avoid on the budget_units grid.

Metrics, per product (osstudy/scoring.py averages the unflagged products with equal weights):
    alloc_regret_pct          100 (R(m*) - R(m^)) / R(m*): window-plan revenue lost by following the model
    alloc_capture_pct         100 (R(m^) - R(1)) / (R(m*) - R(1)): share of the achievable gain realised (negative:
                              worse than the status quo); only where R(m*) - R(1) >= allocation.capture_min_gain_pct
                              of R(1) (near-zero denominator rule), with the number of eligible products recorded
    alloc_gain_true_pct       100 (R(m*) - R(1)) / R(1)          the achievable gain
    alloc_gain_realized_pct   100 (R(m^) - R(1)) / R(1)          the gain the model's plan realises
    alloc_gain_predicted_pct  100 (R^(m^) - R^(1)) / R(1)        the gain the model predicts for its plan, on the SAME
                              denominator, the TRUE R(1), so predicted and realised gains compare directly
    alloc_level_ratio         R^(1) / R(1): the model's window-plan revenue at the status quo against the truth
    alloc_gain_*_abs, alloc_base_true, alloc_base_model   the same gains and both baselines in KPI units
    alloc_share_dist          half the sum over channels of |m^ S - m* S| / budget, spend-share points: DESCRIPTIVE,
                              not an accuracy score (plans far apart can be worth nearly the same)
    alloc_gain_true_kpi_pct, alloc_regret_kpi_pct   the achievable gain and the regret as % of the window's realized
                              total KPI (alloc_media_share_window_pct: R(1) as % of it), the business-level scale
    alloc_exp_*               sensitivity (decisions.md D15, allocation.expected_response): the same plans valued on the
                              EXPECTED response (each random response factor of the window at its expectation: Meta's
                              campaign conversion rates, Google's revenue per conversion; PyMC Labs has none) against
                              its own oracle. The realized-response metrics are hindsight measures: their oracle knows
                              the window's response shocks, which no model can foresee
    alloc_oracle_refine_pct   100 (R(m*) - R(m* at half the oracle's units)) / R(m* at half the units)
    alloc_grid_floor_pct      100 (R(m*) - R(best plan on the budget_units grid)) / R(m*): the regret floor of the
                              model plans' grid (a perfect model's regret), a property of the draw
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from . import bundle
from .audit import _geometric_adstock_normalised, _geometric_adstock_unnormalised, _hill
from .config import ENVS, ROOT, Dataset, Study, child_env

META_DAYS_PER_WEEK = 7
CHECK_SEED = 20261001            # the mixed plan of check_interventions
GOOGLE_UNIT_VALUE_MEAN = 0.035   # osstudy/generators/google.py cell 27: revenue per conversion ~ Uniform(0.0345, 0.0355)


def grid(spec) -> np.ndarray:
    """[lo, hi, step] -> the multipliers lo, lo + step, ..., hi."""
    lo, hi, step = (float(v) for v in spec)
    return np.round(lo + step * np.arange(int(round((hi - lo) / step)) + 1), 10)


@dataclass
class Series:
    """One product x geography x channel: its media split into what lies outside the window and the
    window's own media, both adstocked (adstock is linear: the media at multiplier m adstocks to
    pre + m * win), and the response that turns adstocked media into KPI per period."""
    product: str
    geography: str
    channel: str
    pre: np.ndarray
    win: np.ndarray
    respond: object          # (..., T) adstocked media -> (..., T) KPI
    to_weeks: object         # (..., T) -> (..., n_weeks)
    _off: dict = field(default_factory=dict)

    def window_kpi(self, m, test: np.ndarray) -> np.ndarray:
        """V(m) of this series for each multiplier in `m`: (len(m),)."""
        if 'off' not in self._off:
            self._off['off'] = float(self.to_weeks(self.respond(self.pre[None, :]))[:, test].sum())
        on = self.to_weeks(self.respond(self.pre[None, :] + np.asarray(m, float)[:, None] * self.win[None, :]))[:, test].sum(axis=1)
        return on - self._off['off']


@dataclass
class ProductResponse:
    product: str
    channels: list
    spend: np.ndarray                         # window spend per channel, summed over geographies
    test: np.ndarray                          # boolean mask of the window weeks
    series: dict = field(default_factory=dict)   # channel -> [Series], one per geography
    kpi_window: float = float('nan')          # the window's realized KPI, summed over geographies

    def channel_value(self, ci: int, m) -> np.ndarray:
        """V_c at each multiplier in `m`, summed over geographies."""
        return sum(s.window_kpi(m, self.test) for s in self.series[self.channels[ci]])

    def value(self, M) -> np.ndarray:
        """Exact V per channel at the plans M (k, channels) -> (k, channels); a plan's joint value is the
        row sum, every channel at its own multiplier at once."""
        M = np.atleast_2d(np.asarray(M, float))
        return np.stack([self.channel_value(ci, M[:, ci]) for ci in range(len(self.channels))], axis=1)


# ---------------------------------------------------------------- the families' responses

def _split(x, inside):
    return np.where(inside, 0.0, x), np.where(inside, x, 0.0)


def _weekly_identity(v):
    return v


def _series_pymclabs(panel, params, inside):
    out = []
    for (product, geo), g in panel.groupby(['product', 'geography']):
        g = g.sort_values('date')
        for ch, p in params['channels'][product].items():
            if ch == '_run':
                continue
            x = g[f'm_{ch}'].to_numpy(float)
            if x.max() <= 0:
                continue
            pre, win = (_geometric_adstock_unnormalised(v / x.max(), p['adstock']['alpha'], p['adstock']['l_max'])
                        for v in _split(x, inside))          # x.max(): the generator's normalisation, held fixed
            coef, half, slope = p['base_effectiveness'] * p['scale'], p['saturation']['kappa'], p['saturation']['slope']
            out.append(Series(product, geo, ch, pre, win, lambda a, coef=coef, half=half, slope=slope: coef * _hill(a, half, slope),
                              _weekly_identity))
    return out


def _google_scale(pp, ch) -> float:
    per_capita = pp[f'm_{ch}'] / pp['population']
    return float(np.median(per_capita[per_capita > 0]))         # the notebook's normalisation, held fixed


def _series_google(panel, aux, params, inside, expected: bool = False):
    out = []
    for product, pp in panel.groupby('product'):
        size = params['channels'][product]['_run']['size']
        uv = aux[aux['product'] == product].set_index(['geography', 'date'])['unit_value']
        for ch, p in params['channels'][product].items():
            if ch == '_run':
                continue
            scale = _google_scale(pp, ch)
            for geo, g in pp.groupby('geography'):
                g = g.sort_values('date')
                x = (g[f'm_{ch}'] / g['population']).to_numpy(float) / scale
                pre, win = (_geometric_adstock_normalised(v, p['adstock']['alpha'], p['adstock']['max_lag']) for v in _split(x, inside))
                u = (np.full(len(g), GOOGLE_UNIT_VALUE_MEAN) if expected
                     else uv.reindex(pd.MultiIndex.from_product([[geo], g['date']])).to_numpy(float))
                factor = size * g['population'].to_numpy(float) * u * p['beta_gm'][geo]
                ec, slope = p['saturation']['ec'], p['saturation']['slope']
                out.append(Series(product, geo, ch, pre, win, lambda a, f=factor, ec=ec, slope=slope: f * _hill(a, ec, slope),
                                  _weekly_identity))
    return out


def _meta_days(n_days_raw: int, inside_week: np.ndarray, n_weeks: int) -> np.ndarray:
    day_week = np.arange(n_days_raw) // META_DAYS_PER_WEEK
    inside = np.zeros(n_days_raw, bool)
    inside[day_week < n_weeks] = inside_week[day_week[day_week < n_weeks]]
    return inside


def meta_expected_cvr(runs: list) -> dict:
    """(product, geography, channel) -> the expected conversion rate of a campaign: siMMMulator's step 4
    draws true_cvr + TruncatedNormal(mean_noisy_cvr, std_noisy_cvr, lower = -true_cvr) once per
    campaign and holds it for the campaign's days, so the expectation is true_cvr plus the truncated
    normal's mean (about 1.3 x true_cvr at the guide's values)."""
    from scipy.stats import truncnorm
    out = {}
    for run in runs:
        p = run['params']
        for i, ch in enumerate(p['channels_impressions'] + p['channels_clicks']):
            tc, mu, sd = float(p['true_cvr'][i]), float(p['mean_noisy_cvr'][i]), float(p['std_noisy_cvr'][i])
            out[(run['product'], run['geography'], ch)] = tc + float(truncnorm.mean((-tc - mu) / sd, np.inf, loc=mu, scale=sd))
    return out


def _series_meta(daily, params, inside_week, n_weeks, expected_cvr: dict | None = None):
    """siMMMulator's daily response, rpc * cvr_d * a_d * hill(a_d), with a_d = x_d + lambda * a_d-1 and
    the inflexion the package derived from the realized series (exported by the generator, held
    fixed); days are summed to weeks of seven from the first day, days beyond n_weeks dropped. With
    `expected_cvr`, every day's realized campaign rate is replaced by its expectation."""
    n_days = n_weeks * META_DAYS_PER_WEEK
    rpc = float(params['revenue_per_conv'])
    if len(daily) == 0 or daily.groupby(['product', 'geography', 'channel']).size().min() < n_days:
        raise ValueError(f'daily.csv covers fewer than the {n_days} days of the calendar')

    def to_weeks(v):
        return v[..., :n_days].reshape(*v.shape[:-1], n_weeks, META_DAYS_PER_WEEK).sum(axis=-1)
    out = []
    for (product, geo, ch), d in daily.groupby(['product', 'geography', 'channel'], sort=True):
        d = d.sort_values('day')
        x, cvr = d['x'].to_numpy(float), d['cvr'].to_numpy(float)
        if expected_cvr is not None:
            cvr = np.full(len(x), expected_cvr[(product, geo, ch)])
        p = params['channels'][product][ch]
        lam, alpha, g = p['adstock']['lambda'], p['saturation']['alpha'], p['saturation']['inflexion_by_geo'][geo]
        pre, win = (lfilter([1.0], [1.0, -lam], v) for v in _split(x, _meta_days(len(x), inside_week, n_weeks)))
        out.append(Series(product, geo, ch, pre, win, lambda a, c=cvr, g=g, al=alpha: rpc * c * a * _hill(a, g, al), to_weeks))
    return out


def _raw_inputs(study: Study, ds: Dataset):
    panel, contributions, params = bundle.read_raw(study, ds)
    test = np.array(study.window_of_week()) == study.raw['allocation']['window']
    d = bundle.raw_dir(study, ds)
    aux = pd.read_csv(d / 'aux.csv', parse_dates=['date']) if ds.family == 'google' else None
    daily = None
    if ds.family == 'meta':
        if not (d / 'daily.csv').exists():
            raise FileNotFoundError(f'{ds.key}: no daily.csv (the Meta generator exports it since 2026-10-01; regenerate)')
        daily = pd.read_csv(d / 'daily.csv')
    return panel, contributions, params, aux, daily, test


def _all_series(study: Study, ds: Dataset, expected: bool = False):
    """Every series of the draw's response: the realized response, or with `expected` the expected one,
    each random response factor of the window replaced by its expectation (Meta's campaign
    conversion rates, Google's revenue per conversion; PyMC Labs' response has none)."""
    panel, contributions, params, aux, daily, test = _raw_inputs(study, ds)
    if ds.family == 'pymclabs':
        series = _series_pymclabs(panel, params, test)
    elif ds.family == 'google':
        series = _series_google(panel, aux, params, test, expected)
    elif ds.family == 'meta':
        runs = json.loads((bundle.raw_dir(study, ds) / 'runs.json').read_text()) if expected else None
        series = _series_meta(daily, params, test, study.n_weeks, meta_expected_cvr(runs) if expected else None)
    else:
        raise ValueError(f'no response for family {ds.family!r}')
    return panel, contributions, series, test


def _settings_key(study: Study) -> str:
    """Every study setting the cached helpers read: the truth location, the calendar (the window
    mask), and the allocation settings with their amendments (bounds, grids, the oracle's resolution)."""
    return json.dumps({'truth': str(study.truth_dir), 'calendar': study.raw['calendar'], 'allocation': study.scoring_allocation},
                      sort_keys=True, default=str)


_RESPONSES, _ORACLES = {}, {}


def _responses(study: Study, ds: Dataset, expected: bool = False) -> dict:
    panel, _, series, test = _all_series(study, ds, expected)
    channels = bundle._columns(panel)[0]
    win_rows = panel['date'].isin(study.weeks()[test])
    out = {}
    for product in sorted(panel['product'].unique()):
        spend = panel[win_rows & (panel['product'] == product)][[f's_{c}' for c in channels]].sum().to_numpy(float)
        kpi = float(panel[win_rows & (panel['product'] == product)]['kpi'].sum())
        pr = ProductResponse(product, list(channels), spend, test, {c: [] for c in channels}, kpi)
        for s in series:
            if s.product == product:
                pr.series[s.channel].append(s)
        out[product] = pr
    return out


def responses(study: Study, ds: Dataset, expected: bool = False) -> dict:
    """product -> ProductResponse of one draw (cached per study settings): the realized response, or
    the expected one."""
    key = (_settings_key(study), ds.key, expected)
    if key not in _RESPONSES:
        _RESPONSES[key] = _responses(study, ds, expected)
    return _RESPONSES[key]


def validate(study: Study, ds: Dataset) -> float:
    """Largest relative deviation, over every product, geography, week and channel, between the
    exported contributions and the response at the observed media (m = 1, whole history)."""
    _, contributions, series, _ = _all_series(study, ds)
    exp = contributions.set_index(['product', 'geography', 'channel', 'date'])['contribution'].sort_index()
    keys = {(s.product, s.geography, s.channel) for s in series}
    expected = set(exp.index.droplevel('date').unique())
    if keys != expected:
        raise ValueError(f'{ds.key}: the response covers {len(keys)} series, the exported contributions {len(expected)}')
    weeks, scale, worst = study.weeks(), float(contributions['contribution'].abs().max()), 0.0
    for s in series:
        rec = s.to_weeks(s.respond(s.pre + s.win))
        ex = exp.loc[(s.product, s.geography, s.channel)].reindex(weeks).to_numpy(float)
        worst = max(worst, float(np.abs(rec - ex).max()) / scale)
    return worst


# ---------------------------------------------------------------- independent check of interventions

def check_plans(study: Study, n_channels: int) -> np.ndarray:
    """The plans of check_interventions: every channel at the lower bound, every channel at the upper
    bound, and a fixed mixed plan with each channel's own multiplier inside the bounds."""
    lo, hi = study.raw['allocation']['bounds']
    mixed = np.random.default_rng(CHECK_SEED).uniform(lo, hi, n_channels)
    return np.vstack([np.full(n_channels, lo), np.full(n_channels, hi), mixed])


def _reference_meta(daily, params, test, n_weeks, plans_by_product, channels_by_product) -> dict:
    """The Meta reference, written apart from the fast path: whole daily series rebuilt with the
    window days multiplied, the adstock by its recursion day by day, the package's response, summed
    to weeks; with the days before the window as observed and, for the carryover check, at zero.
    siMMMulator itself recomputes the inflexion from whatever series it is given, so it cannot be
    run with the inflexion held fixed; this re-implementation is the independent calculation."""
    rpc = float(params['revenue_per_conv'])
    n_days = n_weeks * META_DAYS_PER_WEEK
    out = {}
    for (product, geo, ch), d in daily.groupby(['product', 'geography', 'channel'], sort=True):
        d = d.sort_values('day')
        x, cvr = d['x'].to_numpy(float), d['cvr'].to_numpy(float)
        p = params['channels'][product][ch]
        lam, alpha, g = p['adstock']['lambda'], p['saturation']['alpha'], p['saturation']['inflexion_by_geo'][geo]
        inside = _meta_days(len(x), test, n_weeks)
        week_of_day = np.arange(n_days) // META_DAYS_PER_WEEK
        in_window = test[week_of_day]
        ci = channels_by_product[product].index(ch)

        def window_revenue(series):
            a, prev = np.empty(len(series)), 0.0
            for i, v in enumerate(series):
                prev = v + lam * prev
                a[i] = prev
            conv = cvr * a * (a ** alpha / (a ** alpha + g ** alpha))
            return rpc * float(conv[:n_days][in_window].sum())
        for k, plan in enumerate(plans_by_product[product]):
            for prior in ('observed', 'zero'):
                base = x.copy() if prior == 'observed' else np.where(inside, x, 0.0)
                if not np.array_equal(base[~inside], x[~inside] if prior == 'observed' else np.zeros((~inside).sum())):
                    raise RuntimeError('the reference changed media outside the window')
                on, off = base.copy(), base.copy()
                on[inside] = x[inside] * plan[ci]
                off[inside] = 0.0
                key = (product, prior, k, ch)
                out[key] = out.get(key, 0.0) + window_revenue(on) - window_revenue(off)
    return out


def _reference_upstream(study: Study, ds: Dataset, panel, params, aux, test, plans_by_product) -> dict:
    """PyMC Labs and Google: the generator's own upstream transform code, run in the generator's
    environment by osstudy/generators/reference.py, on whole modified media series with the
    generator's data-derived constants passed in fixed."""
    channels = bundle._columns(panel)[0]
    payload = {'family': ds.family, 'window': [bool(v) for v in test], 'channels': channels,
               'plans': {p: np.asarray(v).tolist() for p, v in plans_by_product.items()}, 'products': {}}
    for product, pp in panel.groupby('product'):
        pp = pp.sort_values(['geography', 'date'])
        geos = sorted(pp['geography'].unique())
        media = np.stack([pp[pp['geography'] == g][[f'm_{c}' for c in channels]].to_numpy(float) for g in geos])   # (geo, time, channel)
        chp = params['channels'][product]
        entry = {'geographies': geos, 'media': media.tolist()}
        if ds.family == 'pymclabs':
            entry.update(alpha=[chp[c]['adstock']['alpha'] for c in channels], l_max=[chp[c]['adstock']['l_max'] for c in channels],
                         slope=[chp[c]['saturation']['slope'] for c in channels], kappa=[chp[c]['saturation']['kappa'] for c in channels],
                         coef=[chp[c]['base_effectiveness'] * chp[c]['scale'] for c in channels],
                         series_max=media.max(axis=1).tolist())                          # held fixed: the observed maxima
        else:
            uv = aux[aux['product'] == product].sort_values(['geography', 'date'])
            entry.update(alpha=[chp[c]['adstock']['alpha'] for c in channels], max_lag=int(chp[channels[0]]['adstock']['max_lag']),
                         ec=[chp[c]['saturation']['ec'] for c in channels], slope=[chp[c]['saturation']['slope'] for c in channels],
                         beta_gm=[[chp[c]['beta_gm'][g] for c in channels] for g in geos], size=chp['_run']['size'],
                         population=[float(pp[pp['geography'] == g]['population'].iloc[0]) for g in geos],
                         unit_value=np.stack([uv[uv['geography'] == g]['unit_value'].to_numpy(float) for g in geos]).tolist())
        payload['products'][product] = entry
    env = study.families[ds.family]['env']
    with tempfile.TemporaryDirectory(prefix='alloc_ref_') as tmp:
        src, dst = Path(tmp) / 'payload.json', Path(tmp) / 'out.json'
        src.write_text(json.dumps(payload))
        proc = subprocess.run([str(ENVS[env]), '-m', 'osstudy.generators.reference', str(src), str(dst)], cwd=ROOT, env=child_env(OSSTUDY_CONFIG=study.path),
                              capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f'reference calculation failed:\n{(proc.stdout + proc.stderr)[-2000:]}')
        res = json.loads(dst.read_text())
    return {(r['product'], r['prior'], r['plan'], r['channel']): r['value'] for r in res}


def check_interventions(study: Study, ds: Dataset) -> dict:
    """The response at 0.5x, 1.5x and a mixed plan against the independent calculation, every product
    and channel; and the carryover check: the reference with the weeks before the window at zero
    differs, and the response agrees with the reference that keeps them as observed."""
    panel, _, params, aux, daily, test = _raw_inputs(study, ds)
    resp = responses(study, ds)
    plans = {p: check_plans(study, len(tr.channels)) for p, tr in resp.items()}
    if ds.family == 'meta':
        ref = _reference_meta(daily, params, test, study.n_weeks, plans, {p: tr.channels for p, tr in resp.items()})
    else:
        ref = _reference_upstream(study, ds, panel, params, aux, test, plans)
    dev, carry, discriminates = 0.0, 0.0, True
    for product, tr in resp.items():
        fast = tr.value(plans[product])                                     # (plan, channel)
        obs = np.array([[ref[(product, 'observed', k, c)] for c in tr.channels] for k in range(len(plans[product]))])
        zero = np.array([[ref[(product, 'zero', k, c)] for c in tr.channels] for k in range(len(plans[product]))])
        scale = max(float(np.abs(obs).max()), 1e-12)
        d_obs = float(np.abs(fast - obs).max()) / scale
        c = float(np.abs(obs - zero).max()) / scale
        dev, carry = max(dev, d_obs), max(carry, c)
        if c > 1e-4:
            discriminates &= float(np.abs(fast - zero).max()) / scale > 100 * max(d_obs, 1e-12)
    return {'max_rel_dev': dev, 'carryover_effect': carry, 'matches_prior_observed': bool(discriminates),
            'plans': {p: v.tolist() for p, v in plans.items()}}


# ---------------------------------------------------------------- plans

def _levels(spend: np.ndarray, bounds, units: int):
    """The unit (budget / units) and, per channel with spend, the whole numbers of units in its bounds."""
    lo, hi = bounds
    active = np.flatnonzero(spend > 0)
    unit = spend[active].sum() / units
    ks = {}
    for c in active:
        k = np.arange(int(np.ceil(lo * spend[c] / unit - 1e-9)), int(np.floor(hi * spend[c] / unit + 1e-9)) + 1)
        ks[c] = k[k <= units]
    return unit, ks


TIES = ('first', 'nearest')


def _best_plan(spend: np.ndarray, unit: float, ks: dict, vals: dict, units: int, tie: str = 'first') -> np.ndarray:
    """Dynamic programming: the units per channel, summing to `units`, with the highest total value.

    Plans can tie, exactly, when a model's curve is identically zero for two or more channels (any
    split of the budget between them has the same value) or flat over a range. `tie` says which of
    the tied plans is returned: 'first' (the frozen convention, decisions.md D11) keeps the first
    plan found. Each channel's levels are scanned in ascending order and a tie never replaces an
    earlier entry, so among tied channels the ones scanned later keep the fewest units they can
    (their lower bound) and the channel scanned first absorbs the tied remainder. 'nearest'
    (sensitivity S5, decisions.md D20) takes, among plans whose value is equal to within 1e-9 of the
    largest absolute curve value, the one closest to the existing plan: the least sum of squared
    spend changes, which spreads a tied remainder as equal spend changes over the tied channels,
    within their bounds and the unit grid (equal multipliers only where their existing spends are
    equal). Where no tie exists the two conventions return the same plan."""
    if tie not in TIES:
        raise ValueError(f'tie must be one of {TIES}, not {tie!r}')
    tol = 1e-9 * max(float(np.max(np.abs(v))) for v in vals.values()) if tie == 'nearest' else 0.0
    best = np.full(units + 1, -np.inf)
    best[0] = 0.0
    moved = np.zeros(units + 1)
    picks = []
    for c, k_c in ks.items():
        new, arg, new_moved = np.full(units + 1, -np.inf), np.zeros(units + 1, int), np.full(units + 1, np.inf)
        for k, v in zip(k_c, vals[c]):
            cand = best[:units + 1 - k] + v
            tgt = new[k:]
            if tie == 'nearest':
                cand_moved = moved[:units + 1 - k] + (k * unit - spend[c]) ** 2
                tgt_moved = new_moved[k:]
                with np.errstate(invalid='ignore'):          # -inf - -inf where neither side is reachable yet
                    better = (cand > tgt + tol) | ((np.abs(cand - tgt) <= tol) & (cand_moved < tgt_moved))
                tgt_moved[better] = cand_moved[better]
            else:
                better = cand > tgt
            tgt[better] = cand[better]
            arg[k:][better] = k
        best, moved = new, new_moved
        picks.append((c, arg))
    if not np.isfinite(best[units]):
        raise ValueError('no plan within the bounds spends the budget')
    m, left = np.ones(len(spend)), units
    for c, arg in reversed(picks):
        k = int(arg[left])
        m[c] = k * unit / spend[c]
        left -= k
    if left != 0:
        raise RuntimeError('allocation backtracking did not use the budget exactly')
    return m


def optimize(multipliers: np.ndarray, curves: np.ndarray, spend: np.ndarray, bounds, units: int, tie: str = 'first') -> np.ndarray:
    """A model's plan: the plan in whole budget units with the highest sum of its curves (channels x
    multipliers), interpolated linearly; channels without spend keep multiplier 1. `tie` as in
    _best_plan ('first' is the frozen convention)."""
    unit, ks = _levels(spend, bounds, units)
    vals = {c: np.interp(k * unit / spend[c], multipliers, curves[c]) for c, k in ks.items()}
    return _best_plan(spend, unit, ks, vals, units, tie)


def grid_optimum(tr: ProductResponse, bounds, units: int) -> tuple[np.ndarray, float]:
    """The best plan in whole budget units, valued exactly on the true response: the best a model
    restricted to that grid can do, whether or not it beats the status quo."""
    unit, ks = _levels(tr.spend, bounds, units)
    vals = {c: tr.channel_value(c, k * unit / tr.spend[c]) for c, k in ks.items()}
    m = _best_plan(tr.spend, unit, ks, vals, units)
    return m, float(tr.value(m[None]).sum())


def oracle(tr: ProductResponse, bounds, units: int) -> tuple[np.ndarray, float]:
    """The numerical oracle: the best plan in whole budget units valued exactly on the true response,
    or the status quo where that is better (it is generally not a plan in whole units)."""
    m, r_m = grid_optimum(tr, bounds, units)
    ones = np.ones(len(tr.channels))
    r_1 = float(tr.value(ones[None]).sum())
    return (m, r_m) if r_m >= r_1 else (ones, r_1)


def _oracles(study: Study, ds: Dataset, expected: bool = False) -> dict:
    cfg = study.scoring_allocation
    bounds, units, fine = tuple(cfg['bounds']), int(cfg['budget_units']), int(cfg.get('oracle_units', cfg['budget_units']))
    if fine % units:
        raise ValueError('allocation.oracle_units must be a multiple of budget_units (every model plan is then an oracle plan)')
    out = {}
    for product, tr in responses(study, ds, expected).items():
        m_star, r_star = oracle(tr, bounds, fine)
        _, r_half = oracle(tr, bounds, fine // 2)
        _, r_plan_grid = grid_optimum(tr, bounds, units)     # a model's plan must lie on this grid: no status-quo fallback
        out[product] = {'m': m_star, 'r': r_star, 'refine_pct': 100 * (r_star - r_half) / r_half,
                        'grid_floor_pct': 100 * (r_star - r_plan_grid) / r_star,
                        'r1': float(tr.value(np.ones((1, len(tr.channels)))).sum())}
    return out


def oracles(study: Study, ds: Dataset, expected: bool = False) -> dict:
    """product -> the numerical oracle of one draw (cached per study settings): plan, value, refinement,
    status quo value; of the realized response, or with `expected` of the expected one."""
    key = (_settings_key(study), ds.key, expected)
    if key not in _ORACLES:
        _ORACLES[key] = _oracles(study, ds, expected)
    return _ORACLES[key]


# ---------------------------------------------------------------- scores

def model_curves(response: dict, product: str, channels: list, multipliers: np.ndarray) -> np.ndarray:
    if not np.allclose(response['grid'], multipliers):
        raise ValueError(f'the adapter exported curves on {response["grid"]}, the study fixes {list(multipliers)}')
    by = {(r['product'], r['channel']): r['values'] for r in response['curves']}
    missing = [c for c in channels if (product, c) not in by]
    if missing:
        raise ValueError(f'no response curve for {product} {missing}')
    return np.array([by[(product, c)] for c in channels], float)


def _curve_sum(m, multipliers, curves) -> float:
    return float(sum(np.interp(m[c], multipliers, curves[c]) for c in range(len(m))))


def evaluate(study: Study, ds: Dataset, response: dict) -> list:
    """Per product: the metrics of the module docstring, the oracle flag and both plans."""
    cfg = study.scoring_allocation
    mg = grid(cfg['model_grid'])
    out = []
    for product, tr in responses(study, ds).items():
        est = model_curves(response, product, tr.channels, mg)
        m_hat = optimize(mg, est, tr.spend, tuple(cfg['bounds']), int(cfg['budget_units']))
        orc = oracles(study, ds)[product]
        m_star, r_star, r1 = orc['m'], orc['r'], orc['r1']
        r_hat = float(tr.value(m_hat[None]).sum())                                       # exact, joint
        p1, p_hat = _curve_sum(np.ones(len(tr.channels)), mg, est), _curve_sum(m_hat, mg, est)
        gain = r_star - r1
        metrics = {
            'alloc_regret_pct': 100 * (r_star - r_hat) / r_star,
            'alloc_capture_pct': 100 * (r_hat - r1) / gain if gain >= float(cfg['capture_min_gain_pct']) / 100 * r1 else np.nan,
            'alloc_gain_true_pct': 100 * gain / r1,
            'alloc_gain_realized_pct': 100 * (r_hat - r1) / r1,
            'alloc_gain_predicted_pct': 100 * (p_hat - p1) / r1,
            'alloc_level_ratio': p1 / r1,
            'alloc_gain_true_abs': gain, 'alloc_gain_realized_abs': r_hat - r1, 'alloc_gain_predicted_abs': p_hat - p1,
            'alloc_base_true': r1, 'alloc_base_model': p1,
            'alloc_share_dist': 50 * float(np.abs((m_hat - m_star) * tr.spend).sum() / tr.spend.sum()),
            'alloc_oracle_refine_pct': orc['refine_pct'],
            'alloc_grid_floor_pct': orc['grid_floor_pct'],
            # the same, on the window's realized total KPI: how much the plan matters to the business's revenue
            'alloc_gain_true_kpi_pct': 100 * gain / tr.kpi_window,
            'alloc_regret_kpi_pct': 100 * (r_star - r_hat) / tr.kpi_window,
            'alloc_media_share_window_pct': 100 * r1 / tr.kpi_window,
        }
        tol = float(cfg['oracle_refine_tol_pct'])
        exp_ok = True
        if cfg.get('expected_response'):
            # sensitivity (decisions.md D15): the same plans valued on the EXPECTED response, against its own
            # oracle, so that regret is not charged with response shocks no model could foresee
            te = responses(study, ds, expected=True)[product]
            oe = oracles(study, ds, expected=True)[product]
            e_star, e1 = oe['r'], oe['r1']
            e_hat = float(te.value(m_hat[None]).sum())
            e_gain = e_star - e1
            metrics.update({
                'alloc_exp_regret_pct': 100 * (e_star - e_hat) / e_star,
                'alloc_exp_capture_pct': 100 * (e_hat - e1) / e_gain if e_gain >= float(cfg['capture_min_gain_pct']) / 100 * e1 else np.nan,
                'alloc_exp_gain_true_pct': 100 * e_gain / e1,
                'alloc_exp_gain_realized_pct': 100 * (e_hat - e1) / e1,
                'alloc_exp_gain_predicted_pct': 100 * (p_hat - p1) / e1,
                'alloc_exp_gain_true_kpi_pct': 100 * e_gain / tr.kpi_window,
                'alloc_exp_oracle_refine_pct': oe['refine_pct'],
            })
            exp_ok = oe['refine_pct'] <= tol
        plan = [{'product': product, 'channel': c, 'spend': float(tr.spend[i]), 'm_model': float(m_hat[i]),
                 'm_oracle': float(m_star[i])} for i, c in enumerate(tr.channels)]
        out.append({'product': product, 'metrics': metrics, 'plan': plan, 'oracle_ok': orc['refine_pct'] <= tol, 'exp_oracle_ok': exp_ok})
    return out


ABSOLUTE = ('alloc_gain_true_abs', 'alloc_gain_realized_abs', 'alloc_gain_predicted_abs', 'alloc_base_true', 'alloc_base_model')


def score(study: Study, ds: Dataset, response: dict) -> dict:
    """One fit's allocation metrics: percentages averaged over the products whose oracle passed its
    refinement check (equal weights), KPI amounts summed over them; with the counts."""
    per = evaluate(study, ds, response)
    ok = [{k: v for k, v in p['metrics'].items() if not k.startswith('alloc_exp_')} for p in per if p['oracle_ok']]
    out = {'alloc_products': len(per), 'alloc_products_flagged': len(per) - len(ok),
           'alloc_capture_products': sum(1 for m in ok if np.isfinite(m['alloc_capture_pct']))}
    exp = [{k: v for k, v in p['metrics'].items() if k.startswith('alloc_exp_')} for p in per if p['exp_oracle_ok']]
    if exp and exp[0]:
        out.update(pd.DataFrame(exp).mean().to_dict())
        out['alloc_exp_products_flagged'] = len(per) - len(exp)
    if ok:
        df = pd.DataFrame(ok)
        out.update(df.drop(columns=list(ABSOLUTE)).mean().to_dict())
        out.update(df[list(ABSOLUTE)].sum().to_dict())
        out['alloc_level_ratio'] = out['alloc_base_model'] / out['alloc_base_true']
    return out
