"""Meridian (google-meridian, JAX backend on CPU) fitted to one observed bundle.

Configurations (configs/oss_laptop_v1.yaml):
    meridian/national         national-brand     one national model
    meridian/geo              geo-brand          one model over the geographies
    meridian/per_product      national-product   one national model per product; the iteration is the three
    meridian/per_product_geo  geo-product        one geographic model per product

Inputs, per model (docs/oss_laptop_v1/decisions.md records the reasons):
    kpi          the KPI of the training weeks; kpi_type 'non_revenue' without revenue_per_kpi, so
                 Meridian uses its total-paid-media-contribution prior, which depends on spend
                 shares and not on the currency scale of the KPI. No platform is told the ROI scale.
    media        the bundle's media variable (impressions, clicks, or spend where the family has no
                 exposure metric), for the initialization, training and test weeks: Meridian takes
                 media history before the first KPI week natively (media_time longer than time).
                 S3 sensitivity (decisions.md D16): OSSTUDY_MERIDIAN_MEDIA_HISTORY=training drops
                 the initialization weeks, so media starts at the first training week as it does
                 for PyMC-Marketing and Robyn, and adstock starts from zero there
    media_spend  the bundle's spend
    controls     the bundle's controls, less any constant over the training window
    population   the bundle's population where the family has one, else equal

Held-out weeks. Meridian has no forecasting method (Analyzer.expected_outcome is defined on the
model's own weeks), so the test weeks are part of the model's time axis and are excluded from the
likelihood with ModelSpec.holdout_id. The bundle carries no test KPI; the KPI array needs a value
there, and gets each geography's training mean (it also feeds the KPI scaling).

Time effects. Knots are chosen by Meridian's automatic knot selection (meridian.model.knots.AKS)
run on the TRAINING weeks only and passed as explicit locations, so no knot lies in the held-out
weeks, where it would be identified by its prior alone; after the last knot the time effect keeps
its last value, which is what the test-window forecast uses.

Allocation response (decisions.md D11), after every product's fit, outputs and diagnostics, under
the allocation clock (_common.allocation_response). Per channel and multiplier m of the allocation
grid, the window-plan response: Analyzer.incremental_outcome with the media of the test weeks
scaled by m (scaling_factor1; media_selected_times = the test weeks) against zero
(scaling_factor0), the outcome counted over the test weeks (selected_times), every earlier week's
media as observed, the model's own media transformer (fitted scaling); summed over geographies, the
posterior mean. Checked at the grid's ends against expected_outcome with the window media rewritten.

S8 (decisions.md D50): the settings suggested in the pre-publication review of this configuration,
behind three settings that are off by default.
    kpi_type='revenue'               the outcome declared as revenue (no revenue_per_kpi passed;
                                     Meridian then fills it with ones)
    media_prior_type='contribution'  Meridian's prior on each channel's share of the outcome, at
                                     its default, Beta(1, 99)
    fit_window='training'            the model holds the training weeks only: no held-out week, no
                                     filled KPI, no holdout_id. The test window's contributions and
                                     the window-plan response then come from
                                     Analyzer.incremental_outcome with new_data: the media of the
                                     last max_lag training weeks and of the test weeks (zero media
                                     is assumed before them, and no earlier week reaches the window
                                     through the adstock), the outcome counted over the test weeks.
                                     No held-out prediction exists (expected_outcome refuses new
                                     data of another length), so `fitted` has the training weeks
                                     only and the output says so (`heldout_prediction`).
With any of them on, the adapter requires 64-bit precision, Meridian 2.1.0's default with JAX and
what the frozen fits used. A fourth setting, route_check, is for the verification of D50 on a
model that still holds the test weeks: it computes the response and the test window's
contributions by both routes and records how far they differ.
"""
from __future__ import annotations

import importlib.metadata
import os
import sys

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

from ._common import allocation_grid, allocation_response, overrides as _overrides, interval, parse_args, recording   # starts the process timer

import numpy as np
import pandas as pd

from .. import bundle
from ..config import load
from . import _diag

JOINT_TOLERANCE = 1e-3        # the response's check against the rewritten-media expected outcome (float32 sums)
S8_TOLERANCE = 1e-9           # S8 (decisions.md D50): the checks of the new_data route, relative; the frozen fits' own
                              # response checks agree to 2.3e-15 or better, so this allows another order of summation only
S8_SETTINGS = {'kpi_type': ('non_revenue', 'revenue'), 'media_prior_type': (None, 'contribution'), 'fit_window': (None, 'training')}
MODES = {'national': 'national-brand', 'geo': 'geo-brand', 'per_product': 'national-product', 'per_product_geo': 'geo-product'}


def engine_version() -> str:
    parts = [f"google-meridian {importlib.metadata.version('google-meridian')}"]
    for dist in ('jax', 'tfp-nightly', 'tensorflow', 'numpy'):
        try:
            parts.append(f'{dist} {importlib.metadata.version(dist)}')
        except importlib.metadata.PackageNotFoundError:
            pass
    return ', '.join(parts)


def settings_for(configuration: str) -> dict:
    study = load()
    s = study.engine_settings('meridian')
    s.update(configuration=configuration, adstock='geometric', saturation='hill',
             holdout='test weeks in ModelSpec.holdout_id; their KPI imputed by the geography\'s training mean',
             knot_rule='AKS on the training weeks, explicit locations', threads='4 chains in one process (JAX)',
             interval=study.raw['scoring']['interval'], allocation_grid=allocation_grid(study))
    s.update(_overrides())
    if os.environ.get('OSSTUDY_MERIDIAN_KPI_SCALING'):        # S2 sensitivity (decisions.md D16)
        s['kpi_scaling'] = os.environ['OSSTUDY_MERIDIAN_KPI_SCALING']
    if os.environ.get('OSSTUDY_MERIDIAN_MEDIA_HISTORY'):      # S3 sensitivity (decisions.md D16)
        s['media_history'] = os.environ['OSSTUDY_MERIDIAN_MEDIA_HISTORY']
    if os.environ.get('OSSTUDY_QUICK') == '1':
        s.update(chains=2, adapt=100, burnin=50, keep=100, quick=True)
    for key, allowed in S8_SETTINGS.items():      # S8 (decisions.md D50)
        if s.get(key) not in allowed:
            raise ValueError(f'{key}={s.get(key)!r}: the adapter knows {allowed}')
    if s.get('fit_window') == 'training':
        if s.get('kpi_scaling') or s.get('media_history') or s.get('prior_predictive') or s.get('route_check'):
            raise ValueError('fit_window=training cannot be combined with kpi_scaling, media_history, prior_predictive or route_check')
        s['holdout'] = 'none: the model is fitted on the training weeks alone (decisions.md D50)'
    return s


def _s8(settings: dict) -> bool:
    """Whether any setting of S8 (decisions.md D50) is on."""
    return bool(settings.get('kpi_type', 'non_revenue') != 'non_revenue' or settings.get('media_prior_type')
                or settings.get('fit_window') or settings.get('route_check'))


def require_within(dev, what: str) -> float:
    """S8 (decisions.md D50): a check's relative deviation must be a finite number within
    S8_TOLERANCE. A deviation that is not a number fails like one that is too large: `dev > limit`
    alone is false for NaN and would let it through."""
    if not (isinstance(dev, (int, float)) and np.isfinite(dev) and dev <= S8_TOLERANCE):
        raise ValueError(f'{what}: relative deviation {dev!r}, not a finite value within {S8_TOLERANCE}')
    return float(dev)


def _require_64_bit() -> dict:
    """S8 (decisions.md D50): the precision the frozen fits ran in, Meridian 2.1.0's default with the
    JAX backend. MERIDIAN_ENABLE_JAX_X64 must be unset, so that the default is what applies."""
    import jax
    from meridian import backend
    p = {'jax_enable_x64': bool(jax.config.jax_enable_x64), 'float_dtype': np.dtype(backend.float_dtype).name,
         'MERIDIAN_ENABLE_JAX_X64': os.environ.get('MERIDIAN_ENABLE_JAX_X64')}
    if not p['jax_enable_x64'] or p['float_dtype'] != 'float64' or p['MERIDIAN_ENABLE_JAX_X64'] is not None:
        raise RuntimeError(f'S8 requires Meridian\'s default 64-bit precision with MERIDIAN_ENABLE_JAX_X64 unset: {p}')
    return p


def _cube(df, geos, dates, cols):
    idx = pd.MultiIndex.from_product([geos, dates], names=['geography', 'date'])
    wide = df.set_index(['geography', 'date'])[list(cols)].reindex(idx)
    if wide.isna().any().any():
        raise ValueError('missing geography-weeks in the observed bundle')
    return wide.to_numpy(float).reshape(len(geos), len(dates), len(cols))


def _input_data(arrays, geos, times, media_times, channels, controls, kpi_type='non_revenue'):
    import xarray as xr
    from meridian.data import input_data as mdata
    kw = dict(
        kpi=xr.DataArray(arrays['kpi'], dims=['geo', 'time'], coords={'geo': geos, 'time': times}, name='kpi'),
        kpi_type=kpi_type,
        media=xr.DataArray(arrays['media'], dims=['geo', 'media_time', 'media_channel'],
                           coords={'geo': geos, 'media_time': media_times, 'media_channel': channels}, name='media'),
        media_spend=xr.DataArray(arrays['spend'], dims=['geo', 'time', 'media_channel'],
                                 coords={'geo': geos, 'time': times, 'media_channel': channels}, name='media_spend'),
        population=xr.DataArray(arrays['population'], dims=['geo'], coords={'geo': geos}, name='population'),
    )
    if controls:
        kw['controls'] = xr.DataArray(arrays['controls'], dims=['geo', 'time', 'control_variable'],
                                      coords={'geo': geos, 'time': times, 'control_variable': controls}, name='controls')
    return mdata.InputData(**kw)


def _fit_one(obs, product, settings, timer):
    """One Meridian model on one product's rows. Returns fitted, cells, totals, diagnostics."""
    from meridian.analysis import analyzer as manalyzer
    from meridian.model import knots as mknots
    from meridian.model import model as mmodel
    from meridian.model import spec as mspec

    frame = obs.frame[obs.frame['product'] == product]
    geos = sorted(frame['geography'].unique())
    init_d, train_d, test_d = obs.dates('init'), obs.dates('train'), obs.dates('test')
    if settings.get('media_history') == 'training':      # S3 sensitivity (decisions.md D16): no media before the first training week
        init_d = []
    training_only = settings.get('fit_window') == 'training'      # S8 (decisions.md D50): no held-out week in the model
    kpi_type = settings.get('kpi_type', 'non_revenue')
    model_d = train_d if training_only else train_d + test_d
    fmt = lambda ds: [pd.Timestamp(d).strftime('%Y-%m-%d') for d in ds]
    times, media_times = fmt(model_d), fmt(init_d + model_d)
    n_train, n_times, n_geos = len(train_d), len(model_d), len(geos)

    train = frame[frame['window'] == 'train']
    media_cols = [obs.media(c) for c in obs.channels]
    active = [c for c in obs.channels if train[obs.media(c)].sum() > 0]
    dropped = [c for c in obs.channels if c not in active]
    controls = [c for c in obs.controls if train[obs.control(c)].nunique() > 1]
    dropped_controls = [c for c in obs.controls if c not in controls]

    kpi = np.empty((n_geos, n_times))
    kpi[:, :n_train] = _cube(train, geos, train_d, ['kpi'])[:, :, 0]
    kpi[:, n_train:] = kpi[:, :n_train].mean(axis=1, keepdims=True)        # no held-out KPI exists here
    modelled = frame[frame['window'] != 'init']
    arrays = {
        'kpi': kpi,
        'media': _cube(frame, geos, init_d + model_d, [obs.media(c) for c in active]),
        'spend': _cube(modelled, geos, model_d, [obs.spend(c) for c in active]),
        'population': (train.groupby('geography')['population'].first().reindex(geos).to_numpy(float)
                       if obs.has_population else np.ones(n_geos)),
    }
    if controls:
        arrays['controls'] = _cube(modelled, geos, model_d, [obs.control(c) for c in controls])

    # knots: Meridian's automatic selection on the training weeks only
    train_arrays = {'kpi': kpi[:, :n_train], 'media': arrays['media'][:, :len(init_d) + n_train],
                    'spend': arrays['spend'][:, :n_train], 'population': arrays['population']}
    if controls:
        train_arrays['controls'] = arrays['controls'][:, :n_train]
    train_input = _input_data(train_arrays, geos, times[:n_train], media_times[:len(init_d) + n_train], active, controls, kpi_type)
    try:
        selected = [int(k) for k in np.asarray(mknots.AKS(train_input).automatic_knot_selection().knots).ravel()]
        aks_error = None
    except Exception as e:      # noqa: BLE001 - recorded; the model then has a single time-effect level
        selected, aks_error = [], f'{type(e).__name__}: {e}'
    knots = sorted(set(k for k in selected if 0 <= k < n_train)) or 1
    if isinstance(knots, list) and len(knots) == 1:
        knots = 1

    scaling, spec_kw = {'kpi_scaling': settings.get('kpi_scaling', 'all weeks')}, {}
    if settings.get('kpi_scaling') == 'training':
        scaling, spec_kw = _training_only_scaling(arrays, n_train, n_geos, n_times)      # S2 sensitivity (decisions.md D16)
    inp = _input_data(arrays, geos, times, media_times, active, controls, kpi_type)
    if settings.get('media_prior'):      # revision (decisions.md D38): the prior's mean and sd of the total media share
        if spec_kw:
            raise ValueError('media_prior cannot be combined with training-only KPI scaling')
        spec_kw, scaling['media_prior'] = _media_prior(inp, settings['media_prior'])
    if settings.get('media_prior_type'):      # S8 (decisions.md D50): Meridian's own default prior of that type
        if spec_kw:
            raise ValueError('media_prior_type cannot be combined with an explicit roi_m prior (kpi_scaling, media_prior)')
        spec_kw = {'media_prior_type': settings['media_prior_type']}
    holdout = np.array([False] * n_train + [True] * (n_times - n_train))
    if n_geos > 1:
        holdout = np.tile(holdout, (n_geos, 1))
    if training_only:
        spec = mspec.ModelSpec(max_lag=int(settings['max_lag']), knots=knots, **spec_kw)
    else:
        spec = mspec.ModelSpec(max_lag=int(settings['max_lag']), knots=knots, holdout_id=holdout, **spec_kw)
    mmm = mmodel.Meridian(input_data=inp, model_spec=spec)
    if training_only:      # the KPI scaling is the training weeks' by construction; recorded and checked all the same
        pc = kpi / arrays['population'][:, None]
        kt = mmm.kpi_transformer
        scaling = {'kpi_scaling': 'training weeks: the model holds no other week', 'training_mean': float(pc.mean()), 'training_sd': float(pc.std()),
                   'achieved_mean': float(np.asarray(kt.population_scaled_mean)), 'achieved_sd': float(np.asarray(kt.population_scaled_stdev))}
        if not (np.isclose(scaling['achieved_mean'], scaling['training_mean'], rtol=S8_TOLERANCE)
                and np.isclose(scaling['achieved_sd'], scaling['training_sd'], rtol=S8_TOLERANCE)):
            raise RuntimeError(f'the KPI scaling is not the training weeks\': {scaling}')
    if settings.get('kpi_scaling') == 'training':
        kt = mmm.kpi_transformer
        scaling.update(achieved_mean=float(np.asarray(kt.population_scaled_mean)), achieved_sd=float(np.asarray(kt.population_scaled_stdev)))
        if not (np.isclose(scaling['achieved_mean'], scaling['training_mean'], rtol=1e-6)
                and np.isclose(scaling['achieved_sd'], scaling['training_sd'], rtol=1e-6)):
            raise RuntimeError(f'training-only KPI scaling not achieved: {scaling}')
    timer.mark('data')
    if settings.get('prior_predictive'):      # revision (decisions.md D38): prior draws of the scored quantity, no fit
        default = mmodel.Meridian(input_data=inp, model_spec=mspec.ModelSpec(max_lag=int(settings['max_lag']), knots=knots, holdout_id=holdout))
        return _prior_predictive(mmm, default, manalyzer, times[:n_train], float(kpi[:, :n_train].sum()), active, settings, scaling)
    extra = {}
    if settings.get('target_accept') is not None:      # NUTS dual-averaging target; Meridian's own default when unset
        import immutabledict     # the JAX backend jit-compiles the sampler with this mapping as a static (hashable) argument
        extra['dual_averaging_kwargs'] = immutabledict.immutabledict({'target_accept_prob': float(settings['target_accept'])})
    mmm.sample_posterior(n_chains=int(settings['chains']), n_adapt=int(settings['adapt']), n_burnin=int(settings['burnin']),
                         n_keep=int(settings['keep']), seed=int(settings['seed']), **extra)
    timer.mark('fit')

    az = manalyzer.Analyzer(mmm)
    level = float(settings['interval'])
    fitted = np.asarray(az.expected_outcome(aggregate_geos=False, aggregate_times=False, use_kpi=True)).mean(axis=(0, 1))
    windows = {'train': times[:n_train], 'test': fmt(test_d)}
    state = {'product': product, 'az': az, 'active': active, 'dropped': dropped, 'test_times': windows['test'],
             'media': arrays['media'], 'n_test': len(test_d), 'new_route': training_only,
             'window': _window(obs, product, active, int(settings['max_lag']), kpi_type)}
    cells, totals, decision = [], [], {}
    for w, sel in windows.items():
        # (chain, draw, geo, channel): expected KPI with the channel as observed minus with it at zero in every
        # week (media_selected_times defaults to all), summed over the window's weeks
        if w == 'test' and training_only:      # the same quantity through new data: no week before it reaches the window
            inc = np.asarray(az.incremental_outcome(new_data=_window_tensors(state), use_kpi=True, selected_times=sel,
                                                    aggregate_geos=False, aggregate_times=True))
        else:
            inc = np.asarray(az.incremental_outcome(use_kpi=True, selected_times=sel, aggregate_geos=False, aggregate_times=True))
        flat = inc.reshape(-1, n_geos, len(active))
        mean = flat.mean(axis=0)
        lo, hi = interval(flat, level)
        for gi, geo in enumerate(geos):
            for ci, ch in enumerate(active):
                cells.append({'product': product, 'geography': geo, 'channel': ch, 'window': w,
                              'contribution': mean[gi, ci], 'lo': lo[gi, ci], 'hi': hi[gi, ci]})
            for ch in dropped:
                cells.append({'product': product, 'geography': geo, 'channel': ch, 'window': w, 'contribution': 0.0, 'lo': 0.0, 'hi': 0.0})
        tot = flat.sum(axis=1)
        tlo, thi = interval(tot, level)
        for ci, ch in enumerate(active):
            totals.append({'product': product, 'channel': ch, 'window': w, 'contribution': tot[:, ci].mean(), 'lo': tlo[ci], 'hi': thi[ci]})
        for ch in dropped:
            totals.append({'product': product, 'channel': ch, 'window': w, 'contribution': 0.0, 'lo': 0.0, 'hi': 0.0})
        decision[f'contribution_{w}'] = inc.sum(axis=2)            # (chain, draw, channel)
    fitted_rows = [{'product': product, 'geography': geo, 'window': 'train' if ti < n_train else 'test', 'date': times[ti],
                    'fitted': fitted[gi, ti]} for gi, geo in enumerate(geos) for ti in range(n_times)]
    s8_checks = {}
    if training_only:
        # S8's per-fit check, which needs no test week: the training weeks' contributions, summed over channels,
        # against the change in the expected outcome on the model's own weeks when all media is set to zero
        from meridian import backend
        from meridian.analysis.analyzer import DataTensors
        zero = np.asarray(az.expected_outcome(new_data=DataTensors(media=backend.to_tensor(np.zeros_like(arrays['media']))),
                                              aggregate_geos=False, aggregate_times=False, use_kpi=True)).mean(axis=(0, 1))
        removal, total = float((fitted - zero).sum()), float(decision['contribution_train'].mean(axis=(0, 1)).sum())
        s8_checks['train_removal_rel_dev'] = require_within(
            abs(removal - total) / max(abs(removal), 1e-12),
            f'{product}: the training contributions sum to {total}, the expected outcome falls by {removal} without media')
    state['contribution_test'] = decision['contribution_test'].mean(axis=(0, 1))      # (channel), for route_check
    timer.mark('predict')

    post = mmm.inference_data.posterior
    arrays_d = {name: np.asarray(post[name].transpose('chain', 'draw', ...).values) for name in post.data_vars}
    diag = _diag.summarize({**arrays_d, **decision})
    mcse = {w: _mcse_totals(decision[f'contribution_{w}'], active) for w in windows} if settings.get('mcse_totals') else None
    stats = mmm.inference_data.sample_stats
    n_div = int(np.asarray(stats['diverging']).sum()) if 'diverging' in stats else None
    extra = {}
    for key in ('n_steps', 'tree_size', 'leapfrogs_taken'):
        if key in stats:
            steps = np.asarray(stats[key])
            extra['max_tree_steps'] = int(steps.max())
            extra['tree_depth_saturated'] = int((steps >= 2 ** 10 - 1).sum())      # max_tree_depth 10, Meridian's default
            break
    timer.mark('diagnostics')
    s8 = {'s8': {'kpi_type': kpi_type, 'media_prior_type': settings.get('media_prior_type') or 'roi (Meridian\'s default)',
                 'fit_window': settings.get('fit_window') or 'training and test weeks', 'checks': s8_checks}} if _s8(settings) else {}
    return fitted_rows, cells, totals, state, {
        **{k: diag[k] for k in ('rhat_max', 'ess_bulk_min', 'ess_tail_min', 'n_scalars', 'n_constant', 'finite', 'worst', 'per_variable')},
        'divergences': n_div, **extra, 'sample_stats': sorted(stats.data_vars),
        'geos': geos, 'n_knots': knots if isinstance(knots, int) else len(knots),
        'knots': knots if isinstance(knots, list) else [0], 'aks_error': aks_error,
        'dropped_channels': dropped, 'dropped_controls': dropped_controls, 'controls': controls, 'kpi_scaling': scaling,
        'media_history': settings.get('media_history', 'all weeks'), 'n_media_times': len(media_times), 'n_times': n_times,
        'population': 'bundle' if obs.has_population else 'equal',
        'posterior_variables': sorted(arrays_d),
        **({'mcse_totals': mcse} if mcse is not None else {}),      # revision (decisions.md D38)
        **s8,                                                       # S8 (decisions.md D50)
    }


def _media_prior(inp, p: dict) -> tuple[dict, dict]:
    """Revision (decisions.md D38): an explicit roi_m prior with the given mean and sd of the total
    media share, built by Meridian's own function from the inputs Meridian passes to it
    (model/context.py, prior_broadcast: the summed KPI of the input data and the spend per channel
    over every geography and week). At Meridian's defaults (constants.P_MEAN, P_SD) the
    distribution's parameters equal those of the default prior; nothing else changes."""
    from meridian import constants
    from meridian.model import prior_distribution as mprior
    total = inp.get_total_spend()
    spend = total if len(total.shape) == 1 else np.sum(total, axis=(0,)) if len(total.shape) == 2 else np.sum(total, axis=(0, 1))
    dist = mprior._get_total_media_contribution_prior(np.sum(inp.kpi.values), spend, constants.ROI_M,
                                                      p_mean=float(p['mean']), p_sd=float(p['sd']))
    return ({'prior': mprior.PriorDistribution(roi_m=dist)},
            {'mean': float(p['mean']), 'sd': float(p['sd']), 'roi_m_loc': float(np.asarray(dist.loc)), 'roi_m_scale': float(np.asarray(dist.scale))})


def _roi_m_parameters(mmm) -> dict:
    d = mmm.prior_broadcast.roi_m
    d = getattr(d, 'distribution', d)
    return {'distribution': type(d).__name__, 'loc': np.asarray(d.loc, float).ravel().tolist(), 'scale': np.asarray(d.scale, float).ravel().tolist()}


def _prior_predictive(mmm, default, manalyzer, train_times, train_kpi, active, settings, scaling) -> dict:
    """Revision (decisions.md D38): draws from the prior of the total media share of the training
    window (the sum over channels of the scored removal contributions over the observed KPI), and
    the roi_m parameters of this model beside those of the same model with Meridian's default prior."""
    n = int(settings['prior_predictive'])
    mmm.sample_prior(n_draws=n, seed=int(settings['seed']))
    inc = np.asarray(manalyzer.Analyzer(mmm).incremental_outcome(use_posterior=False, use_kpi=True, selected_times=train_times,
                                                                 aggregate_geos=True, aggregate_times=True))
    by_channel = inc.reshape(-1, len(active)) / train_kpi
    share = by_channel.sum(axis=1)
    q = lambda x: {'mean': float(np.mean(x)), 'median': float(np.median(x)), 'q05': float(np.quantile(x, 0.05)), 'q95': float(np.quantile(x, 0.95))}
    return {'draws': int(share.size), 'train_kpi': train_kpi, 'total_media_share': q(share),
            'channel_share': {ch: q(by_channel[:, i]) for i, ch in enumerate(active)},
            'roi_m': _roi_m_parameters(mmm), 'roi_m_default': _roi_m_parameters(default), 'media_prior': scaling.get('media_prior')}


def _mcse_totals(draws: np.ndarray, channels: list) -> dict:
    """Revision (decisions.md D38): Monte Carlo error of the posterior mean of each scored channel
    total and of their sum. draws: (chain, draw, channel). The ESS is that of the mean: split
    chains, not rank-normalised (ArviZ's mcse_mean); the error is sd / sqrt(ESS)."""
    def one(x):
        x = np.asarray(x, float)
        ess, sd = _diag._ess(_diag._split(x)), float(x.std(ddof=1))
        ok = bool(np.isfinite(ess) and ess > 0)
        return {'mean': float(x.mean()), 'sd': sd, 'ess_mean': float(ess) if ok else None, 'mcse': sd / float(np.sqrt(ess)) if ok else None}
    return {'channels': {ch: one(draws[:, :, i]) for i, ch in enumerate(channels)}, 'sum': one(draws.sum(axis=2))}


def _training_only_scaling(arrays: dict, n_train: int, n_geos: int, n_times: int) -> tuple[dict, dict]:
    """S2 sensitivity (decisions.md D16): Meridian's KPI scaling and its default ROI prior built from the
    training weeks alone. Meridian scales the population-scaled KPI by its mean and standard deviation
    over every geography and week, held-out weeks included, and its default prior is LogNormal with
    mean p_mean * sum(KPI) / sum(spend) and sd p_sd * sum(KPI) / sqrt(sum(spend_c^2)) over all weeks.
    Here the held-out weeks (excluded from the likelihood) are filled with the training mean plus and
    minus the training sd in alternate weeks, so the scaling's mean and sd are exactly the training
    ones; and the same prior formula on the training weeks' KPI and spend is passed as an explicit
    roi_m prior (Meridian then does not apply its default). Fills `arrays['kpi']` in place."""
    from meridian import backend, constants
    from meridian.model import prior_distribution as mprior
    kpi, pop = arrays['kpi'], arrays['population']
    pc = kpi[:, :n_train] / pop[:, None]
    mean, sd = float(pc.mean()), float(pc.std())
    n_test = n_times - n_train
    if n_test % 2 or mean - sd <= 0:
        raise ValueError(f'training-only scaling needs an even number of held-out weeks and mean > sd ({n_test}, {mean}, {sd})')
    sign = np.where((np.arange(n_test)[None, :] + np.arange(n_geos)[:, None]) % 2 == 0, 1.0, -1.0)
    kpi[:, n_train:] = (mean + sign * sd) * pop[:, None]
    k = float(kpi[:, :n_train].sum())
    spend = arrays['spend'][:, :n_train, :].sum(axis=(0, 1))
    roi_mean, roi_sd = constants.P_MEAN * k / spend.sum(), constants.P_SD * k / np.sqrt((spend ** 2).sum())
    sigma = float(np.sqrt(np.log(roi_sd ** 2 / roi_mean ** 2 + 1)))
    mu = float(np.log(roi_mean * np.exp(-sigma ** 2 / 2)))
    prior = mprior.PriorDistribution(roi_m=backend.tfd.LogNormal(backend.cast(mu, backend.float_dtype), backend.cast(sigma, backend.float_dtype), name=constants.ROI_M))
    return ({'kpi_scaling': 'training', 'training_mean': mean, 'training_sd': sd, 'roi_prior_mean': roi_mean,
             'roi_prior_sd': roi_sd}, {'prior': prior})


def _window(obs, product, active: list, lag: int, kpi_type: str) -> dict:
    """S8 (decisions.md D50): what the test window's route passes as new data: the media of the last
    `lag` training weeks and of the test weeks, (geography, week, channel), and their dates. The
    adstock reaches back `lag` weeks, so no earlier week's media enters the test window."""
    frame = obs.frame[obs.frame['product'] == product]
    dates = obs.dates('train')[-lag:] + obs.dates('test')
    return {'dates': [pd.Timestamp(d).strftime('%Y-%m-%d') for d in dates], 'revenue': kpi_type == 'revenue',
            'media': _cube(frame, sorted(frame['geography'].unique()), dates, [obs.media(c) for c in active])}


def _window_tensors(st: dict, media: np.ndarray | None = None):
    """S8 (decisions.md D50): the new data of the test window's route: the media of the last max_lag
    training weeks and of the test weeks (or `media`, the same weeks rewritten) with their dates,
    and, for a revenue outcome, revenue_per_kpi as ones, which Meridian holds for the model's own
    weeks and requires in new data of another length."""
    from meridian import backend
    from meridian.analysis.analyzer import DataTensors
    w = st['window']
    m = w['media'] if media is None else media
    extra = {'revenue_per_kpi': backend.to_tensor(np.ones(m.shape[:2]))} if w['revenue'] else {}
    return DataTensors(media=backend.to_tensor(m), time=w['dates'], **extra)


def _window_response(az, st: dict, m: float, n_ch: int) -> np.ndarray:
    """S8: the window-plan response at multiplier m through new data, per channel (posterior mean)."""
    return np.asarray(az.incremental_outcome(new_data=_window_tensors(st), use_kpi=True, selected_times=st['test_times'],
                                             media_selected_times=st['test_times'], scaling_factor0=0.0, scaling_factor1=float(m),
                                             aggregate_geos=True, aggregate_times=True)).reshape(-1, n_ch).mean(axis=0)


def _window_removal(az, st: dict, m: float, n_ch: int) -> np.ndarray:
    """S8: the test window's outcome with its media rewritten to m times the observed (the earlier
    weeks as observed) minus the same with no media in any of the weeks, per channel. A path that
    uses neither the scaling factors nor media_selected_times."""
    media = st['window']['media'].copy()
    media[:, -st['n_test']:] *= float(m)
    return np.asarray(az.incremental_outcome(new_data=_window_tensors(st, media), use_kpi=True, selected_times=st['test_times'],
                                             aggregate_geos=True, aggregate_times=True)).reshape(-1, n_ch).mean(axis=0)


def _response_new_route(states: list, grid: list, clock) -> dict:
    """S8 (decisions.md D50): the window-plan response of a model that holds no test week, and its
    check. expected_outcome refuses new data of another length, so the frozen check cannot run; at
    the grid's ends the response, summed over channels, is compared instead with the difference of
    two removals computed from rewritten media: window media at m minus window media at zero."""
    curves, checks = [], {}
    for st in states:
        n_ch = len(st['active'])
        curve = np.array([clock.step(_window_response, st['az'], st, m, n_ch) for m in grid])      # (multiplier, channel)
        at_zero = clock.step(_window_removal, st['az'], st, 0.0, n_ch)
        for i in (0, len(grid) - 1):
            j = float((clock.step(_window_removal, st['az'], st, grid[i], n_ch) - at_zero).sum())
            checks[f"{st['product']} m={grid[i]}"] = require_within(
                abs(j - float(curve[i].sum())) / max(abs(j), 1e-12),
                f"{st['product']}: the window-plan response at m = {grid[i]} against the rewritten-media removals")
        curves += [{'product': st['product'], 'channel': ch, 'values': curve[:, ci].tolist()} for ci, ch in enumerate(st['active'])]
        curves += [{'product': st['product'], 'channel': ch, 'values': [0.0] * len(grid)} for ch in st['dropped']]
    return {'curves': curves, 'checks': {'rewritten_media_removal_rel_dev': checks}, 'route': 'new_data (decisions.md D50)'}


def deviation(new, old) -> dict:
    """How far `new` is from `old`, element by element. Where old is not zero, |new - old| / |old|
    must be within S8_TOLERANCE: every element is held to the limit on its own, so a small channel
    beside a large one is not excused by the large one. Where old is zero, new must be zero too (a
    channel with no media in the weeks gives exactly zero by either route). Reported: the largest
    absolute difference, the largest of |old|, the largest relative difference, the number of
    zero references and how many of them differ, and whether everything agrees."""
    new, old = np.asarray(new, float), np.asarray(old, float)
    if new.shape != old.shape or not old.size or not (np.isfinite(new).all() and np.isfinite(old).all()):
        return {'max_abs': None, 'scale': None, 'max_elementwise_rel': None, 'zero_reference': 0, 'zero_reference_differs': 0, 'within': False}
    diff, nz = np.abs(new - old), old != 0
    rel = diff[nz] / np.abs(old[nz])
    zero_differs = int((new[~nz] != 0).sum())
    return {'max_abs': float(diff.max()), 'scale': float(np.abs(old).max()), 'max_elementwise_rel': float(rel.max()) if rel.size else 0.0,
            'zero_reference': int((~nz).sum()), 'zero_reference_differs': zero_differs,
            'within': bool((rel <= S8_TOLERANCE).all() and zero_differs == 0)}


def _route_check(states: list, grid: list) -> dict:
    """S8, check 2 (decisions.md D50), on a model that holds the test weeks: the window-plan response
    at every multiplier and the test window's contributions, by the new_data route against the
    frozen route (the model's own weeks)."""
    out = {}
    for st in states:
        az, n_ch, sel = st['az'], len(st['active']), st['test_times']
        frozen = np.array([np.asarray(az.incremental_outcome(use_kpi=True, selected_times=sel, media_selected_times=sel, scaling_factor0=0.0,
                                                             scaling_factor1=float(m), aggregate_geos=True, aggregate_times=True)
                                      ).reshape(-1, n_ch).mean(axis=0) for m in grid])
        new = np.array([_window_response(az, st, m, n_ch) for m in grid])
        contribution = np.asarray(az.incremental_outcome(new_data=_window_tensors(st), use_kpi=True, selected_times=sel,
                                                         aggregate_geos=True, aggregate_times=True)).reshape(-1, n_ch).mean(axis=0)
        out[st['product']] = {'response': deviation(new, frozen), 'contribution': deviation(contribution, st['contribution_test']),
                              'multipliers': len(grid), 'channels': n_ch, 'weeks_in_new_data': len(st['window']['dates'])}
    return {'tolerance': S8_TOLERANCE, 'products': out, 'ok': all(v['response']['within'] and v['contribution']['within'] for v in out.values())}


def _response(states: list, grid: list, clock) -> dict:
    """The window-plan response of every product's channels (module docstring), and its check: at the
    grid's ends, the sum over channels equals the change in Analyzer.expected_outcome when the window
    media itself is rewritten (new_data, every channel at once) against the window media at zero, a
    path that does not use the scaling factors or the two time selections."""
    from meridian import backend
    from meridian.analysis.analyzer import DataTensors

    def incremental(az, sel, m, n_ch):
        return np.asarray(az.incremental_outcome(use_kpi=True, selected_times=sel, media_selected_times=sel, scaling_factor0=0.0,
                                                 scaling_factor1=float(m), aggregate_geos=True, aggregate_times=True)).reshape(-1, n_ch).mean(axis=0)

    def joint(az, media, n_test, m):
        out = []
        for x in (np.where(np.arange(media.shape[1])[None, :, None] >= media.shape[1] - n_test, media * m, media),
                  np.where(np.arange(media.shape[1])[None, :, None] >= media.shape[1] - n_test, 0.0, media)):
            e = np.asarray(az.expected_outcome(new_data=DataTensors(media=backend.to_tensor(x.astype(media.dtype))),
                                               aggregate_geos=True, aggregate_times=False, use_kpi=True))
            out.append(e[..., -n_test:].sum(axis=-1))
        return float((out[0] - out[1]).mean())
    if any(st['new_route'] for st in states):      # S8 (decisions.md D50): the model holds no test week
        return _response_new_route(states, grid, clock)
    curves, checks = [], {}
    for st in states:
        n_ch = len(st['active'])
        curve = np.array([clock.step(incremental, st['az'], st['test_times'], m, n_ch) for m in grid])      # (multiplier, channel)
        for i in (0, len(grid) - 1):
            j = clock.step(joint, st['az'], st['media'], st['n_test'], grid[i])
            dev = abs(j - float(curve[i].sum())) / max(abs(j), 1e-12)
            checks[f"{st['product']} m={grid[i]}"] = dev
            if dev > JOINT_TOLERANCE:
                raise ValueError(f"{st['product']}: the window-plan response at m = {grid[i]} differs from the rewritten-media "
                                 f"expected outcome by {dev:.2e} (relative)")
        curves += [{'product': st['product'], 'channel': ch, 'values': curve[:, ci].tolist()} for ci, ch in enumerate(st['active'])]
        curves += [{'product': st['product'], 'channel': ch, 'values': [0.0] * len(grid)} for ch in st['dropped']]
    return {'curves': curves, 'checks': {'joint_expected_outcome_rel_dev': checks}}


def run(configuration: str, dataset: str, output: str) -> None:
    settings = settings_for(configuration)
    with recording(output, engine_version, settings) as out:
        timer = out['_timer']
        mode = configuration.split('/')[1]
        obs = bundle.load_observed(dataset, MODES[mode])
        if mode in ('national', 'geo') and obs.products != ['all']:
            raise ValueError(f'{configuration} expects a single-product bundle, found {obs.products}')
        import meridian   # noqa: F401 - the import is part of the iteration
        from meridian.backend import config as mconfig
        if str(mconfig.get_backend()).lower().split('.')[-1] != settings['backend']:
            raise RuntimeError(f"Meridian backend is {mconfig.get_backend()}, the study freezes {settings['backend']}")
        if _s8(settings):      # S8 (decisions.md D50)
            out['precision'] = _require_64_bit()
        timer.mark('import')
        fitted, cells, totals, states, models = [], [], [], [], {}
        if settings.get('prior_predictive'):      # revision (decisions.md D38): no fit, no fit outputs
            out['prior_predictive'] = {product: _fit_one(obs, product, settings, timer) for product in obs.products}
            out['diagnostics'] = {'bayesian': True, 'prior_only': True}
            timer.mark('prior')
            return
        for product in obs.products:
            f, c, t, st, d = _fit_one(obs, product, settings, timer)
            fitted += f
            cells += c
            totals += t
            states.append(st)
            models[product] = d
        out['fitted'], out['cells'], out['totals'] = fitted, cells, totals
        if settings.get('fit_window') == 'training':      # S8 (decisions.md D50): the scorer reads this field
            out['heldout_prediction'] = {'computed': False, 'why': 'the model holds the training weeks only, and Meridian\'s expected_outcome '
                                                                   'refuses new data of another length (decisions.md D50)'}
        divs = [m['divergences'] for m in models.values()]
        out['diagnostics'] = {
            'bayesian': True, 'models': models,
            'rhat_max': max(m['rhat_max'] for m in models.values()) if all(m['rhat_max'] is not None for m in models.values()) else None,
            'ess_bulk_min': min(m['ess_bulk_min'] for m in models.values()) if all(m['ess_bulk_min'] is not None for m in models.values()) else None,
            'ess_tail_min': min(m['ess_tail_min'] for m in models.values()) if all(m['ess_tail_min'] is not None for m in models.values()) else None,
            'divergences': sum(divs) if all(d is not None for d in divs) else None,
            'finite': all(m['finite'] for m in models.values()),
            'kept_draws_per_model': int(settings['chains']) * int(settings['keep']),
        }
        grid = settings['allocation_grid']
        allocation_response(out, load(), grid, lambda clock: _response(states, grid, clock))
        timer.mark('response')
        if settings.get('route_check'):      # S8, check 2 (decisions.md D50)
            out['route_check'] = _route_check(states, grid)
            timer.mark('route_check')


if __name__ == '__main__':
    run(*parse_args())
