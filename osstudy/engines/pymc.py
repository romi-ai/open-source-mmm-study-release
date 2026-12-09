"""PyMC-Marketing (pymc_marketing.mmm.multidimensional.MMM) fitted to one observed bundle.

Configurations (configs/oss_laptop_v1.yaml):
    pymc/national   national-brand     dims ()
    pymc/geo        geo-brand          dims ('geo',)
    pymc/product    national-product   dims ('product',)

Model (docs/oss_laptop_v1/decisions.md records the reasons): GeometricAdstock(l_max) then
LogisticSaturation, the package's default prior families and hyperparameters; Normal likelihood;
the package's default max scaling; controls as control columns, standardised on the training
weeks, less any constant in training;
calendar from the dates alone: `yearly_seasonality` Fourier modes and a linear trend column `t`
(0 at the first training week, 1 at the last), the package's documented example treatment.

Pooling under dims. pymc/geo: the adstock and saturation SHAPE parameters (alpha, lam) are one per
channel, shared by the geographies; the effect size beta is per geography and channel (settings
media_params 'shared_shape'). The package's default under dims gives every parameter per
geography with independent priors ('per_cell'), and 'shared' gives one set per channel. pymc/product:
'per_cell' always, since each product has its own media and response.

Per-capita data (decisions.md D72; exploratory, off unless the setting per_capita is given, and
only for pymc/geo on data that have a population). The model frame then holds each geography's
media and KPI divided by its population. Everything that leaves the model in KPI units (the
contributions per draw, the expected KPI, the window-plan passes) is multiplied by the
geography's population before it is summed over geographies or summarized, so the outputs, the
checks and the diagnostics below are in KPI units as without the setting.

Media history. The model's adstock starts from zero at the first training week: the package has
no input for media before the first KPI week, so the bundle's initialization weeks are not used.

Out of sample. One forward pass over the training and test weeks with the fitted posterior: the
training weeks reproduce the in-sample contributions (checked), the test weeks carry the
training weeks' adstock. Contributions: the model is additive in scaled units and a channel's term
depends only on its own media, with saturation(0) = 0, so the removal contribution of a channel
is its channel_contribution term for every draw (checked by a direct ablation of one channel).

Allocation response (decisions.md D11), after the outputs and diagnostics, under the allocation
clock (_common.allocation_response). Per multiplier m of the allocation grid, one forward pass with
every channel's test-week media multiplied by m (a channel's term depends on its own media only, so
one pass gives every channel's curve); the window-plan response is the channel's contribution
summed over the test weeks minus the same with the test-week media at zero, earlier weeks as
observed, the posterior mean. New data replaces channel_data only: the fitted channel_scale and
target_scale stay fixed. Checks: the pass at m = 1 reproduces the test-window contributions above,
and at the grid's top the summed curves equal the change in the expected KPI (mu) itself.
"""
from __future__ import annotations

import importlib.metadata as md
import os
import sys

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
if 'PYTENSOR_FLAGS' not in os.environ:
    os.environ['PYTENSOR_FLAGS'] = 'cxx='         # no C backend: sampling and prediction run in JAX / numba
_CHAINS = os.environ.get('OSSTUDY_CHAINS', '4')
os.environ.setdefault('XLA_FLAGS', f'--xla_force_host_platform_device_count={_CHAINS}')   # NumPyro: one device per chain

from ._common import allocation_grid, allocation_response, interval, overrides as _overrides, parse_args, recording   # starts the process timer

import warnings

import numpy as np
import pandas as pd

from .. import bundle
from ..config import load
from . import _diag

MODES = {'national': ('national-brand', ()), 'geo': ('geo-brand', ('geo',)), 'product': ('national-product', ('product',))}
DIM_COLUMNS = {'geo': 'geography', 'product': 'product'}
DATE, TARGET, TREND = 'date', 'y', 't'
CHECK_TOLERANCE = 1e-6


def engine_version() -> str:
    names = ('pymc-marketing', 'pymc', 'pytensor', 'numpyro', 'nutpie', 'jax', 'numpy')
    return ', '.join(f'{n} {md.version(n)}' for n in names)


def settings_for(configuration: str) -> dict:
    study = load()
    s = study.engine_settings('pymc')
    mode = configuration.split('/')[1]
    s.update(configuration=configuration, adstock='geometric', saturation='logistic', trend='linear control t',
             media_history='none (adstock from zero at the first training week)',
             interval=study.raw['scoring']['interval'], allocation_grid=allocation_grid(study))
    if mode == 'product':
        s['media_params'] = 'per_cell'
    if mode == 'national':
        s['media_params'] = 'not applicable'
    s.update(_overrides())
    if os.environ.get('OSSTUDY_QUICK') == '1':
        s.update(chains=2, tune=200, draws=200, quick=True)
    return s


def _media_transforms(settings, dims, beta_sigma=None):
    from pymc_marketing.mmm import GeometricAdstock, LogisticSaturation
    from pymc_extras.prior import Prior
    l_max = int(settings['adstock_l_max'])
    adstock, saturation = GeometricAdstock(l_max=l_max), LogisticSaturation()
    if beta_sigma is not None:      # second revision (decisions.md D44): the documented spend-share prior, national model only
        return adstock, LogisticSaturation(priors={'beta': Prior('HalfNormal', sigma=np.asarray(beta_sigma, float), dims='channel')})
    mode = settings['media_params']
    if not dims or mode in ('per_cell', 'not applicable'):
        return adstock, saturation

    def per_channel(p):
        return Prior(p.distribution, dims='channel', **p.parameters)
    a = {k: per_channel(p) for k, p in adstock.default_priors.items()}
    s = {k: per_channel(p) for k, p in saturation.default_priors.items()}
    if mode == 'shared_shape':
        s.pop('beta')                         # beta keeps the package default: per cell and channel
    elif mode != 'shared':
        raise ValueError(f'media_params must be shared_shape, shared or per_cell, not {mode!r}')
    return GeometricAdstock(l_max=l_max, priors=a), LogisticSaturation(priors=s)


def _frame(df, dims, channels, controls, obs, first_week, control_stats, n_train):
    """The model frame. Controls are standardised with their TRAINING mean and sd (the package does
    not scale controls and says to; its prior on a control coefficient is Normal(0, 2) on a target
    scaled to at most 1); the trend runs from 0 at the first training week to 1 at the last."""
    X = pd.DataFrame({DATE: pd.to_datetime(df['date'])})
    for d in dims:
        X[d] = df[DIM_COLUMNS[d]].astype(str).to_numpy()
    for c in channels:
        X[c] = df[obs.media(c)].to_numpy(float)
    for c in controls:
        mean, sd = control_stats[c]
        X[c] = (df[obs.control(c)].to_numpy(float) - mean) / sd
    X[TREND] = (pd.to_datetime(df['date']) - first_week).dt.days.to_numpy() / 7.0 / max(n_train - 1, 1)
    return X


def _per_capita(X, df, channels):
    """decisions.md D72: the model frame with every channel's media divided by the row's population,
    the KPI per capita, and the population of each geography (one positive value over the rows).
    Every row has to have a finite, positive population: a grouped minimum and maximum skip a
    missing value and pass an infinite one (D74, after the fits of D72; their data pass both checks)."""
    pop = df['population'].to_numpy(float)
    if not (np.isfinite(pop).all() and (pop > 0).all()):
        raise ValueError('per_capita needs a finite, positive population in every row of the model')
    by_geo = df.groupby(df['geography'].astype(str))['population'].agg(['min', 'max'])
    if not (by_geo['min'] == by_geo['max']).all():
        raise ValueError('per_capita needs one population per geography over the weeks of the model')
    X = X.copy()
    X[channels] = X[channels].to_numpy(float) / pop[:, None]
    return X, df['kpi'].to_numpy(float) / pop, by_geo['max']


def _rel_dev(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-12))


def _prior_predictive(mmm, X_train, y_train, n: int, seed: int) -> dict:
    """Revision (decisions.md D38): draws from the prior of the total media share of the training
    window: the sum over channels (and cells) of the channel contributions, which the adapter's
    removal check equates with the scored removal contributions, over the observed KPI."""
    mmm.sample_prior_predictive(X_train, y_train, samples=n, random_seed=seed, extend_idata=True, combined=False)
    scale = np.asarray(mmm.scalers['_target'])
    if scale.size != 1:
        raise RuntimeError('the target scale is not a single number; the KPI conversion below assumes one')
    c = mmm.idata['prior']['channel_contribution'] * float(scale.max())
    kpi = float(np.asarray(y_train, float).sum())
    by_channel = (c.sum([d for d in c.dims if d not in ('chain', 'draw', 'channel')]) / kpi).stack(sample=('chain', 'draw')).transpose('sample', 'channel')
    share = by_channel.sum('channel').values
    q = lambda x: {'mean': float(np.mean(x)), 'median': float(np.median(x)), 'q05': float(np.quantile(x, 0.05)), 'q95': float(np.quantile(x, 0.95))}
    return {'draws': int(share.size), 'train_kpi': kpi, 'total_media_share': q(share),
            'channel_share': {str(ch): q(by_channel.sel(channel=ch).values) for ch in by_channel['channel'].values}}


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


def run(configuration: str, dataset: str, output: str) -> None:
    settings = settings_for(configuration)
    with recording(output, engine_version, settings) as out:
        timer = out['_timer']
        mode = configuration.split('/')[1]
        view, dims = MODES[mode]
        obs = bundle.load_observed(dataset, view)
        warnings.filterwarnings('ignore', category=FutureWarning)
        import pytensor
        from pymc_marketing.mmm.multidimensional import MMM
        timer.mark('import')

        key = ['date', 'geography', 'product']
        train = obs.window('train').sort_values(key).reset_index(drop=True)
        full = obs.window('train', 'test').sort_values(key).reset_index(drop=True)
        for d in dims:
            if train[DIM_COLUMNS[d]].nunique() < 2:
                raise ValueError(f'{dataset}: dim {d!r} has a single level')
        if not dims and (train['geography'].nunique() != 1 or train['product'].nunique() != 1):
            raise ValueError(f'{configuration} needs one series, {dataset} {view} has more')
        cell_cols = [DIM_COLUMNS[d] for d in dims]
        # a channel is dropped only when it has no training media in ANY cell (it carries no information)
        dropped = [c for c in obs.channels if not (train[obs.media(c)] != 0).any()]
        channels = [c for c in obs.channels if c not in dropped]
        dropped_controls = [c for c in obs.controls if train[obs.control(c)].nunique() <= 1]
        controls = [c for c in obs.controls if c not in dropped_controls]
        first_week = pd.to_datetime(train['date']).min()
        control_stats = {c: (float(train[obs.control(c)].mean()), float(train[obs.control(c)].std())) for c in controls}
        n_train = train['date'].nunique()
        X_train = _frame(train, dims, channels, controls, obs, first_week, control_stats, n_train)
        X_full = _frame(full, dims, channels, controls, obs, first_week, control_stats, n_train)
        y_train = pd.Series(train['kpi'].to_numpy(float), name=TARGET)

        pop = None
        if settings.get('per_capita'):      # exploratory (decisions.md D72)
            if dims != ('geo',) or not obs.has_population or settings.get('prior_predictive'):
                raise ValueError('per_capita is for a fit of the geographic configuration on data that have a population')
            import xarray as xr
            X_full, _, by_geo = _per_capita(X_full, full, channels)
            X_train, y_pc, by_geo_train = _per_capita(X_train, train, channels)
            if not by_geo.equals(by_geo_train):
                raise ValueError('the population of a geography differs between the training and the test weeks')
            y_train = pd.Series(y_pc, name=TARGET)
            pop = xr.DataArray(by_geo.to_numpy(float), dims='geo', coords={'geo': by_geo.index.to_numpy()})

        def kpi_units(da):
            """Per-capita KPI back to KPI, geography by geography; the array itself without the setting."""
            if pop is None:
                return da
            scaled = da * pop.sel(geo=da['geo'].values)      # a KeyError if a geography of the model has no population here
            if dict(scaled.sizes) != dict(da.sizes):
                raise RuntimeError('the populations did not align with the geographies of the model')
            return scaled.transpose(*da.dims)

        beta_prior = None
        if settings.get('beta_prior'):      # second revision (decisions.md D44)
            if settings['beta_prior'] != 'spend_share' or dims:
                raise ValueError("beta_prior must be 'spend_share', and only the national model takes it")
            spend = np.array([float(train[obs.spend(c)].sum()) for c in channels])
            if not (spend > 0).all():
                raise ValueError('beta_prior spend_share needs positive training spend in every channel of the model')
            share = spend / spend.sum()
            beta_prior = {'kind': 'spend_share', 'distribution': 'HalfNormal', 'spend_share': dict(zip(channels, share.tolist())),
                          'sigma': dict(zip(channels, (len(channels) * share).tolist()))}
        adstock, saturation = _media_transforms(settings, dims, None if beta_prior is None else list(beta_prior['sigma'].values()))
        mmm = MMM(date_column=DATE, channel_columns=channels, control_columns=controls + [TREND], target_column=TARGET,
                  adstock=adstock, saturation=saturation, dims=dims or None,
                  yearly_seasonality=int(settings['yearly_seasonality']))
        timer.mark('data')
        if settings.get('prior_predictive'):      # revision (decisions.md D38): prior draws of the scored quantity, no fit
            out['prior_predictive'] = {'all': _prior_predictive(mmm, X_train, y_train, int(settings['prior_predictive']), int(settings['seed']))}
            out['diagnostics'] = {'bayesian': True, 'prior_only': True, **({'beta_prior': beta_prior} if beta_prior else {})}
            timer.mark('prior')
            return
        fit_kwargs = dict(chains=int(settings['chains']), tune=int(settings['tune']), draws=int(settings['draws']),
                          random_seed=int(settings['seed']), progressbar=False, target_accept=float(settings['target_accept']),
                          nuts_sampler=settings['nuts_sampler'])
        if settings['nuts_sampler'] == 'nutpie':
            fit_kwargs['cores'] = int(settings['chains'])
        mmm.fit(X=X_train, y=y_train, **fit_kwargs)
        timer.mark('fit')

        post = mmm.idata['posterior']
        scale = float(np.asarray(mmm.scalers['_target']).max())
        if np.asarray(mmm.scalers['_target']).size != 1:
            raise RuntimeError('the target scale is not a single number; the KPI conversion below assumes one')
        pp = mmm.sample_posterior_predictive(X_full, extend_idata=False, combined=True, var_names=['channel_contribution', 'mu'],
                                             progressbar=False, compile_kwargs={'mode': 'JAX'})
        contrib = kpi_units(pp['channel_contribution'].transpose('sample', 'date', *dims, 'channel') * scale)     # KPI units
        mu = kpi_units(pp['mu'].transpose('sample', 'date', *dims) * scale)
        train_dates = pd.DatetimeIndex(sorted(pd.to_datetime(train['date']).unique()))
        test_dates = pd.DatetimeIndex(sorted(pd.to_datetime(obs.window('test')['date']).unique()))
        if len(contrib['date']) != len(train_dates) + len(test_dates):
            raise RuntimeError(f"prediction covers {len(contrib['date'])} weeks, expected {len(train_dates) + len(test_dates)}")

        # check 1: the training weeks of the train + test pass are the in-sample contributions
        insample = kpi_units(post['channel_contribution'].mean(('chain', 'draw')).transpose('date', *dims, 'channel') * scale)
        dev_carry = _rel_dev(contrib.mean('sample').sel(date=train_dates).values, insample.values)
        if dev_carry > CHECK_TOLERANCE:
            raise RuntimeError(f'forward prediction does not reproduce the in-sample channel contributions ({dev_carry:.2e})')
        # check 2: a direct removal of the largest channel equals its contribution term
        top = str(contrib.sel(date=train_dates).mean('sample').sum(['date', *dims]).idxmax('channel').item())
        X_abl = X_full.copy()
        X_abl[top] = 0.0
        mu_abl = kpi_units(mmm.sample_posterior_predictive(X_abl, extend_idata=False, combined=True, var_names=['mu'], progressbar=False,
                                                           compile_kwargs={'mode': 'JAX'})['mu'].transpose('sample', 'date', *dims) * scale)
        dev_abl = _rel_dev((mu - mu_abl).mean('sample').values, contrib.sel(channel=top).mean('sample').values)
        if dev_abl > CHECK_TOLERANCE:
            raise RuntimeError(f'removal of {top} differs from its contribution term ({dev_abl:.2e}); additivity fails')

        level = float(settings['interval'])
        cells_index = (train[cell_cols].drop_duplicates().astype(str).itertuples(index=False, name=None) if dims else [()])
        cells_index = sorted(cells_index)
        label = {'geo': lambda v: ('all', v), 'product': lambda v: (v, 'national')}
        cells, totals, fitted_rows, decision, mcse = [], [], [], {}, {}
        mu_mean = mu.mean('sample')
        for w, dates in (('train', train_dates), ('test', test_dates)):
            win = contrib.sel(date=dates).sum('date')                     # (sample, *dims, channel)
            decision[f'contribution_{w}'] = win
            for cell in cells_index:
                product, geography = label[dims[0]](cell[0]) if dims else ('all', 'national')
                sel = win.sel({dims[0]: cell[0]}) if dims else win
                mean = sel.mean('sample').values
                lo, hi = interval(sel.values, level)
                for ci, ch in enumerate(channels):
                    cells.append({'product': product, 'geography': geography, 'channel': ch, 'window': w,
                                  'contribution': mean[ci], 'lo': lo[ci], 'hi': hi[ci]})
                for ch in dropped:
                    cells.append({'product': product, 'geography': geography, 'channel': ch, 'window': w,
                                  'contribution': 0.0, 'lo': 0.0, 'hi': 0.0})
                series = (mu_mean.sel({dims[0]: cell[0]}) if dims else mu_mean).sel(date=dates).values
                fitted_rows += [{'product': product, 'geography': geography, 'window': w, 'date': d.strftime('%Y-%m-%d'),
                                 'fitted': v} for d, v in zip(dates, series)]
            # totals per product: summed over geographies, per draw
            if dims == ('geo',):
                groups = {'all': win.sum('geo')}
            elif dims == ('product',):
                groups = {str(p): win.sel(product=p) for p in win['product'].values}
            else:
                groups = {'all': win}
            for product, g in groups.items():
                if settings.get('mcse_totals'):      # revision (decisions.md D38)
                    v = g.transpose('sample', 'channel').values
                    mcse.setdefault(w, {})[product] = _mcse_totals(v.reshape(int(post.sizes['chain']), int(post.sizes['draw']), v.shape[1]), channels)
                mean = g.mean('sample').values
                lo, hi = interval(g.values, level)
                for ci, ch in enumerate(channels):
                    totals.append({'product': product, 'channel': ch, 'window': w, 'contribution': mean[ci], 'lo': lo[ci], 'hi': hi[ci]})
                for ch in dropped:
                    totals.append({'product': product, 'channel': ch, 'window': w, 'contribution': 0.0, 'lo': 0.0, 'hi': 0.0})
        out['fitted'], out['cells'], out['totals'] = fitted_rows, cells, totals
        timer.mark('predict')

        free = [v.name for v in mmm.model.free_RVs]
        n_chains, n_draws = int(post.sizes['chain']), int(post.sizes['draw'])
        arrays = {name: post[name].transpose('chain', 'draw', ...).values for name in free}
        for name, win in decision.items():        # (sample, ...) -> (chain, draw, ...); `sample` stacks chain then draw
            v = win.values
            arrays[name] = v.reshape(n_chains, n_draws, *v.shape[1:])
        order_ok = bool((np.asarray(pp['chain'].values).reshape(n_chains, n_draws) == np.arange(n_chains)[:, None]).all())
        if not order_ok:
            raise RuntimeError('posterior predictive samples are not ordered chain by chain')
        diag = _diag.summarize(arrays)
        stats = mmm.idata['sample_stats']
        max_depth = 10
        out['diagnostics'] = {
            'bayesian': True,
            **{k: diag[k] for k in ('rhat_max', 'ess_bulk_min', 'ess_tail_min', 'n_scalars', 'n_constant', 'finite', 'worst', 'per_variable')},
            'divergences': int(np.asarray(stats['diverging']).sum()),
            'tree_depth_saturated': int((np.asarray(stats['tree_depth']) >= max_depth).sum()) if 'tree_depth' in stats else None,
            'kept_draws_per_model': n_chains * n_draws,
            'free_parameters': free, 'media_param_dims': {v: list(mmm.model.named_vars_to_dims.get(v, ())) for v in
                                                           ('adstock_alpha', 'saturation_lam', 'saturation_beta')},
            'dims': list(dims), 'controls': controls + [TREND], 'dropped_channels': dropped, 'dropped_controls': dropped_controls,
            'target_scale': scale, 'pytensor_cxx': pytensor.config.cxx or None,
            'check_insample_deviation': dev_carry, 'check_removal_channel': top, 'check_removal_deviation': dev_abl,
            'xla_flags': os.environ.get('XLA_FLAGS'),
            **({'mcse_totals': mcse} if settings.get('mcse_totals') else {}),      # revision (decisions.md D38)
            **({'beta_prior': beta_prior} if beta_prior else {}),                    # second revision (decisions.md D44)
            # exploratory (decisions.md D72); target_scale above is then the largest KPI per capita
            **({'per_capita': {'population': {str(g): float(v) for g, v in zip(pop['geo'].values, pop.values)}}} if pop is not None else {}),
        }
        timer.mark('diagnostics')

        grid = settings['allocation_grid']
        test_rows = pd.to_datetime(X_full[DATE]).isin(test_dates).to_numpy()
        insample_test = contrib.sel(date=test_dates).sum('date').mean('sample').transpose(*dims, 'channel').values

        def window_pass(m):
            """Test-window channel contributions (*dims, channel) and expected KPI (*dims) with every
            channel's test-week media x m, KPI units, posterior mean."""
            X = X_full.copy()
            X.loc[test_rows, channels] = X_full.loc[test_rows, channels].to_numpy(float) * m
            p = mmm.sample_posterior_predictive(X, extend_idata=False, combined=True, var_names=['channel_contribution', 'mu'],
                                                progressbar=False, compile_kwargs={'mode': 'JAX'})
            c = kpi_units(p['channel_contribution'].sel(date=test_dates).sum('date') * scale).mean('sample').transpose(*dims, 'channel')
            return c, float(kpi_units(p['mu'].sel(date=test_dates).sum('date') * scale).mean('sample').sum())

        def compute(clock):
            passes = {}
            for m in [0.0, 1.0, *grid]:
                if float(m) not in passes:
                    passes[float(m)] = clock.step(window_pass, float(m))
            curve = [passes[float(m)][0] - passes[0.0][0] for m in grid]
            dev_one = _rel_dev(passes[1.0][0].values, insample_test)          # m = 1 reproduces the contributions above
            hi = float(grid[-1])
            mu_gain, curve_gain = passes[hi][1] - passes[0.0][1], float(curve[-1].sum())
            dev_mu = abs(mu_gain - curve_gain) / max(abs(mu_gain), 1e-12)     # the channel terms against the expected KPI itself
            if dev_one > CHECK_TOLERANCE or dev_mu > CHECK_TOLERANCE:
                raise ValueError(f'window-plan response checks failed: m = 1 vs contributions {dev_one:.2e}, '
                                 f'm = {hi} vs expected KPI {dev_mu:.2e}')
            if dims == ('geo',):
                per_product = {'all': [v.sum('geo') for v in curve]}
            elif dims == ('product',):
                per_product = {str(p): [v.sel(product=p) for v in curve] for p in curve[0]['product'].values}
            else:
                per_product = {'all': curve}
            curves = [{'product': product, 'channel': ch, 'values': [float(v.sel(channel=ch)) for v in vs]}
                      for product, vs in per_product.items() for ch in channels]
            curves += [{'product': product, 'channel': ch, 'values': [0.0] * len(grid)} for product in per_product for ch in dropped]
            return {'curves': curves, 'checks': {'m1_vs_contributions': dev_one, f'm{hi}_vs_expected_kpi': dev_mu}}
        allocation_response(out, load(), grid, compute)
        timer.mark('response')


if __name__ == '__main__':
    run(*parse_args())
