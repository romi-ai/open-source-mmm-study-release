"""Exploratory diagnostic refits of PyMC-Marketing's geographic configuration on one evaluation draw
(decisions.md D20). Every accepted geographic PyMC-Marketing fit exported response curves that are
linear over the allocation range; these refits ask what the shared saturation parameter does under
the study's pooling and under alternatives. Nothing here is a study fit: the frozen results, their
ledgers and acceptance are untouched, and the outputs go to results/<study>/sensitivity/s5/.

Run from the study root with the PyMC-Marketing environment:

    .venv-oss-pymc/bin/python scripts/pymc_geo_saturation_diagnostic.py [google-reference-e04]

Variants (each at the sampler settings of the frozen evaluation fit of its configuration on the
draw: 4 chains, 2,000 warm-up, nutpie, target acceptance 0.99, seed 1, and 1,000 kept draws, or
2,000 where the frozen fit was the repaired configuration; the record says which):
    study            the geographic configuration as frozen (media_params shared_shape: adstock and
                     saturation shapes per channel shared by the geographies, effect sizes per
                     geography and channel; the package's default channel scaling, one maximum per
                     channel over every geography-week)
    per_geo_scaling  the same with the channel maximum taken per geography
    per_cell         every media parameter per geography and channel (the package default under dims)
    shared           every media parameter shared by the geographies
    two_geos         the frozen configuration on the two largest geographies only
    lam_near_3       the frozen configuration with the saturation parameter held near 3 by a
                     concentrated prior, Gamma(mu=3, sigma=0.1); its default prior is Gamma(3, 1)
    lam_near_1       the same near 1, Gamma(mu=1, sigma=0.05)
    national         the national configuration on the same draw (one series)
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from osstudy.engines import pymc as eng  # noqa: E402  (sets the JAX / PyTensor environment as the adapter does)
from osstudy import bundle, results  # noqa: E402
from osstudy.config import load  # noqa: E402

import arviz as az  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings('ignore')

VARIANTS = ('study', 'per_geo_scaling', 'per_cell', 'shared', 'two_geos', 'lam_near_3', 'lam_near_1', 'national')


def fit_variant(dataset: str, variant: str) -> dict:
    from pymc_marketing.mmm.multidimensional import MMM
    from pymc_extras.prior import Prior

    configuration = 'pymc/national' if variant == 'national' else 'pymc/geo'
    settings = eng.settings_for(configuration)
    # the sampler settings of the frozen evaluation fit of this configuration on this draw (its settings
    # variant: base, or the repaired configuration with doubled kept draws), read from the frozen scorecard
    study = load()
    sc = pd.read_csv(study.results_dir / 'scorecard.csv')
    row = sc[(sc['stage'] == 'eval') & (sc['dataset'] == dataset) & (sc['configuration'] == configuration)]
    frozen_variant = str(row['settings_variant'].iloc[0]) if len(row) else 'base'
    frozen_verdict = str(row['verdict'].iloc[0]) if len(row) else 'none'
    settings.update(study.variant_settings('pymc', frozen_variant))
    if variant in ('per_cell', 'shared'):
        settings['media_params'] = variant
    view, dims = eng.MODES[configuration.split('/')[1]]
    obs = bundle.load_observed(dataset, view)
    train = obs.window('train').sort_values(['date', 'geography', 'product']).reset_index(drop=True)
    geos = sorted(train['geography'].unique())
    if variant == 'two_geos':
        size = train.groupby('geography')['kpi'].mean().sort_values()
        geos = list(size.index[-2:])
        train = train[train['geography'].isin(geos)].reset_index(drop=True)
    channels = [c for c in obs.channels if (train[obs.media(c)] != 0).any()]
    controls = [c for c in obs.controls if train[obs.control(c)].nunique() > 1]
    first_week = pd.to_datetime(train['date']).min()
    stats = {c: (float(train[obs.control(c)].mean()), float(train[obs.control(c)].std())) for c in controls}
    X = eng._frame(train, dims, channels, controls, obs, first_week, stats, train['date'].nunique())
    y = pd.Series(train['kpi'].to_numpy(float), name=eng.TARGET)
    adstock, saturation = eng._media_transforms(settings, dims)
    if variant == 'lam_near_3':
        saturation.function_priors['lam'] = Prior('Gamma', mu=3, sigma=0.1, dims='channel')
    elif variant == 'lam_near_1':
        saturation.function_priors['lam'] = Prior('Gamma', mu=1, sigma=0.05, dims='channel')
    extra = {}
    if variant == 'per_geo_scaling':
        from pymc_marketing.mmm.scaling import DataDerivedScaling, Scaling
        extra['scaling'] = Scaling(target=DataDerivedScaling(method='max', dims=dims), channel=DataDerivedScaling(method='max', dims=()))
    mmm = MMM(date_column=eng.DATE, channel_columns=channels, control_columns=controls + [eng.TREND], target_column=eng.TARGET,
              adstock=adstock, saturation=saturation, dims=dims or None, yearly_seasonality=int(settings['yearly_seasonality']), **extra)
    kw = dict(chains=int(settings['chains']), tune=int(settings['tune']), draws=int(settings['draws']), random_seed=int(settings['seed']),
              progressbar=False, target_accept=float(settings['target_accept']), nuts_sampler=settings['nuts_sampler'])
    if settings['nuts_sampler'] == 'nutpie':
        kw['cores'] = int(settings['chains'])
    t0 = time.time()
    try:
        mmm.fit(X=X, y=y, idata_kwargs={'log_likelihood': True}, **kw)
    except TypeError:
        mmm.fit(X=X, y=y, **kw)
    seconds = time.time() - t0
    post = mmm.idata['posterior']
    post_ds = post.to_dataset() if hasattr(post, 'to_dataset') else post
    free = [v.name for v in mmm.model.free_RVs]
    diag = az.summary(post_ds, var_names=free, kind='diagnostics')
    lam = az.summary(post_ds, var_names=['saturation_lam'], kind='stats')
    beta = az.summary(post_ds, var_names=['saturation_beta'], kind='stats')
    alpha = az.summary(post_ds, var_names=['adstock_alpha'], kind='stats')
    # in-sample fit of the posterior-mean expectation, aligned by the model's own (date, dims) layout
    pp = mmm.sample_posterior_predictive(X, extend_idata=False, combined=True, var_names=['mu'], progressbar=False,
                                         compile_kwargs={'mode': 'JAX'})
    scale = float(np.asarray(mmm.scalers['_target']).max())
    mu = pp['mu'].mean('sample') * scale
    target = mmm.xarray_dataset['_target'] * 1.0
    err = (mu - target)
    try:
        loglik = float(mmm.idata['log_likelihood']['y'].mean(('chain', 'draw')).sum())
    except Exception:
        loglik = None
    chs = mmm.scalers['_channel']
    scaled = X[channels].to_numpy(float) / (np.vstack([chs.sel(geo=g).to_numpy() for g in X['geo']]) if 'geo' in chs.dims
                                             else np.asarray(chs).ravel()[None, :])
    lam_mean = lam['mean'].to_numpy()
    f = lambda x, l: (1 - np.exp(-l * x)) / (1 + np.exp(-l * x))   # noqa: E731
    xmax = scaled.max(axis=0)
    l = lam_mean if lam_mean.size == len(channels) else np.full(len(channels), float(np.mean(lam_mean)))
    bend = (f(1.5 * xmax, l) - f(xmax, l)) / (f(xmax, l) - f(0.5 * xmax, l))
    return {
        'variant': variant, 'dataset': dataset, 'configuration': configuration, 'media_params': settings['media_params'],
        'frozen_settings_variant': frozen_variant, 'frozen_verdict': frozen_verdict,
        'geographies': geos, 'channels': channels, 'seconds': round(seconds, 1),
        'sampler': {k: settings[k] for k in ('chains', 'tune', 'draws', 'nuts_sampler', 'target_accept', 'seed')},
        'channel_scaling_dims': list(chs.dims),
        'saturation_lam': {'prior': str(saturation.function_priors['lam']),
                           'mean': [round(float(v), 4) for v in lam['mean']], 'sd': [round(float(v), 4) for v in lam['sd']],
                           'eti89_lb': [round(float(v), 4) for v in lam.iloc[:, 2]], 'eti89_ub': [round(float(v), 4) for v in lam.iloc[:, 3]],
                           'index': list(lam.index)},
        'saturation_beta_mean': {'min': round(float(beta['mean'].min()), 4), 'median': round(float(beta['mean'].median()), 4),
                                 'max': round(float(beta['mean'].max()), 4), 'n': int(len(beta))},
        'adstock_alpha_mean': [round(float(v), 4) for v in alpha['mean']],
        'scaled_media': {'median': round(float(np.median(scaled)), 4), 'p90': round(float(np.quantile(scaled, 0.9)), 4),
                         'max': round(float(scaled.max()), 4)},
        'implied_bend_at_channel_max': [round(float(b), 4) for b in bend],
        'convergence': {'rhat_max': round(float(diag['r_hat'].max()), 4), 'ess_bulk_min': round(float(diag['ess_bulk'].min()), 1),
                        'ess_tail_min': round(float(diag['ess_tail'].min()), 1),
                        'divergences': int(mmm.idata['sample_stats']['diverging'].sum()), 'n_scalars': int(len(diag))},
        'in_sample': {'rmse': round(float(np.sqrt((err ** 2).mean())), 2),
                      'mape_pct': round(float(100 * (np.abs(err) / np.abs(target)).mean()), 4),
                      'mean_log_likelihood_sum': None if loglik is None else round(loglik, 2),
                      'observations': int(target.size)},
    }


def main() -> None:
    dataset = sys.argv[1] if len(sys.argv) > 1 else 'google-reference-e04'
    variants = sys.argv[2].split(',') if len(sys.argv) > 2 else VARIANTS
    study = load()
    out_dir = study.results_dir / 'sensitivity' / 's5'
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f'pymc_geo_saturation_{dataset}.json'
    done = json.loads(path.read_text()) if path.exists() else {'dataset': dataset, 'generated': None, 'variants': {}}
    for v in variants:
        if v in done['variants'] and os.environ.get('OSSTUDY_REDO') != '1':
            print(f'{v}: already recorded', flush=True)
            continue
        print(f'{v}: fitting ...', flush=True)
        r = fit_variant(dataset, v)
        done['variants'][v] = r
        done['generated'] = results.now()
        done['engine_version'] = eng.engine_version()
        path.write_text(json.dumps(done, indent=1))
        print(f"{v}: {r['seconds']}s lam mean {r['saturation_lam']['mean']} rhat {r['convergence']['rhat_max']} "
              f"rmse {r['in_sample']['rmse']} loglik {r['in_sample']['mean_log_likelihood_sum']}", flush=True)
    print(f'wrote {path}')


if __name__ == '__main__':
    main()
