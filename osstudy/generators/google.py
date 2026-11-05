"""Google family: demo/RF_Data_Simulation_for_Meridian.ipynb of google/meridian at the pinned
commit, converted cell by cell into a reproducible generator with an impressions-only branch.

Run in the generator environment:  python -m osstudy.generators.google <dataset key>

What is kept from the notebook (cell numbers refer to it): its distributions and constants, its
use of Meridian's own transformers (control standardisation, media scaling by population and the
median, the KPI transformer of the ROI check), Meridian's knot weights, Meridian's default prior
objects for the Hill and adstock parameters, and Meridian's HillTransformer and AdstockTransformer
(max_lag 8). Per geo g, week t:

    KPI per capita = max(tau_g + sum_c gamma_gc * z_gtc + eps_gt + mu_t, 0)
                     + sum_m beta_gm * hill_m(adstock_m(scaled impressions per capita_gtm))
    KPI = KPI per capita * population_g;   revenue = KPI * unit_value_gt;   spend = impressions * CPM_m

Media enters additively and outside the max(., 0), so a channel's removal contribution to revenue
in a cell and week is exactly population_g * unit_value_gt * beta_gm * hill(adstock(.))_gtm, the
integrand of the notebook's own ground-truth ROI (cell 46). The study's KPI is revenue.

Adaptations, all labelled in params.json:
  * impressions only: the notebook asserts n_rf_channels > 0 and slices [-n_rf_channels:], which
    selects everything at 0; the reach and frequency cells (19, part of 21 and 36) are left out and
    every channel is impression-based.
  * reproducibility: the notebook seeds TensorFlow globally and draws in cell order. Here every
    quantity has its own NumPy sub-stream of the dataset seed (same distributions); the Hill and
    adstock parameters are sampled from Meridian's prior objects with a seeded key.
  * current API (Meridian 2.1, JAX backend): PriorDistribution.broadcast and knots.get_knot_info
    changed signature since the notebook was written; arrays are converted explicitly.
  * sizes: 8 or 16 geographies, 8 or 16 impression channels (the notebook: 20 and 3 + 1), 156 weeks.
    With 16 channels every media coefficient beta_gm is halved, so the total media share of the
    KPI stays that of the 8-channel world.
  * product: three products on the same geographies and weeks. They share population, the geo
    effects tau_g, the time effects mu_t and the control variables; each has its own media,
    costs, media and control coefficients and Hill and adstock parameters; residuals are
    eps_p = sqrt(rho) * common + sqrt(1 - rho) * own; product sizes x1, x0.7, x0.45 scale a
    product's whole KPI per capita.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np
import pandas as pd

from ..config import THIRD_PARTY, Dataset, load
from . import _raw

SOURCE = THIRD_PARTY / 'meridian'
NOTEBOOK = 'demo/RF_Data_Simulation_for_Meridian.ipynb'
N_CONTROLS = 2
CONTROL_NAMES = ('sentiment_score', 'competitor_activity_score')       # cell 39
MAX_LAG = 8                                                            # cell 36
PRODUCT_SIZE = (1.0, 0.7, 0.45)
# sub-streams of the dataset seed (per product where the quantity is product-specific)
S_POP, S_CONTROL, S_MEDIA, S_TAU, S_KNOTS, S_COST, S_UNIT, S_BETA, S_GAMMA, S_EPS, S_PRIOR, S_EPS_COMMON = range(1, 13)


def _rng(seed, stream, product=0):
    return np.random.default_rng(np.random.SeedSequence([int(seed), stream, product]))


def _np(x):
    return np.asarray(x, dtype=np.float64)


def simulate(n_geos: int, n_media: int, n_times: int, seed: int, n_products: int = 1, rho: float = 0.0,
             beta_scale: float = 1.0) -> dict:
    """The notebook's simulation, impressions only. Arrays are (product, geo, time[, channel])."""
    import jax
    from meridian import backend
    from meridian.model import adstock_hill, knots, prior_distribution, transformers
    t = backend.to_tensor

    # cell 9: population per geo ~ Uniform(1e5, 1e6)
    p_g = _rng(seed, S_POP).uniform(1e5, 1e6, n_geos)
    # cell 11: controls ~ N(0, 3) per geo, week; cell 13: standardised, not population scaled
    control_gtc = _rng(seed, S_CONTROL).normal(0.0, 3.0, (n_geos, n_times, N_CONTROLS))
    control_transformer = transformers.CenteringAndScalingTransformer(
        tensor=t(control_gtc), population=t(p_g), population_scaling_id=None)
    z_gtc = _np(control_transformer.forward(t(control_gtc)))
    # cell 24: tau_g ~ N(15, 1.2); mu_t from full knots ~ N(0, 2) through Meridian's knot weights
    tau_g = _rng(seed, S_TAU).normal(15.0, 1.2, n_geos)
    knots_k = _rng(seed, S_KNOTS).normal(0.0, 2.0, n_times)
    knot_info = knots.get_knot_info(n_times=n_times, knots=n_times, is_national=False)
    mu_t = np.einsum('k,kt->t', knots_k, _np(knot_info.weights))
    eps_common = _rng(seed, S_EPS_COMMON).normal(0.0, 0.5, (n_geos, n_times))

    out = {'population': p_g, 'control': control_gtc, 'z': z_gtc, 'tau_g': tau_g, 'mu_t': mu_t, 'products': []}
    for p in range(n_products):
        # cell 17: impressions per capita = max(u_m + u_tm + u_gtm, 0); impressions = round(. * population)
        r = _rng(seed, S_MEDIA, p)
        u_m = r.normal(1.0, 0.5, n_media)
        u_tm = r.normal(0.8, 0.5, (n_times, n_media))
        u_gtm = r.normal(0.0, 0.5, (n_geos, n_times, n_media))
        ipc_gtm = np.maximum(u_m + u_tm + u_gtm, 0.0)
        impression_gtm = np.round(ipc_gtm * p_g[:, None, None])
        # cell 21: Meridian's media scaling (population, then the median of the non-zero values)
        media_transformer = transformers.MediaTransformer(media=t(impression_gtm), population=t(p_g))
        scaled_gtm = media_transformer.forward(t(impression_gtm))
        # cell 27: CPM_m ~ Uniform(0.011, 0.012) per impression; unit value ~ Uniform(0.0345, 0.0355)
        cpm_m = _rng(seed, S_COST, p).uniform(0.011, 0.012, n_media)
        cost_gtm = impression_gtm * cpm_m
        unit_value = _rng(seed, S_UNIT, p).uniform(0.0345, 0.0355, (n_geos, n_times))
        # cell 30: beta_gm = exp(beta_m + eta_m * N(0, 1)), beta_m ~ N(0.9, 0.1), eta_m ~ HalfNormal(0.18)
        r = _rng(seed, S_BETA, p)
        beta_m = r.normal(0.9, 0.1, n_media)
        eta_m = np.abs(r.normal(0.0, 0.18, n_media))
        beta_gm = np.exp(beta_m + eta_m * r.normal(0.0, 1.0, (n_geos, n_media))) * beta_scale
        # gamma_gc = gamma_c + xi_c * N(0, 1), gamma_c ~ N(3.5, 0.5), xi_c ~ HalfNormal(0.3)
        r = _rng(seed, S_GAMMA, p)
        gamma_c = r.normal(3.5, 0.5, N_CONTROLS)
        xi_c = np.abs(r.normal(0.0, 0.3, N_CONTROLS))
        gamma_gc = gamma_c + xi_c * r.normal(0.0, 1.0, (n_geos, N_CONTROLS))
        # eps_gt ~ N(0, 0.5); with products, correlated through a common component
        eps_own = _rng(seed, S_EPS, p).normal(0.0, 0.5, (n_geos, n_times))
        eps_gt = eps_own if n_products == 1 else np.sqrt(rho) * eps_common + np.sqrt(1.0 - rho) * eps_own
        # cell 33: Hill and adstock parameters from Meridian's default priors
        priors = prior_distribution.PriorDistribution().broadcast(
            n_geos=n_geos, n_media_channels=n_media, n_rf_channels=0, n_organic_media_channels=0,
            n_organic_rf_channels=0, n_controls=N_CONTROLS, n_non_media_channels=0,
            unique_sigma_for_each_geo=False, n_knots=1, is_national=False,
            set_total_media_contribution_prior=False, kpi=0.0, total_spend=np.zeros(n_media))
        key = jax.random.PRNGKey(_raw.substream(seed, S_PRIOR, p) & 0x7FFFFFFF)
        k1, k2, k3 = jax.random.split(key, 3)
        alpha_m = priors.alpha_m.sample(seed=k1)
        ec_m = priors.ec_m.sample(seed=k2)
        slope_m = priors.slope_m.sample(seed=k3)
        # cell 36: hill(adstock(scaled media)), Meridian's transformers, max_lag 8
        hill = adstock_hill.HillTransformer(ec=ec_m, slope=slope_m)
        adstock = adstock_hill.AdstockTransformer(alpha=alpha_m, max_lag=MAX_LAG, n_times_output=n_times)
        media_transformed = _np(hill.forward(adstock.forward(scaled_gtm)))
        # cell 37: KPI per capita, KPI and revenue
        size = PRODUCT_SIZE[p] if n_products > 1 else 1.0
        base_pc = np.maximum(tau_g[:, None] + np.einsum('gtc,gc->gt', z_gtc, gamma_gc) + eps_gt + mu_t[None, :], 0.0)
        media_pc_gtm = media_transformed * beta_gm[:, None, :]
        kpi_gt = size * (base_pc + media_pc_gtm.sum(-1)) * p_g[:, None]
        revenue_gt = kpi_gt * unit_value
        # removal contribution to revenue per geo, week, channel (the integrand of cell 46)
        contribution_gtm = size * media_pc_gtm * p_g[:, None, None] * unit_value[:, :, None]
        # cell 45-46: the notebook's ground-truth ROI, through Meridian's KPI transformer
        kpi_transformer = transformers.KpiTransformer(kpi=t(kpi_gt), population=t(p_g))
        kpi_stdev = float(_np(kpi_transformer.population_scaled_stdev))
        incremental_m = kpi_stdev * np.einsum('g,gt,gtm,gm->m', p_g, unit_value, size * media_transformed, beta_gm / kpi_stdev)
        out['products'].append({
            'impressions': impression_gtm, 'spend': cost_gtm, 'kpi': kpi_gt, 'revenue': revenue_gt,
            'unit_value': unit_value, 'contribution': contribution_gtm, 'scaled_media': _np(scaled_gtm),
            'media_transformed': media_transformed, 'notebook_roi_m': incremental_m / cost_gtm.sum(axis=(0, 1)),
            'params': {'cpm_m': cpm_m, 'beta_m': beta_m, 'eta_m': eta_m, 'beta_gm': beta_gm, 'gamma_c': gamma_c,
                       'xi_c': xi_c, 'gamma_gc': gamma_gc, 'alpha_m': _np(alpha_m), 'ec_m': _np(ec_m),
                       'slope_m': _np(slope_m), 'sigma': 0.5, 'size': size, 'kpi_stdev': kpi_stdev,
                       'clipped_share': float(np.mean(tau_g[:, None] + np.einsum('gtc,gc->gt', z_gtc, gamma_gc)
                                                      + eps_gt + mu_t[None, :] < 0.0))}})
    return out


def generate(ds: Dataset) -> dict:
    import meridian
    study = load()
    spec = study.profiles[ds.profile]
    seed = study.dataset_seed(ds)
    n_geos, n_media, n_products = spec['geos'], spec['media'], spec['products']
    if n_media not in (8, 16):
        raise ValueError(f'google: 8 or 16 media variables, not {n_media}')
    sim = simulate(n_geos, n_media, study.n_weeks, seed, n_products, float(spec.get('demand_correlation', 0.0)),
                   beta_scale=8.0 / n_media)
    geos, chans, products = _raw.geo_ids(n_geos), _raw.channel_ids(n_media), _raw.product_ids(n_products)
    weeks = study.weeks()
    index = pd.MultiIndex.from_product([geos, weeks], names=['geography', 'date'])
    controls = [f'ctl{i:02d}' for i in range(1, N_CONTROLS + 1)]
    panels, contribs, auxs, channel_params = [], [], [], {}
    for product, s in zip(products, sim['products']):
        frame = pd.DataFrame({'product': product, 'geography': index.get_level_values(0), 'date': index.get_level_values(1),
                              'kpi': s['revenue'].reshape(-1),
                              'population': np.repeat(sim['population'], len(weeks))})
        for j, cid in enumerate(chans):
            frame[f'm_{cid}'] = s['impressions'][:, :, j].reshape(-1)
            frame[f's_{cid}'] = s['spend'][:, :, j].reshape(-1)
        for j, name in enumerate(controls):
            frame[f'c_{name}'] = sim['control'][:, :, j].reshape(-1)
        panels.append(frame)
        auxs.append(pd.DataFrame({'product': product, 'geography': index.get_level_values(0), 'date': index.get_level_values(1),
                                  'unit_value': s['unit_value'].reshape(-1), 'conversions': s['kpi'].reshape(-1)}))
        long = pd.DataFrame(s['contribution'].reshape(len(index), n_media), index=index, columns=chans) \
            .stack().rename('contribution').reset_index()
        long.columns = ['geography', 'date', 'channel', 'contribution']
        long.insert(0, 'product', product)
        contribs.append(long)
        pr = s['params']
        channel_params[product] = {
            cid: {'upstream_name': f'Channel{j}', 'media_unit': 'impressions', 'cost_per_impression': pr['cpm_m'][j],
                  'beta_m': pr['beta_m'][j], 'eta_m': pr['eta_m'][j], 'beta_gm': dict(zip(geos, pr['beta_gm'][:, j])),
                  'adstock': {'function': 'geometric, normalised weights', 'alpha': pr['alpha_m'][j], 'max_lag': MAX_LAG},
                  'saturation': {'function': 'hill', 'ec': pr['ec_m'][j], 'slope': pr['slope_m'][j]},
                  'input': 'impressions per capita / median non-zero impressions per capita (Meridian MediaTransformer)',
                  'notebook_roi': s['notebook_roi_m'][j]}
            for j, cid in enumerate(chans)}
        channel_params[product]['_run'] = {'size': pr['size'], 'sigma': pr['sigma'], 'gamma_c': pr['gamma_c'], 'xi_c': pr['xi_c'],
                                           'kpi_stdev_population_scaled': pr['kpi_stdev'], 'clipped_share': pr['clipped_share'],
                                           'unit_value': 'Uniform(0.0345, 0.0355) per geo and week'}
    adaptations = ['impressions-only branch (no reach and frequency channels)',
                   'per-quantity NumPy sub-streams of the dataset seed instead of one global TensorFlow seed',
                   'Meridian 2.1 API (JAX backend) for the transformers, knots and prior objects',
                   f'{n_geos} geographies, {n_media} impression channels, {study.n_weeks} weeks '
                   f'(notebook: 20, 3 + 1 reach and frequency, 156)']
    if n_media == 16:
        adaptations.append('16 channels: every beta_gm halved')
    if n_products > 1:
        adaptations.append(f'three-product extension: shared population, tau_g, mu_t and controls; own media and '
                           f'response; residual correlation {spec["demand_correlation"]}; sizes {PRODUCT_SIZE}')
    params = {
        'family': 'google', 'dataset': ds.key, 'seed': seed,
        'kpi': 'revenue = conversions x revenue_per_conversion', 'media_unit': 'impressions',
        'population': dict(zip(geos, sim['population'])),
        'channels': channel_params, 'controls': controls, 'control_upstream_names': dict(zip(controls, CONTROL_NAMES)),
        'geographies': geos, 'products': products,
        'tau_g': dict(zip(geos, sim['tau_g'])), 'mu_t': sim['mu_t'],
        'response': 'additive per capita: beta_gm * hill(adstock(scaled impressions per capita)), max_lag 8',
        'national_aggregation': 'sum of KPI, impressions and spend; mean of controls (the notebook\'s geo_df_to_national)',
        'source': {'repository': 'https://github.com/google/meridian', 'commit': _raw.git_head(SOURCE), 'path': NOTEBOOK,
                   'license': 'Apache-2.0', 'meridian_version': meridian.__version__, 'patches': []},
        'adaptations': adaptations,
    }
    return {'panel': pd.concat(panels, ignore_index=True), 'contributions': pd.concat(contribs, ignore_index=True), 'params': params,
            'aux': pd.concat(auxs, ignore_index=True)}


def main(argv=None):
    ds = Dataset.parse((argv or sys.argv[1:])[0])
    out = load().truth_dir / ds.key / 'raw'
    _raw.write_raw(out, **generate(ds))
    print(f'{ds.key}: wrote {out}')


if __name__ == '__main__':
    main()
