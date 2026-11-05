"""PyMC Labs family: pymc-labs/mmm-param-recovery `mmm_data_generator` at the pinned commit, with
the study's seed patch (patches/mmm-param-recovery-0001-*.patch). Generation only: none of that
project's fitting or model-selection rules are used.

Run in the generator environment:  python -m osstudy.generators.pymclabs <dataset key>

The world is upstream's `medium_business` preset (8 regions, 156 weeks, 8 channels, 4 controls),
unchanged for the reference profile. Its model is additive per region and week:

    y = baseline + sum_k control_k * effect_k + sum_c eff_c * base_sales_rate * hill_c(adstock_c(x_c / max(x_c)))
    baseline = base_sales_rate * variation_g * max(1 + trend + seasonal + noise, 0)

so a channel's removal contribution in a cell and week is exactly its own term (hill(0) = 0),
carryover from earlier weeks included; upstream exports that term per date and geo. The channel's
parameters are the preset's constants: dataset seeds change spend, controls and noise, not the
response. The media variable IS spend (the family has no exposure metric).

Extensions, all labelled in params.json (`adaptations`):
  geo16     16 regions instead of 8 (upstream supports 1 to 50); nothing else changes.
  media16   the preset's 8 channels plus 8 more ("-B": the same patterns with spend level,
            volatility, timing, effectiveness, adstock and saturation perturbed by a fixed world
            seed), and every channel's base_effectiveness halved, so that the total media share
            of sales stays that of the 8-channel world rather than doubling.
  product   three products on the same regions and calendar. Each product is its own run of the
            generator: its own spend series, its own response parameters (product 1 the preset,
            products 2 and 3 perturbed worlds), its own controls, a smaller sales rate (x1, x0.7,
            x0.45). They share the regional size factor and the seasonal and trend pattern, and
            their baseline noise is correlated: noise = sqrt(rho) * common_g,t + sqrt(1 - rho) *
            own_p,g,t (rho = profiles.product.demand_correlation). The KPI is recomposed from
            upstream's own exported components with that baseline; `recompose` with rho = 0 and
            the run's own factor reproduces upstream's y exactly (tests/oss).
"""
from __future__ import annotations

import copy
import os
import sys

os.environ.setdefault('PYTENSOR_FLAGS', 'cxx=')     # the transforms are evaluated without the C backend

import numpy as np
import pandas as pd

from ..config import THIRD_PARTY, Dataset, load
from . import _raw

SOURCE = THIRD_PARTY / 'mmm-param-recovery'
PRESET = 'medium_business'
PRODUCT_RATE = (1.0, 0.7, 0.45)          # base_sales_rate multipliers of products 1..3
WORLD_MEDIA16, WORLD_PRODUCT, STREAM_PRODUCT, STREAM_COMMON = 9001, 9100, 11, 77


def _upstream():
    if str(SOURCE) not in sys.path:
        sys.path.insert(0, str(SOURCE))
    import mmm_data_generator as g
    from mmm_data_generator.presets import get_preset_config
    return g, get_preset_config


def _perturbed(channels, transforms, rng, n_weeks, suffix):
    """A second set of channels and transform parameters: the given ones perturbed by `rng`."""
    out, adstock, saturation = [], [], []
    for i, ch in enumerate(channels):
        c = copy.deepcopy(ch)
        c.name = ch.name + suffix
        c.base_spend = ch.base_spend * rng.uniform(0.6, 1.4)
        c.spend_volatility = ch.spend_volatility * rng.uniform(0.8, 1.2)
        c.base_effectiveness = ch.base_effectiveness * rng.uniform(0.7, 1.3)
        if ch.pattern == 'delayed_start':
            c.start_period = int(min(ch.start_period + rng.integers(5, 30), n_weeks - 40))
            if ch.end_period is not None:
                c.end_period = int(max(ch.end_period, c.start_period + 10))
        if ch.pattern == 'seasonal':
            c.seasonal_phase = float((ch.seasonal_phase + rng.uniform(0.0, np.pi)) % (2 * np.pi))
        if ch.pattern == 'on_off':
            c.activation_probability = float(min(ch.activation_probability * rng.uniform(0.8, 1.2), 1.0))
        out.append(c)
        a = dict(transforms.get_adstock_kwargs(i))
        a['alpha'] = float(np.clip(a['alpha'] + rng.uniform(-0.1, 0.1), 0.0, 0.6))
        adstock.append(a)
        s = dict(transforms.get_saturation_kwargs(i))
        s['slope'] = float(s['slope'] * rng.uniform(0.8, 1.2))
        s['kappa'] = float(s['kappa'] * rng.uniform(0.8, 1.2))
        saturation.append(s)
    return out, adstock, saturation


def build_config(n_geos: int, n_media: int, seed: int, product: int = 1):
    """The upstream configuration of one run: the preset, resized, in the study's calendar."""
    study = load()
    _, get_preset_config = _upstream()
    cfg = get_preset_config(PRESET, seed=seed)
    cfg.n_periods = study.n_weeks
    cfg.start_date = study.calendar['start_date']
    cfg.regions.n_regions = n_geos
    cfg.regions.region_names = [f'geo_{i + 1}' for i in range(n_geos)]
    root = int(study.raw['study']['root_seed'])
    base_adstock = [dict(cfg.transforms.get_adstock_kwargs(i)) for i in range(len(cfg.channels))]
    base_saturation = [dict(cfg.transforms.get_saturation_kwargs(i)) for i in range(len(cfg.channels))]
    if product > 1:           # the product's own world: every channel and its response perturbed
        rng = np.random.default_rng(np.random.SeedSequence([root, WORLD_PRODUCT, product]))
        cfg.channels, base_adstock, base_saturation = _perturbed(cfg.channels, cfg.transforms, rng, cfg.n_periods, '')
        cfg.transforms.adstock_kwargs, cfg.transforms.saturation_kwargs = base_adstock, base_saturation
    cfg.regions.base_sales_rate = cfg.regions.base_sales_rate * PRODUCT_RATE[product - 1]
    if n_media == 16:
        rng = np.random.default_rng(np.random.SeedSequence([root, WORLD_MEDIA16]))
        extra, adstock, saturation = _perturbed(cfg.channels, cfg.transforms, rng, cfg.n_periods, '-B')
        cfg.channels = cfg.channels + extra
        cfg.transforms.adstock_kwargs = base_adstock + adstock
        cfg.transforms.saturation_kwargs = base_saturation + saturation
        for c in cfg.channels:
            c.base_effectiveness = c.base_effectiveness * 0.5
    elif n_media != 8:
        raise ValueError(f'pymclabs: 8 or 16 media variables, not {n_media}')
    return cfg


def baseline_parts(result, cfg) -> pd.DataFrame:
    """Upstream's baseline per (date, geo), decomposed: noise, the regional size factor, and the
    trend and seasonal terms, recovered from its exported components."""
    b = result['ground_truth']['baseline_components'].copy()
    rate = cfg.regions.base_sales_rate
    b['noise'] = b['base_sales'] / rate - 1.0
    shape = 1.0 + b['trend'] + b['seasonal'] + b['noise']
    ratio = (b['baseline_sales'] / (rate * shape)).where(shape > 1e-9)
    b['variation'] = ratio.groupby(level='geo').transform('median')
    return b


def recompose(result, cfg, variation: pd.Series, noise: pd.Series) -> pd.Series:
    """y per (date, geo) from upstream's components with the given regional factor and baseline
    noise: baseline + control effects + channel contributions, as upstream composes it."""
    b = result['ground_truth']['baseline_components']
    rate = cfg.regions.base_sales_rate
    baseline = rate * variation * np.clip(1.0 + b['trend'] + b['seasonal'] + noise, 0.0, None)
    data = result['data'].set_index(['date', 'geo'])
    effects = data[[c for c in data.columns if c.endswith('_effect')]].sum(axis=1)
    contrib = result['ground_truth']['transformed_spend'].sum(axis=1)
    return baseline.reindex(data.index) + effects + contrib.reindex(data.index)


def _run(cfg):
    g, _ = _upstream()
    return g.generate_mmm_dataset(cfg)


def generate(ds: Dataset) -> dict:
    study = load()
    spec = study.profiles[ds.profile]
    seed = study.dataset_seed(ds)
    n_geos, n_media, n_products = spec['geos'], spec['media'], spec['products']
    geos, chans, products = _raw.geo_ids(n_geos), _raw.channel_ids(n_media), _raw.product_ids(n_products)
    weeks = study.weeks()
    panels, contribs, channel_params, control_names = [], [], {}, None
    runs = {}
    for pi, product in enumerate(products, 1):
        run_seed = seed if n_products == 1 else _raw.substream(seed, STREAM_PRODUCT, pi)
        cfg = build_config(n_geos, n_media, run_seed, product=pi)
        runs[product] = (cfg, _run(cfg), run_seed)
    shared_variation = common = None
    if n_products > 1:
        rho = float(spec['demand_correlation'])
        cfg1, res1, _ = runs[products[0]]
        shared_variation = baseline_parts(res1, cfg1)['variation']
        idx = shared_variation.index
        vol = cfg1.regions.sales_volatility
        z = np.random.default_rng(np.random.SeedSequence([seed, STREAM_COMMON])).normal(0.0, vol, len(idx))
        common = pd.Series(z, index=idx)
    for product, (cfg, res, run_seed) in runs.items():
        data = res['data'].set_index(['date', 'geo'])
        if not data.index.get_level_values('date').unique().equals(weeks):
            raise RuntimeError('pymclabs: upstream weeks differ from the study calendar')
        if n_products == 1:
            y = data['y']
        else:
            own = baseline_parts(res, cfg)['noise']
            y = recompose(res, cfg, shared_variation, np.sqrt(rho) * common + np.sqrt(1 - rho) * own)
        xcols = [c for c in data.columns if c.startswith('x')]
        ccols = [c for c in data.columns if c.startswith('c') and not c.endswith('_effect')]
        tcols = [f'contribution_{c}' for c in xcols]
        t = res['ground_truth']['transformed_spend'].reindex(data.index)
        if len(xcols) != n_media or list(t.columns) != tcols:
            raise RuntimeError('pymclabs: channel columns do not line up with the contributions')
        geo_map = dict(zip(cfg.regions.region_names, geos))
        frame = pd.DataFrame({'product': product,
                              'geography': data.index.get_level_values('geo').map(geo_map),
                              'date': data.index.get_level_values('date'), 'kpi': y.to_numpy(float),
                              'population': np.nan})
        for cid, col in zip(chans, xcols):
            frame[f'm_{cid}'] = data[col].to_numpy(float)
            frame[f's_{cid}'] = data[col].to_numpy(float)
        control_names = [f'ctl{i:02d}' for i in range(1, len(ccols) + 1)]
        for name, col in zip(control_names, ccols):
            frame[f'c_{name}'] = data[col].to_numpy(float)
        realized = control_effects(data, ccols, geo_map)
        panels.append(frame)
        long = t.set_axis(chans, axis=1).stack().rename('contribution').reset_index()
        long.columns = ['date', 'geography', 'channel', 'contribution']
        long['geography'] = long['geography'].map(geo_map)
        long.insert(0, 'product', product)
        contribs.append(long)
        channel_params[product] = {
            cid: {'upstream_name': ch.name, 'pattern': ch.pattern, 'media_unit': 'spend',
                  'base_effectiveness': ch.base_effectiveness, 'base_spend': ch.base_spend,
                  'adstock': {'function': 'geometric_adstock', **cfg.transforms.get_adstock_kwargs(i)},
                  'saturation': {'function': 'hill_function', **cfg.transforms.get_saturation_kwargs(i)},
                  'scale': cfg.regions.base_sales_rate,
                  'input': 'spend / max spend of the geography over all generated weeks'}
            for i, (cid, ch) in enumerate(zip(chans, cfg.channels))}
        channel_params[product]['_run'] = {
            'seed': run_seed, 'base_sales_rate': cfg.regions.base_sales_rate,
            'sales_volatility': cfg.regions.sales_volatility, 'seasonal_amplitude': cfg.regions.seasonal_amplitude,
            'upstream_roas': {geo_map[g]: {cid: float(res['ground_truth']['roas_values'][g][ch.name])
                                           for cid, ch in zip(chans, cfg.channels)} for g in cfg.regions.region_names},
            'controls': {name: {'upstream_name': c.name, 'pattern': c.pattern, 'preset_effect_per_unit': c.base_effectiveness,
                                **realized[col]}
                         for name, col, c in zip(control_names, ccols, cfg.control_variables)}}
    adaptations = ['independent series seeds (patch 0001): upstream gave a control the random stream of the '
                   'same-index channel and channel i+10 of a region the stream of channel i of the next region']
    if n_geos != 8:
        adaptations.append(f'{n_geos} regions instead of the preset\'s 8')
    if n_media == 16:
        adaptations.append('16 channels: the preset\'s 8 plus 8 perturbed copies; every base_effectiveness halved')
    if n_products > 1:
        adaptations.append(f'three-product extension: per-product runs, shared regional factor and seasonal '
                           f'pattern, baseline noise correlation {spec["demand_correlation"]}')
    params = {
        'family': 'pymclabs', 'dataset': ds.key, 'seed': seed, 'preset': PRESET,
        'kpi': 'y (sales; scored as revenue)', 'media_unit': 'spend', 'population': None,
        'channels': channel_params, 'controls': control_names, 'geographies': geos, 'products': products,
        'response': 'additive: eff * base_sales_rate * hill(geometric_adstock(spend / max spend))',
        'source': {'repository': 'https://github.com/pymc-labs/mmm-param-recovery', 'commit': _raw.git_head(SOURCE),
                   'path': 'mmm_data_generator', 'license': 'Apache-2.0', 'patches': _raw.patches('mmm-param-recovery')},
        'adaptations': adaptations,
    }
    return {'panel': pd.concat(panels, ignore_index=True), 'contributions': pd.concat(contribs, ignore_index=True), 'params': params}


def control_effects(data: pd.DataFrame, ccols: list, geo_map: dict) -> dict:
    """The realized effect per unit of each control by geography (decisions.md D33): upstream
    perturbs a control's effectiveness per region, so the preset is not the coefficient that
    generated the data. Read as effect / variable over the weeks the variable is nonzero (the two
    columns c<i> and c<i>_effect of the run output), checked constant within the geography and zero
    wherever the variable is zero; a control that is zero throughout a geography has no realized
    coefficient there, recorded as unavailable with the reason rather than replaced by the preset."""
    out = {}
    for col in ccols:
        values, unavailable = {}, {}
        for region, g in data.groupby(level='geo'):
            x, e = g[col].to_numpy(float), g[f'{col}_effect'].to_numpy(float)
            nz = x != 0
            if (e[~nz] != 0).any():
                raise RuntimeError(f'pymclabs: {col} in {region} has a nonzero effect in a week the control is zero')
            if not nz.any():
                values[geo_map[region]] = None
                unavailable[geo_map[region]] = 'the control is zero throughout the geography'
                continue
            ratio = e[nz] / x[nz]
            if not np.allclose(ratio, ratio[0], rtol=1e-9, atol=0):
                raise RuntimeError(f'pymclabs: the effect of {col} in {region} is not proportional to the variable '
                                   f'(effect per unit ranges {ratio.min():.6g} to {ratio.max():.6g})')
            values[geo_map[region]] = float(ratio[0])
        out[col] = {'effect_per_unit_by_geography': values, **({'effect_per_unit_unavailable': unavailable} if unavailable else {})}
    return out


def main(argv=None):
    ds = Dataset.parse((argv or sys.argv[1:])[0])
    out = load().truth_dir / ds.key / 'raw'
    _raw.write_raw(out, **generate(ds))
    print(f'{ds.key}: wrote {out}')


if __name__ == '__main__':
    main()
