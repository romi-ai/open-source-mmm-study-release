"""Meta family: facebookexperimental/siMMMulator (R) at the pinned commit with the study's two
patches, driven through osstudy/generators/meta.R. The package's own step functions generate
every number; this module chooses their arguments, aggregates days to weeks and exports the truth.

Run in the driver environment:  python -m osstudy.generators.meta <dataset key>

siMMMulator simulates ONE daily series. Per day d, with channels c:

    revenue = baseline + revenue_per_conv * sum_c cvr_c,d * a_c,d * hill_c(a_c,d)
    a_c,d = x_c,d + lambda_c * a_c,d-1          (x: impressions or clicks; daily geometric adstock)
    hill_c(a) = a^alpha_c / (a^alpha_c + g_c^alpha_c),  g_c = the gamma_c quantile of a_c's range
    baseline = max(base + trend + temp_coef * temperature + error, 0)

cvr_c,d is the campaign's noisy conversion rate. Media enters additively, so a channel's removal
contribution on a day is its own conversions times revenue_per_conv (hill(0) = 0), exported by
step 7 as conv_<channel>; weekly truth is the sum over the week's days. The response's daily
inputs (x and cvr per day, daily.csv) and each simulation's inflexion g_c (params) are exported
too, scorer-only, for the counterfactual truth of osstudy/allocation.py. Days are aggregated to
weeks of seven days from the start date; three years are 1,095 days = 156 weeks and 3 days, and
the last 3 days are dropped (the package's own weekly table agrees on the 156 full weeks; tests).

The world is the step-by-step guide's example (Facebook and TV by impressions, Search by clicks):
its baseline, spend, cost, conversion-rate, decay and saturation values.

Adaptations, all labelled in params.json:
  * patches 0001 (redundant row loops removed from steps 3 and 4; output identical, tests) and
    0002 (step 5c applies channel i's alpha and gamma; upstream recycles the whole vectors over
    the days of every channel).
  * weekly campaigns: frequency_of_campaigns = 7 (days), with the guide's campaign spend mean and
    standard deviation multiplied by 7, so the daily spend rate and the campaign-level variation
    are the guide's; the guide's value 1 would give one campaign a day.
  * 8 channels (6 by impressions, 2 by clicks): the guide's three and five more of the same three
    kinds, their parameters perturbed by a fixed world seed; spend proportions keep the guide's
    kind totals (Facebook-like 50%, TV-like 20%, Search-like the rest). 16 channels: 12 and 4,
    built the same way; the proportions are split over twice as many channels, so total spend and
    the total media signal stay those of the 8-channel world.
  * geographic extension: the package has no geography. Each market is its own simulation with
    its own seed, so campaigns, costs, conversion rates and errors are distinct per market; a
    market has a size factor m_g ~ Uniform(0.5, 1.5) (base sales, spend, error and seasonal
    coefficient scale with it) and channel conversion rates cvr_c * e_gc, e_gc ~ Uniform(0.8, 1.2).
    The temperature series is the package's deterministic sine, the same in every market; its
    coefficient is drawn per market here (the package's distribution) and passed with sd 0.
    Population is m_g x 1e6. Never one national series copied.
  * product extension: each product in each market is its own simulation: own campaigns, costs
    and conversion rates, own response parameters (a perturbed world per product), size x1,
    x0.7, x0.45. Products share the market's size, temperature and seasonal coefficient, and the
    baseline error is correlated: error = sqrt(rho) * common_g,d + sqrt(1 - rho) * own_p,g,d,
    composed here (the package is run with error_std 0 and the baseline rebuilt with the same
    max(., 0) rule); `recompose` with the package's own error reproduces its revenue (tests).
  * invalid campaign splits (decisions.md D12): step 2 gives the last channel the remainder of the
    drawn budget shares, negative in some campaigns of the 16-channel world; such a market is
    re-simulated with the next sub-seed of its stream until valid; valid markets are untouched.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import R_LIB, THIRD_PARTY, Dataset, load
from . import _raw

SOURCE = THIRD_PARTY / 'siMMMulator'
SCRIPT = Path(__file__).with_name('meta.R')
RSCRIPT = os.environ.get('RSCRIPT_BIN') or shutil.which('Rscript') or '/opt/homebrew/bin/Rscript'
YEARS = 3
FREQUENCY = 7
PRODUCT_SIZE = (1.0, 0.7, 0.45)
MAX_REDRAWS = 20                       # re-simulations of a market with an invalid campaign split
WORLD, WORLD_PRODUCT = 9200, 9300
S_SIZE, S_CVR_GEO, S_TEMP, S_RUN, S_ERR_COMMON, S_ERR_OWN = range(1, 7)

# the step-by-step guide's example (siMMMulator-website/docs/step_by_step_guide.md)
GUIDE = {
    'revenue_per_conv': 1.0, 'base_p': 500000.0, 'trend_p': 1.8, 'temp_var': 8.0, 'temp_coef_mean': 50000.0,
    'temp_coef_sd': 5000.0, 'error_std': 100000.0, 'campaign_spend_mean': 329000.0, 'campaign_spend_std': 100000.0,
    'kinds': {   # name: kind, cvr, cost (CPM or CPC), cost noise mean / sd, cvr noise mean / sd, decay, alpha, gamma,
                 #       share of campaign spend (kind total), relative half-width of the share range
        'facebook': dict(kind='impressions', cvr=0.001, cost=2.0, cost_noise=(1.0, 0.01), cvr_noise=(0.0, 0.001),
                         decay=0.1, alpha=2.0, gamma=0.1, share=0.5, width=0.10),
        'tv': dict(kind='impressions', cvr=0.002, cost=20.0, cost_noise=(0.05, 0.15), cvr_noise=(0.0001, 0.002),
                   decay=0.2, alpha=2.0, gamma=0.2, share=0.2, width=0.25),
        'search': dict(kind='clicks', cvr=0.003, cost=0.25, cost_noise=(0.01, 0.01), cvr_noise=(0.0002, 0.003),
                       decay=0.3, alpha=2.0, gamma=0.3, share=0.3, width=0.25),
    },
}
LAYOUT = {8: ('facebook', 'facebook', 'facebook', 'tv', 'tv', 'tv', 'search', 'search'),
          16: ('facebook',) * 6 + ('tv',) * 6 + ('search',) * 4}


def world(n_media: int, product: int = 1) -> list:
    """The channels of the world: per channel its kind and generating parameters. The first channel
    of each kind is the guide's; the others are that kind perturbed by a fixed world seed; a
    product beyond the first perturbs every channel again with its own world seed."""
    root = int(load().raw['study']['root_seed'])
    rng = np.random.default_rng(np.random.SeedSequence([root, WORLD, n_media]))
    layout = LAYOUT[n_media]
    out, seen = [], set()
    for i, name in enumerate(layout):
        g = GUIDE['kinds'][name]
        c = {'archetype': name, 'kind': g['kind'], 'cvr': g['cvr'], 'cost': g['cost'], 'cost_noise_mean': g['cost_noise'][0],
             'cost_noise_sd': g['cost_noise'][1], 'cvr_noise_mean': g['cvr_noise'][0], 'cvr_noise_sd': g['cvr_noise'][1],
             'decay': g['decay'], 'alpha': g['alpha'], 'gamma': g['gamma'],
             'share': g['share'] / layout.count(name), 'width': g['width']}
        if name in seen:
            _perturb(c, rng)
        seen.add(name)
        out.append(c)
    if product > 1:
        prng = np.random.default_rng(np.random.SeedSequence([root, WORLD_PRODUCT, n_media, product]))
        for c in out:
            _perturb(c, prng)
    return out


def _perturb(c: dict, rng) -> None:
    f = rng.uniform(0.7, 1.3)
    c['cvr'] *= f
    c['cvr_noise_mean'] *= f
    c['cvr_noise_sd'] *= f
    k = rng.uniform(0.7, 1.3)
    c['cost'] *= k
    c['cost_noise_mean'] *= k
    c['cost_noise_sd'] *= k
    c['decay'] = float(np.clip(c['decay'] + rng.uniform(-0.08, 0.08), 0.02, 0.5))
    c['gamma'] = float(np.clip(c['gamma'] + rng.uniform(-0.08, 0.08), 0.03, 0.6))


def run_params(channels: list, start_date: str, size: float, cvr_factor, temp_coef: float, error_std: float) -> dict:
    """The arguments of siMMMulator's steps 0 to 5c for one simulation (impression channels first,
    then click channels, as the package requires)."""
    n = len(channels)
    kinds = [c['kind'] for c in channels]
    if kinds != sorted(kinds, key=lambda k: k != 'impressions'):
        raise ValueError('impression channels must precede click channels')
    props = []
    for c in channels[:-1]:                       # the last channel takes the remainder
        props += [c['share'] * (1 - c['width']), c['share'] * (1 + c['width'])]
    return {
        'years': YEARS, 'frequency_of_campaigns': FREQUENCY, 'start_date': start_date.replace('-', '/'),
        'channels_impressions': [f'ch{i + 1:02d}' for i in range(n) if kinds[i] == 'impressions'],
        'channels_clicks': [f'ch{i + 1:02d}' for i in range(n) if kinds[i] == 'clicks'],
        'true_cvr': [c['cvr'] * f for c, f in zip(channels, cvr_factor)],
        'revenue_per_conv': GUIDE['revenue_per_conv'],
        'base_p': GUIDE['base_p'] * size, 'trend_p': GUIDE['trend_p'], 'temp_var': GUIDE['temp_var'],
        'temp_coef_mean': temp_coef, 'temp_coef_sd': 0.0, 'error_std': error_std,
        'campaign_spend_mean': GUIDE['campaign_spend_mean'] * FREQUENCY * size,
        'campaign_spend_std': GUIDE['campaign_spend_std'] * FREQUENCY * size,
        'max_min_proportion_on_each_channel': props,
        # one entry per channel, None where the cost type does not apply (the guide's layout)
        'true_cpm': [c['cost'] if c['kind'] == 'impressions' else None for c in channels],
        'true_cpc': [c['cost'] if c['kind'] == 'clicks' else None for c in channels],
        'mean_noisy_cpm_cpc': [c['cost_noise_mean'] for c in channels],
        'std_noisy_cpm_cpc': [c['cost_noise_sd'] for c in channels],
        'mean_noisy_cvr': [c['cvr_noise_mean'] * f for c, f in zip(channels, cvr_factor)],
        'std_noisy_cvr': [c['cvr_noise_sd'] * f for c, f in zip(channels, cvr_factor)],
        'true_lambda_decay': [c['decay'] for c in channels],
        'alpha_saturation': [c['alpha'] for c in channels],
        'gamma_saturation': [c['gamma'] for c in channels],
    }


def simulate(runs: list, library: str = 'patched') -> None:
    """Run siMMMulator for every run ({seed, params, out}) in one R process."""
    with tempfile.TemporaryDirectory(prefix='simmm_') as tmp:
        spec = Path(tmp) / 'runs.json'
        spec.write_text(json.dumps(runs))
        proc = subprocess.run([RSCRIPT, str(SCRIPT), str(spec), library], capture_output=True, text=True,
                              env={**os.environ, 'OSSTUDY_R_LIB': str(R_LIB)})
    if proc.returncode != 0:
        raise RuntimeError(f'meta.R exited {proc.returncode}:\n{(proc.stdout + proc.stderr)[-3000:]}')


def weekly(daily: pd.DataFrame, n_weeks: int, columns: list) -> pd.DataFrame:
    """Sum the daily columns over weeks of seven days from the first day; days beyond n_weeks are dropped."""
    week = np.arange(len(daily)) // 7
    out = daily[columns].groupby(week).sum()
    return out.iloc[:n_weeks].reset_index(drop=True)


def recompose(daily: pd.DataFrame, error) -> pd.Series:
    """Daily revenue from the package's components with the given baseline error:
    max(base + trend + seasonality + error, 0) + revenue from ads (steps 1 and 7)."""
    return np.maximum(daily['base'] + daily['trend'] + daily['seasonality'] + error, 0.0) + daily['revenue_from_ads']


def generate(ds: Dataset) -> dict:
    study = load()
    spec = study.profiles[ds.profile]
    seed = study.dataset_seed(ds)
    n_geos, n_media, n_products = spec['geos'], spec['media'], spec['products']
    geos, chans, products = _raw.geo_ids(n_geos), _raw.channel_ids(n_media), _raw.product_ids(n_products)
    weeks = study.weeks()
    if len(weeks) != YEARS * 52:
        raise ValueError(f'meta: {YEARS} simulated years are {YEARS * 52} weeks; the calendar has {len(weeks)}')
    n_days = YEARS * 365
    start = study.calendar['start_date']
    rho = float(spec.get('demand_correlation', 0.0))

    rng = np.random.default_rng(np.random.SeedSequence([seed, S_SIZE]))
    size_g = rng.uniform(0.5, 1.5, n_geos)
    temp_coef_g = np.random.default_rng(np.random.SeedSequence([seed, S_TEMP])).normal(
        GUIDE['temp_coef_mean'], GUIDE['temp_coef_sd'], n_geos) * size_g
    worlds = {p: world(n_media, pi) for pi, p in enumerate(products, 1)}
    runs, meta = [], {}
    with tempfile.TemporaryDirectory(prefix='simmm_out_') as tmp:
        for pi, product in enumerate(products, 1):
            psize = PRODUCT_SIZE[pi - 1] if n_products > 1 else 1.0
            cvr_geo = np.random.default_rng(np.random.SeedSequence([seed, S_CVR_GEO, pi])).uniform(0.8, 1.2, (n_geos, n_media))
            for gi, geo in enumerate(geos):
                size = size_g[gi] * psize
                error_std = GUIDE['error_std'] * size
                params = run_params(worlds[product], start, size, cvr_geo[gi], temp_coef_g[gi] * psize,
                                    0.0 if n_products > 1 else error_std)
                out = str(Path(tmp) / f'{product}_{geo}.csv')
                runs.append({'seed': _raw.substream(seed, S_RUN, pi, gi) & 0x7FFFFFFF, 'params': params, 'out': out})
                meta[(product, geo)] = {'out': out, 'size': size, 'error_std': error_std, 'params': params,
                                        'cvr_factor': cvr_geo[gi], 'seed': runs[-1]['seed']}
        for r in runs:
            r['audit'] = True                      # step 6's daily conversion rates, for the counterfactual truth
        simulate(runs)
        _redraw_invalid(runs, meta, products, geos, chans, seed)
        common = {geo: np.random.default_rng(np.random.SeedSequence([seed, S_ERR_COMMON, gi])).normal(0.0, 1.0, n_days)
                  for gi, geo in enumerate(geos)}
        panels, contribs, dailies, inflexion = [], [], [], {}
        for pi, product in enumerate(products, 1):
            ch_kind = [c['kind'] for c in worlds[product]]
            for gi, geo in enumerate(geos):
                m = meta[(product, geo)]
                daily = pd.read_csv(m['out'])
                if len(daily) != n_days or daily['DATE'].iloc[0] != start:
                    raise RuntimeError(f'meta: unexpected daily table for {product} {geo}')
                s6 = pd.read_csv(m['out'][:-len('.csv')] + '.step6.csv')
                for i, (c, k) in enumerate(zip(chans, ch_kind)):
                    x = daily[f'{k}_{c}'].to_numpy(float)
                    dailies.append(pd.DataFrame({'product': product, 'geography': geo, 'channel': c, 'day': np.arange(n_days),
                                                 'x': x, 'cvr': s6[f'cvr_{c}_this_day'].to_numpy(float)}))
                    inflexion[(product, geo, c)] = _inflexion(x, worlds[product][i]['decay'], worlds[product][i]['gamma'])
                if n_products > 1:
                    own = np.random.default_rng(np.random.SeedSequence([seed, S_ERR_OWN, pi, gi])).normal(0.0, 1.0, n_days)
                    error = m['error_std'] * (np.sqrt(rho) * common[geo] + np.sqrt(1.0 - rho) * own)
                    daily['total_revenue'] = recompose(daily, error)
                media_cols = [f"{'impressions' if k == 'impressions' else 'clicks'}_{c}" for c, k in zip(chans, ch_kind)]
                cols = ['total_revenue'] + media_cols + [f'spend_{c}' for c in chans] + [f'conv_{c}' for c in chans]
                w = weekly(daily, len(weeks), cols)
                frame = pd.DataFrame({'product': product, 'geography': geo, 'date': weeks, 'kpi': w['total_revenue'].to_numpy(),
                                      'population': size_g[gi] * 1e6})
                for c, mc in zip(chans, media_cols):
                    frame[f'm_{c}'] = w[mc].to_numpy()
                    frame[f's_{c}'] = w[f'spend_{c}'].to_numpy()
                panels.append(frame)
                for c in chans:
                    contribs.append(pd.DataFrame({'product': product, 'geography': geo, 'date': weeks, 'channel': c,
                                                  'contribution': w[f'conv_{c}'].to_numpy() * GUIDE['revenue_per_conv']}))
    channel_params = {}
    for product in products:
        channel_params[product] = {
            cid: {'upstream_name': c['archetype'], 'media_unit': c['kind'], 'true_cvr': c['cvr'],
                  'true_cpm' if c['kind'] == 'impressions' else 'true_cpc': c['cost'],
                  'adstock': {'function': 'daily geometric, a_d = x_d + lambda * a_d-1', 'lambda': c['decay']},
                  'saturation': {'function': 'a * hill(a), inflexion at the gamma quantile of the range of a',
                                 'alpha': c['alpha'], 'gamma': c['gamma'],
                                 'inflexion_by_geo': {g: inflexion[(product, g, cid)] for g in geos}},
                  'spend_share': c['share'],
                  'cvr_factor_by_geo': {g: meta[(product, g)]['cvr_factor'][i] for g in geos}}
            for i, (cid, c) in enumerate(zip(chans, worlds[product]))}
        channel_params[product]['_run'] = {'seeds': {g: meta[(product, g)]['seed'] for g in geos},
                                           'size': {g: meta[(product, g)]['size'] for g in geos}}
    adaptations = ['patch 0001: redundant row loops of steps 3 and 4 removed (identical output)',
                   'patch 0002: step 5c uses each channel\'s own alpha and gamma (upstream recycles the vectors over days)',
                   f'weekly campaigns: frequency_of_campaigns {FREQUENCY}, campaign spend mean and sd x{FREQUENCY}',
                   f'{n_media} channels built from the guide\'s three kinds by a fixed world seed',
                   f'geographic extension: {n_geos} independently simulated markets with size and conversion-rate factors',
                   'days summed to weeks of seven days from the start date; the last 3 of 1,095 days dropped']
    if n_products > 1:
        adaptations.append(f'three-product extension: per product and market simulations, shared market size and seasonal '
                           f'coefficient, baseline error correlation {rho}, sizes {PRODUCT_SIZE}')
    params = {
        'family': 'meta', 'dataset': ds.key, 'seed': seed,
        'kpi': 'total_revenue (revenue_per_conv = 1)', 'revenue_per_conv': GUIDE['revenue_per_conv'],
        'media_unit': 'impressions or clicks per channel',
        'population': {g: float(size_g[i] * 1e6) for i, g in enumerate(geos)},
        'channels': channel_params, 'controls': [], 'geographies': geos, 'products': products,
        'market_size': dict(zip(geos, size_g)), 'temp_coef': dict(zip(geos, temp_coef_g)),
        'baseline': {k: GUIDE[k] for k in ('base_p', 'trend_p', 'temp_var', 'temp_coef_mean', 'temp_coef_sd', 'error_std')},
        'response': 'additive per day: cvr * a * hill(a) with a the daily geometric adstock of impressions or clicks',
        'source': {'repository': 'https://github.com/facebookexperimental/siMMMulator', 'commit': _raw.git_head(SOURCE),
                   'license': 'MIT', 'patches': _raw.patches('siMMMulator')},
        'adaptations': adaptations,
    }
    # recorded only where a market was redrawn, so a draw without one is byte-identical to its first generation
    redrawn = {f'{p} {g}': m['redraws'] for (p, g), m in meta.items() if m['redraws']}
    if redrawn:
        adaptations.append(f'invalid campaign splits redrawn (decisions.md D12): {redrawn} (market: re-simulations)')
        params['redrawn_markets'] = redrawn
    run_specs = [{'product': p, 'geography': g, 'seed': m['seed'], **({'redraws': m['redraws']} if m['redraws'] else {}),
                  'params': m['params'], 'error_std': m['error_std']} for (p, g), m in meta.items()]
    return {'panel': pd.concat(panels, ignore_index=True), 'contributions': pd.concat(contribs, ignore_index=True), 'params': params,
            'runs': run_specs, 'daily': pd.concat(dailies, ignore_index=True)}


def _invalid(path: str, chans: list) -> bool:
    """A simulation whose campaign split gave a channel negative spend, and so negative media and
    conversions, on some day: siMMMulator's step 2 draws every channel's share of the campaign
    budget from its range and gives the last channel the remainder, which is negative when the
    drawn shares exceed 1 (possible in the 16-channel world, impossible in the 8-channel one)."""
    daily = pd.read_csv(path)
    cols = [c for c in daily.columns if c.startswith(('spend_', 'impressions_', 'clicks_', 'conv_')) and c.split('_', 1)[1] in chans]
    return bool((daily[cols] < 0).to_numpy().any())


def _redraw_invalid(runs: list, meta: dict, products: list, geos: list, chans: list, seed: int) -> None:
    """Re-simulate every market whose campaign split is invalid with the next sub-seed of its own
    stream (attempt a: substream(seed, S_RUN, product, geo, a)) until it is valid. A valid market
    keeps its first seed and is byte-identical to a run without this rule (decisions.md D12)."""
    by_out = {r['out']: r for r in runs}
    for m in meta.values():
        m['redraws'] = 0
    for done in range(MAX_REDRAWS + 1):          # redraws so far; every simulation is checked, the last one included (D32)
        bad = [(pi, gi, meta[(p, g)]) for pi, p in enumerate(products, 1) for gi, g in enumerate(geos) if _invalid(meta[(p, g)]['out'], chans)]
        if not bad:
            return
        if done == MAX_REDRAWS:
            raise RuntimeError(f'meta: {len(bad)} markets still have an invalid campaign split after {MAX_REDRAWS} redraws')
        attempt = done + 1
        again = []
        for pi, gi, m in bad:
            r = by_out[m['out']]
            r['seed'] = m['seed'] = _raw.substream(seed, S_RUN, pi, gi, attempt) & 0x7FFFFFFF
            m['redraws'] = attempt
            again.append(r)
        simulate(again)


def _inflexion(x: np.ndarray, decay: float, gamma: float) -> float:
    """siMMMulator's step 5c inflexion of one channel in one simulation: the gamma quantile of an even
    100-point grid over the range of the daily adstock a_d = x_d + decay * a_d-1, rounded to 4
    decimals (osstudy/audit.py reproduces the package's conversions with it)."""
    a = np.zeros(len(x))
    for d in range(len(x)):
        a[d] = x[d] + (decay * a[d - 1] if d else 0.0)
    return round(float(np.quantile(np.linspace(a.min(), a.max(), 100), gamma)), 4)


def main(argv=None):
    ds = Dataset.parse((argv or sys.argv[1:])[0])
    out = load().truth_dir / ds.key / 'raw'
    _raw.write_raw(out, **generate(ds))
    print(f'{ds.key}: wrote {out}')


if __name__ == '__main__':
    main()
