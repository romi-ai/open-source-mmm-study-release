"""From a generator's raw draw to what the study reads.

Observed bundle (engines may read; nothing else is given to a fit):

    data/<version>/<dataset>/<view>/observed.csv
        product, geography, date, window (init | train | test), kpi, population, m_<ch>, s_<ch>,
        c_<control>. The KPI is blank in the initialization weeks (media history only) and in
        the test weeks (held out: the scorer has the actuals). Media, spend and controls are
        present in every week: test-window media and controls are the known plan the forecast
        is conditional on.
    data/<version>/<dataset>/<view>/columns.json
        channels, controls, media units, products, geographies, the weeks of each window

Truth bundle (scorer only, in a separate tree):

    truth/<version>/<dataset>/raw/           the generator's raw draw (osstudy/generators/_raw.py)
    truth/<version>/<dataset>/<view>/actual.csv   kpi per product, geography, week (all windows)
    truth/<version>/<dataset>/<view>/truth.csv    contribution and spend per product, geography,
                                                  channel and window, at the view's grain
    truth/<version>/<dataset>/truth.json     per product and in total: contribution, spend, ROI and
                                             share of media per channel and window; media share of KPI

Views. The raw draw is at geography x week (per product). `geo-*` keeps it; `national-*` sums KPI,
media, spend, population and contributions over geographies and takes the mean of each control
(Google's notebook aggregates its national table this way; the other two families have no
aggregation rule of their own). Aggregation never changes the weeks. Truth totals are the same in
every view of a draw (checked on write).
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import WINDOWS, Dataset, Study, load

KEY = ['product', 'geography', 'date']
OBSERVED_FILES = ('observed.csv', 'columns.json')


def views_of(study: Study, ds: Dataset) -> tuple:
    return ('geo-product', 'national-product') if study.profiles[ds.profile]['products'] > 1 else ('geo-brand', 'national-brand')


def raw_dir(study: Study, ds: Dataset) -> Path:
    return study.truth_dir / ds.key / 'raw'


def read_raw(study: Study, ds: Dataset):
    d = raw_dir(study, ds)
    panel = pd.read_csv(d / 'panel.csv', parse_dates=['date'])
    contributions = pd.read_csv(d / 'contributions.csv', parse_dates=['date'])
    params = json.loads((d / 'params.json').read_text())
    return panel, contributions, params


def _columns(panel: pd.DataFrame):
    channels = [c[2:] for c in panel.columns if c.startswith('m_')]
    controls = [c[2:] for c in panel.columns if c.startswith('c_')]
    if [c[2:] for c in panel.columns if c.startswith('s_')] != channels:
        raise ValueError('raw panel: media and spend columns differ')
    return channels, controls


def to_view(panel: pd.DataFrame, contributions: pd.DataFrame, view: str):
    """The panel and the weekly contributions at the view's grain."""
    channels, controls = _columns(panel)
    if view.startswith('geo-'):
        return panel.copy(), contributions.copy()
    sums = ['kpi', 'population'] + [f'm_{c}' for c in channels] + [f's_{c}' for c in channels]
    g = panel.groupby(['product', 'date'], sort=True)
    out = g[sums].sum(min_count=1)
    for c in controls:
        out[f'c_{c}'] = g[f'c_{c}'].mean()
    out = out.reset_index()
    out.insert(1, 'geography', 'national')
    contrib = contributions.groupby(['product', 'date', 'channel'], sort=True)['contribution'].sum().reset_index()
    contrib.insert(1, 'geography', 'national')
    return out[panel.columns.tolist()], contrib[contributions.columns.tolist()]


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(text)
    os.replace(tmp, path)


def _csv(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, float_format='%.10g', date_format='%Y-%m-%d')


def build_bundles(ds: Dataset, study: Study) -> dict:
    """The observed and truth bundles of a dataset, computed from its raw draw and not written:
    view -> {'observed', 'columns', 'actual', 'truth', 'totals'} (the audit compares the written
    bundles against these, row by row)."""
    panel, contributions, params = read_raw(study, ds)
    channels, controls = _columns(panel)
    weeks = study.weeks()
    window = dict(zip(weeks, study.window_of_week()))
    if sorted(panel['date'].unique()) != list(weeks):
        raise ValueError(f'{ds.key}: raw weeks differ from the study calendar')
    media_unit = {}
    first_product = params['products'][0]
    for c in channels:
        media_unit[c] = params['channels'][first_product][c]['media_unit']
    out = {}
    for view in views_of(study, ds):
        vp, vc = to_view(panel, contributions, view)
        vp.insert(3, 'window', vp['date'].map(window))
        vc['window'] = vc['date'].map(window)
        observed = vp.copy()
        observed.loc[observed['window'] != 'train', 'kpi'] = np.nan
        if observed['population'].isna().all():
            observed = observed.drop(columns='population')
        columns = {
            'dataset': ds.key, 'family': ds.family, 'profile': ds.profile, 'view': view,
            'channels': channels, 'controls': controls, 'media_unit': media_unit,
            'products': sorted(vp['product'].unique()), 'geographies': sorted(vp['geography'].unique()),
            'has_population': 'population' in observed.columns,
            'weeks': {w: [d.strftime('%Y-%m-%d') for d, k in window.items() if k == w] for w in ('init', 'train', 'test')},
        }
        spend = vp.melt(id_vars=KEY + ['window'], value_vars=[f's_{c}' for c in channels], var_name='channel', value_name='spend')
        spend['channel'] = spend['channel'].str[2:]
        cell = ['product', 'geography', 'channel', 'window']
        truth = vc.groupby(cell)['contribution'].sum().reset_index().merge(
            spend.groupby(cell)['spend'].sum().reset_index(), on=cell, validate='one_to_one')
        out[view] = {'observed': observed.sort_values(KEY).reset_index(drop=True), 'columns': columns,
                     'actual': vp[KEY + ['window', 'kpi']].sort_values(KEY).reset_index(drop=True),
                     'truth': truth[truth['window'] != 'init'].reset_index(drop=True),
                     'totals': truth.groupby(['product', 'channel', 'window'])[['contribution', 'spend']].sum()}
    return out


def write_bundles(ds: Dataset, study: Study | None = None) -> dict:
    """Write the observed and truth bundles of a dataset from its raw draw. Returns truth.json."""
    study = study or load()
    built = build_bundles(ds, study)
    for view, b in built.items():
        vdir = study.data_dir / ds.key / view
        _write(vdir / 'observed.csv', _csv(b['observed']))
        _write(vdir / 'columns.json', json.dumps(b['columns'], indent=1))
        tdir = study.truth_dir / ds.key / view
        _write(tdir / 'actual.csv', _csv(b['actual']))
        _write(tdir / 'truth.csv', _csv(b['truth']))
    a, b = [built[v]['totals'] for v in views_of(study, ds)]
    if not np.allclose(a.to_numpy(), b.reindex(a.index).to_numpy(), rtol=1e-9, atol=1e-6):
        raise ValueError(f'{ds.key}: truth totals differ between views')
    panel, _, params = read_raw(study, ds)
    panel['window'] = panel['date'].map(dict(zip(study.weeks(), study.window_of_week())))
    summary = _summary(ds, study, a, panel, params)
    _write(study.truth_dir / ds.key / 'truth.json', json.dumps(summary, indent=1))
    return summary


def _summary(ds, study, totals: pd.DataFrame, panel: pd.DataFrame, params: dict) -> dict:
    """truth.json: per product and for the total, per window: channel contribution, spend, ROI and
    share of media; the media share of the KPI."""
    kpi = panel.groupby(['product', 'window'])['kpi'].sum()
    out = {'dataset': ds.key, 'family': ds.family, 'profile': ds.profile, 'seed': params['seed'],
           'roi': 'incremental KPI (revenue) in the window per spend dollar in the window',
           'products': {}, 'total': {}}

    def block(tot: pd.DataFrame, kpi_by_window) -> dict:
        res = {}
        for w in WINDOWS:
            t = tot.xs(w, level='window')
            media = float(t['contribution'].sum())
            res[w] = {'kpi': float(kpi_by_window[w]), 'media_share_of_kpi': media / float(kpi_by_window[w]),
                      'channels': {ch: {'contribution': float(r['contribution']), 'spend': float(r['spend']),
                                        'roi': float(r['contribution'] / r['spend']) if r['spend'] > 0 else None,
                                        'share_of_media': float(r['contribution'] / media) if media > 0 else None}
                                   for ch, r in t.iterrows()}}
        return res

    for product in sorted(panel['product'].unique()):
        out['products'][product] = block(totals.xs(product, level='product'), kpi.xs(product, level='product'))
    if panel['product'].nunique() == 1:
        out['total'] = next(iter(out['products'].values()))
    else:
        # product panels have product-specific media: there is no cross-product channel total
        out['total'] = None
    return out


def observed_sha256(study: Study, ds: Dataset, view: str) -> str:
    h = hashlib.sha256()
    for name in OBSERVED_FILES:
        h.update((study.data_dir / ds.key / view / name).read_bytes())
    return h.hexdigest()


@dataclass
class Observed:
    """What an engine reads: one dataset at one view."""
    dataset: str
    view: str
    frame: pd.DataFrame          # every week: product, geography, date, window, kpi (NaN outside train), ...
    channels: list
    controls: list
    media_unit: dict
    products: list
    geographies: list
    has_population: bool

    def media(self, ch: str) -> str:
        return f'm_{ch}'

    def spend(self, ch: str) -> str:
        return f's_{ch}'

    def control(self, name: str) -> str:
        return f'c_{name}'

    def window(self, *names: str) -> pd.DataFrame:
        return self.frame[self.frame['window'].isin(names)].reset_index(drop=True)

    def dates(self, name: str) -> list:
        return sorted(self.frame.loc[self.frame['window'] == name, 'date'].unique())


def load_observed(dataset: str, view: str, study: Study | None = None) -> Observed:
    """Engines' only data access. Reads the observed bundle and nothing under truth/."""
    study = study or load()
    d = study.data_dir / dataset / view
    if not (d / 'observed.csv').exists():
        raise FileNotFoundError(f'no observed bundle for {dataset} {view} in {d}; run `python -m osstudy generate`')
    cols = json.loads((d / 'columns.json').read_text())
    frame = pd.read_csv(d / 'observed.csv', parse_dates=['date'])
    if frame.loc[frame['window'] != 'train', 'kpi'].notna().any():
        raise ValueError(f'{dataset} {view}: the observed bundle carries KPI outside the training window')
    return Observed(dataset, view, frame, cols['channels'], cols['controls'], cols['media_unit'], cols['products'],
                    cols['geographies'], cols['has_population'])
