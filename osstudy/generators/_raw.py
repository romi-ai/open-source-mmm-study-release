"""The raw draw every generator adapter writes, in one format (numpy and pandas only, so it runs in
each generator's own environment). `osstudy.bundle` turns a raw draw into the observed bundles
the engines read and the truth bundle the scorer reads.

truth/<version>/<dataset>/raw/
    aux.csv, runs.json optional: what the audit needs to recompute the truth independently
    panel.csv          one row per product x geography x week (every week: initialization, training,
                       test): product, geography, date, kpi, population, m_<ch> (the media variable
                       the models are given), s_<ch> (spend, dollars), c_<control>
    contributions.csv  product, geography, date, channel, contribution: the channel's removal
                       contribution to the KPI in that cell and week (the noiseless outcome with
                       the channel's whole history as generated minus the same with it removed)
    params.json        family, dataset, seed, channels (id -> upstream name, media unit, generating
                       parameters), controls, source pins and patches, notes

Identifiers are neutral: products p1.., geographies geo01.., channels ch01.. (params.json maps
them to the upstream names).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ['product', 'geography', 'date']


def geo_ids(n: int) -> list:
    return [f'geo{i:02d}' for i in range(1, n + 1)]


def channel_ids(n: int) -> list:
    return [f'ch{i:02d}' for i in range(1, n + 1)]


def product_ids(n: int) -> list:
    return ['all'] if n == 1 else [f'p{i}' for i in range(1, n + 1)]


def substream(seed: int, *key: int) -> int:
    """An independent 32-bit seed for a named sub-stream of a dataset seed."""
    return int(np.random.SeedSequence([int(seed), *[int(k) for k in key]]).generate_state(1)[0])


def write_raw(out_dir: Path, panel: pd.DataFrame, contributions: pd.DataFrame, params: dict,
              aux: pd.DataFrame | None = None, runs: list | None = None, daily: pd.DataFrame | None = None) -> None:
    """`aux`: further scorer-only columns per product, geography, week that the audit needs to
    recompute the truth (aux.csv). `runs`: the generator calls behind the draw (runs.json).
    `daily`: per product, geography, channel and day, the inputs of a daily response (daily.csv;
    the counterfactual truth of osstudy/allocation.py)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    panel = panel.sort_values(KEY).reset_index(drop=True)
    contributions = contributions.sort_values(KEY + ['channel']).reset_index(drop=True)
    tables = [('panel.csv', panel), ('contributions.csv', contributions)]
    if aux is not None:
        tables.append(('aux.csv', aux.sort_values(KEY).reset_index(drop=True)))
    if daily is not None:
        tables.append(('daily.csv', daily.sort_values(['product', 'geography', 'channel', 'day']).reset_index(drop=True)))
    if runs is not None:
        tmp = out_dir / f'runs.json.{os.getpid()}.tmp'
        tmp.write_text(json.dumps(runs, indent=1, default=_json))
        os.replace(tmp, out_dir / 'runs.json')
    for name, df in tables:
        tmp = out_dir / (name + f'.{os.getpid()}.tmp')
        df.to_csv(tmp, index=False, float_format='%.10g', date_format='%Y-%m-%d')
        os.replace(tmp, out_dir / name)
    tmp = out_dir / f'params.json.{os.getpid()}.tmp'
    tmp.write_text(json.dumps(params, indent=1, default=_json))
    os.replace(tmp, out_dir / 'params.json')


def _json(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (pd.Timestamp,)):
        return x.strftime('%Y-%m-%d')
    return str(x)


def git_head(path: Path) -> str | None:
    import subprocess
    out = subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else None


def patches(prefix: str) -> list:
    d = Path(__file__).with_name('patches')
    return sorted(p.name for p in d.glob(f'{prefix}-*.patch'))
