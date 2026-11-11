"""Robyn (Meta): ridge regression on adstocked, Hill-saturated media, hyperparameters searched by
Nevergrad, one model chosen from the Pareto clusters. National series only.

Configurations (configs/oss_laptop_v1.yaml):
    robyn/national      national-brand     one model
    robyn/per_product   national-product   one model per product; the iteration is the three together

The fit is osstudy/engines/robyn.R; this module writes its input, runs it once per product and
records the result. Robyn is given, per channel, the bundle's spend as paid_media_spends and the
bundle's media variable as paid_media_vars (its native exposure handling), the bundle's controls
as context variables (less any constant in training), and the calendar through prophet's trend
and yearly season fitted on the training weeks (no holidays: the worlds are synthetic).

Media history: Robyn would take earlier rows through its modelling window, but it needs the KPI
of every row it is given (prophet is fitted on all of them); the bundle's initialization weeks
carry none, so Robyn starts at the first training week, adstock from zero.

Robyn's diagnostics are its own (docs/oss_laptop_v1/decisions.md): the study requires finite
outputs, a completed search and a verified reconstruction; it reports no R-hat for Robyn and
does not treat completion as proof that the search found the optimum.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from ._common import allocation_grid, allocation_response, overrides as _overrides, parse_args, recording   # starts the process timer

import pandas as pd

from .. import bundle
from ..config import ENVS, load

SCRIPT = Path(__file__).with_name('robyn.R')
RSCRIPT = os.environ.get('RSCRIPT_BIN') or shutil.which('Rscript') or '/opt/homebrew/bin/Rscript'
NEVERGRAD_PYTHON = str(ENVS['driver'])       # Robyn's Nevergrad search runs through reticulate
MODES = {'national': 'national-brand', 'per_product': 'national-product'}


def engine_version() -> str:
    out = subprocess.run([RSCRIPT, '-e', 'cat(as.character(packageVersion("Robyn")), as.character(packageVersion("prophet")), R.version.string, sep = "|")'],
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f'Robyn is not installed for {RSCRIPT}: {out.stderr.strip()[-500:]}')
    robyn, prophet, r = out.stdout.strip().split('|')
    ng = subprocess.run([NEVERGRAD_PYTHON, '-c', 'import importlib.metadata as m; print(m.version("nevergrad"))'],
                        capture_output=True, text=True)
    return f"Robyn {robyn}, prophet {prophet}, nevergrad {ng.stdout.strip() if ng.returncode == 0 else 'unavailable'}, {r}"


def settings_for(configuration: str) -> dict:
    study = load()
    s = study.engine_settings('robyn')
    s.update(configuration=configuration, cores=int(study.execution['robyn_cores']), saturation='hill',
             hyperparameter_ranges={'alphas': [0.5, 3], 'gammas': [0.3, 1], 'thetas': [0, 0.8]},
             media_history='none (adstock from zero at the first training week)',
             selection='Robyn selectID from its clusters, else the top_sol with the lowest NRMSE',
             allocation_grid=allocation_grid(study))
    s.update(_overrides())
    if os.environ.get('OSSTUDY_QUICK') == '1':
        s.update(trials=1, iterations=200, quick=True)
    return s


def _input(obs, product):
    frame = obs.frame[(obs.frame['product'] == product) & (obs.frame['window'] != 'init')].sort_values('date')
    if frame['geography'].nunique() != 1:
        raise ValueError(f'robyn needs one national series; {obs.dataset} {obs.view} has {frame["geography"].nunique()} geographies')
    train = frame[frame['window'] == 'train']
    dropped = [c for c in obs.controls if train[obs.control(c)].nunique() <= 1]
    context = [c for c in obs.controls if c not in dropped]
    inp = pd.DataFrame({'DATE': frame['date'].dt.strftime('%Y-%m-%d'), 'dep_var': frame['kpi'].to_numpy(float),
                        'is_train': (frame['window'] == 'train').astype(int).to_numpy()})
    for c in obs.channels:
        inp[f's_{c}'] = frame[obs.spend(c)].to_numpy(float)
        inp[f'm_{c}'] = frame[obs.media(c)].to_numpy(float)
    for c in context:
        inp[c] = frame[obs.control(c)].to_numpy(float)
    return inp, context, dropped


def _fit(inp, channels, context, settings, workdir: Path) -> tuple[dict, str]:
    csv, js = workdir / 'input.csv', workdir / 'output.json'
    inp.to_csv(csv, index=False)
    cmd = [RSCRIPT, str(SCRIPT), '--input', str(csv), '--output', str(js), '--channels', ','.join(channels),
           '--trials', str(settings['trials']), '--iterations', str(settings['iterations']),
           '--adstock', settings['adstock'], '--seed', str(settings['seed']), '--cores', str(settings['cores']),
           '--response-grid', ','.join(repr(float(m)) for m in settings['allocation_grid'])]
    if context:
        cmd += ['--context', ','.join(context)]
    if settings['prophet_vars']:
        cmd += ['--prophet-vars', ','.join(settings['prophet_vars'])]
    if settings['ts_validation']:
        cmd.append('--ts-validation')
    if settings.get('quick'):
        cmd.append('--quick')
    proc = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, 'RETICULATE_PYTHON': NEVERGRAD_PYTHON})
    log = proc.stdout + proc.stderr
    if proc.returncode != 0:
        raise RuntimeError(f'robyn.R exited {proc.returncode}:\n{log[-3000:]}')
    return json.loads(js.read_text()), log


def _curves(responses: list, channels: list, grid: list) -> dict:
    """The window-plan response robyn.R computed per product (its own status there), as curves."""
    curves = []
    for product, r, dropped in responses:
        if r.get('status') != 'ok':
            raise ValueError(f"{product}: robyn.R's window-plan response failed: {r.get('error')}")
        if [round(float(m), 10) for m in r['grid']] != grid:
            raise ValueError(f"robyn.R computed the window-plan response on {r['grid']}")
        for ch in channels:
            values = (r.get('values') or {}).get(ch)
            if values is None and ch not in dropped:
                raise ValueError(f'robyn.R returned no window-plan response for {ch}')
            curves.append({'product': product, 'channel': ch,
                           'values': [float(v) for v in values] if values is not None else [0.0] * len(grid)})
    return {'curves': curves, 'checks': {'m1_vs_test_term': 'checked in robyn.R (tolerance REL_TOL of mean KPI)'}}


def run(configuration: str, dataset: str, output: str) -> None:
    settings = settings_for(configuration)
    with recording(output, engine_version, settings) as out:
        timer = out['_timer']
        mode = configuration.split('/')[1]
        obs = bundle.load_observed(dataset, MODES[mode])
        if mode == 'national' and obs.products != ['all']:
            raise ValueError(f'{configuration} expects a single-product bundle, found {obs.products}')
        timer.mark('import')
        fitted, cells, totals, responses, response_s, models = [], [], [], [], 0.0, {}
        for product in obs.products:
            inp, context, dropped_context = _input(obs, product)
            timer.mark('data')
            with tempfile.TemporaryDirectory(prefix='robyn_') as tmp:
                res, log = _fit(inp, obs.channels, context, settings, Path(tmp))
            timer.mark('fit')
            for w in ('train', 'test'):
                o = res[w]
                fitted += [{'product': product, 'geography': 'national', 'window': w, 'date': d, 'fitted': float(v)}
                           for d, v in zip(o['dates'], o['fitted'])]
                missing = set(obs.channels) - set(o['contribution']) - set(res['dropped_channels'])
                if missing:
                    raise RuntimeError(f'robyn.R returned no {w} contribution for {sorted(missing)}')
                for ch in obs.channels:
                    rec = {'product': product, 'channel': ch, 'window': w, 'contribution': float(o['contribution'].get(ch, 0.0)),
                           'lo': None, 'hi': None}
                    totals.append(rec)
                    cells.append({**rec, 'geography': 'national'})
            responses.append((product, res['response'], res['dropped_channels']))
            response_s += float(res['diagnostics']['timing_s']['response'])
            models[product] = {**res['diagnostics'], 'dropped_channels': res['dropped_channels'], 'context': context,
                               'dropped_context': dropped_context, 'engine_log_tail': log[-1500:]}
            timer.mark('predict')
        out['fitted'], out['cells'], out['totals'] = fitted, cells, totals
        out['diagnostics'] = {
            'bayesian': False, 'models': models,
            'reconstruction_max_dev': max(max(m['reconstruction_max_dev'].values()) for m in models.values()),
            'search_s': sum(m['timing_s']['search'] for m in models.values()),
        }
        grid = settings['allocation_grid']
        allocation_response(out, load(), grid, lambda clock: _curves(responses, obs.channels, grid))
        out['response']['seconds'] = round(response_s, 3)          # computed inside robyn.R, per product


if __name__ == '__main__':
    run(*parse_args())
