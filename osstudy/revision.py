"""Revision analyses after the referee reviews (docs/oss_laptop_v1/decisions.md D37 to D39, D44).

They never touch the frozen results or the sensitivity trees. Each analysis writes its own tree,
results/<version>/revision/<name>/<version>/ (fits, attempts, ledger), selected through
OSSTUDY_RESULTS. Their machine time is outside the study's 72-hour allowance, which D37 closed at
65.5 hours, and under the revision's own cap, CAP_H: every attempt of every tree counts, and no
fit starts unless its full deadline still fits (D37). A fit the cap leaves unrun is budget-limited.

Trees
  dev                development attempts of the new adapter paths (never an analysis' result)
  prior_check        D38, verification 1: the override's roi_m parameters at Meridian's default
                     mean and sd against those of the default prior, without sampling
  prior_m40_s20      D38: the matched baseline (the default mean and sd, through the override)
  prior_m20_s20, prior_m60_s20, prior_m40_s10, prior_m40_s40
                     D38: the four variants of the prior's mean and sd of the total media share
  prior_predictive   D38: prior draws of the total media share of the training window, no fit
  seed1 ... seed5    D39: fitting seeds; seed1 holds only the cell with no earlier seed-1 fit
  pymc_verify        D44: PyMC-Marketing's national model with the default prior through the revised
                     adapter, first evaluation dataset of the two cells that have frozen fits
  pymc_prior_predictive
                     D44: prior draws of the total media share under the spend-share prior, no fit
  pymc_spend_share   D44: the national model with the documented spend-share prior
  pymc_default       D44: the default-prior baseline of the cell that has no evaluation fits
  pymc_geo_per_cell  D44: the geographic model with the package's default pooling under dimensions

Order (D38, D39): prior_check; the baseline; its verification against the frozen fits; the
prior-predictive runs; the fitting seeds; the prior variants, which do not start unless both
verifications passed. The tables are built by scripts/revision_report.py.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import results, runner, scoring
from .config import Cell, Dataset, Fit, Study, load, location

CAP_H = 10.0                    # D37
MAX_SLEEP_REATTEMPTS = 2
KIND = 'revision'

# D38: one national Meridian cell per generator, at its frozen settings variant, on all ten evaluation datasets
PRIOR_CELLS = (('pymclabs/media16/meridian/national', 'repair'), ('google/media16/meridian/national', 'repair'),
               ('meta/reference/meridian/national', 'base'))
PRIOR_SETTINGS = (('m40_s20', 0.4, 0.2), ('m20_s20', 0.2, 0.2), ('m60_s20', 0.6, 0.2), ('m40_s10', 0.4, 0.1), ('m40_s40', 0.4, 0.4))
BASELINE = PRIOR_SETTINGS[0]
REPRODUCTION_TOLERANCE = 1e-6   # D38, verification 2: every scored total, relative to the fit's largest total
PRIOR_CHECK_DRAWS = 200
PRIOR_PREDICTIVE_DRAWS = 2000
PRIOR_PREDICTIVE_CONFIGURATIONS = ('meridian/national', 'pymc/national', 'meridian/geo', 'pymc/geo')

# D39: (cell, settings variant, where the seed-1 fits are)
SEED_CELLS = (('pymclabs/reference/meridian/national', 'base', 'practitioner'),
              ('pymclabs/reference/pymc/national', 'base', 'frozen'),
              ('pymclabs/reference/robyn/national', 'base', 'frozen'),
              ('google/reference/meridian/national', 'base', 'frozen'),
              ('google/reference/pymc/national', 'repair', 'frozen'),
              ('google/reference/robyn/national', 'base', 'frozen'),
              ('meta/reference/meridian/national', 'base', 'frozen'),
              ('meta/reference/pymc/national', 'base', 'new'),
              ('meta/reference/robyn/national', 'base', 'frozen'))
SEEDS = (1, 2, 3, 4, 5)
SEED_DATASETS = (1, 2, 3)

# The frozen results tree, read once at import: `tree` later points OSSTUDY_RESULTS at a revision
# tree for this process and its children (fit adapters, which never import this module).
FROZEN_RESULTS = location('OSSTUDY_RESULTS')


def frozen_dir(study: Study) -> Path:
    return FROZEN_RESULTS / study.version


def root(study: Study) -> Path:
    return frozen_dir(study) / 'revision'


def tree(name: str) -> Study:
    """The study with its results directory switched to a revision tree (this process and its children)."""
    study = load()
    os.environ['OSSTUDY_RESULTS'] = str(root(study) / name)
    return study


def tree_dir(study: Study, name: str) -> Path:
    return root(study) / name / study.version


def hours(study: Study) -> dict:
    """Machine-hours recorded so far, per revision tree."""
    return {p.parent.parent.name: sum(e['seconds'] for e in results.read_jsonl(p)) / 3600.0
            for p in sorted(root(study).glob(f'*/{study.version}/ledger.jsonl'))}


def budget_allows(study: Study) -> tuple[bool, str]:
    need, used = study.execution['timeout_min'] / 60.0, sum(hours(study).values())
    return (used + need <= CAP_H), f'{used:.2f} h used of the revision cap of {CAP_H:.0f} h (every revision tree; D37)'


def read_at(directory: Path, fit: Fit) -> dict | None:
    """A fit's stored result in the results directory `directory` (the frozen one, or a tree's)."""
    c = fit.cell
    conf = c.configuration.replace('/', '__') + ('' if fit.variant == 'base' else f'__{fit.variant}')
    p = directory / 'fits' / fit.dataset.stage / c.family / c.profile / conf / f'{fit.dataset.key}.json'
    return json.loads(p.read_text()) if p.exists() else None


# ---------------------------------------------------------------- running

def _fit(name: str, fit: Fit, settings: dict, log, kind: str = KIND, quick: bool = False, store: bool = True) -> dict | None:
    """One fit in the tree `name` with `settings` merged over its variant's (runner.run_fit), unless
    the tree already holds it. None: the cap, or repeated sleep, stopped it; the callers stop too."""
    study = tree(name)
    existing = read_at(study.results_dir, fit) if store else None
    if existing is not None and existing['run']['status'] != 'void_sleep':
        return existing
    env = {'OSSTUDY_SET': json.dumps(settings)} if settings else {}
    if quick:
        env['OSSTUDY_QUICK'] = '1'
    for _ in range(1 + MAX_SLEEP_REATTEMPTS):
        ok, why = budget_allows(study)
        if not ok:
            log(f'STOPPED: budget: {why}. Remaining fits are budget-limited.')
            return None
        runner.wait_for_quiet(log)
        res = runner.run_fit(fit, study, kind=kind, extra_env=env, store=store)
        v, why = results.verdict(study, res)
        log(f'{name}: {fit.key}: {v} in {res["run"]["runtime_s"] / 60:.2f} min' + (f' ({str(why)[:140]})' if v != 'accepted' else ''))
        if res['run']['status'] != 'void_sleep':
            return res
    log(f'STOPPED: {fit.key} voided by sleep {1 + MAX_SLEEP_REATTEMPTS} times; not a measurement; rerun to resume')
    return None


def _prior_fit(cell_key: str, variant: str, k: int) -> Fit:
    cell = Cell.parse(cell_key)
    return Fit(cell, Dataset(cell.family, cell.profile, 'eval', k), variant)


def run_dev(cell_key: str, dataset_key: str, variant: str, settings: dict, quick: bool, log=print) -> dict | None:
    """A development attempt of a new adapter path: counted under the cap, stored with the attempt only."""
    return _fit('dev', Fit(Cell.parse(cell_key), Dataset.parse(dataset_key), variant), settings, log, kind='development', quick=quick, store=False)


def run_prior_check(log=print) -> dict | None:
    """D38, verification 1. For each prior-sensitivity cell, on its first evaluation dataset: the
    adapter builds the model with the override at Meridian's default mean and sd and the same model
    with the default prior, and records both roi_m distributions; they must be equal bit for bit."""
    study, out = load(), {'cells': {}, 'passed': True}
    _, mean, sd = BASELINE
    for cell_key, variant in PRIOR_CELLS:
        fit = _prior_fit(cell_key, variant, 1)
        res = _fit('prior_check', fit, {'media_prior': {'mean': mean, 'sd': sd}, 'prior_predictive': PRIOR_CHECK_DRAWS}, log)
        if res is None:
            return None
        pp = (res.get('engine') or {}).get('prior_predictive') or {}
        ok = res['run']['status'] == 'ok' and bool(pp) and all(m['roi_m'] == m['roi_m_default'] and m['roi_m']['loc'] for m in pp.values())
        out['cells'][fit.key] = {'status': res['run']['status'], 'equal': bool(ok),
                                 'models': {p: {'roi_m': m['roi_m'], 'roi_m_default': m['roi_m_default']} for p, m in pp.items()}}
        out['passed'] = out['passed'] and bool(ok)
        log(f'prior check, {fit.key}: roi_m parameters ' + ('equal to the default prior\'s' if ok else 'DIFFER from the default prior\'s'))
    results.write_json(root(study) / 'prior_check.json', out)
    return out


def _settings_name(setting: tuple) -> str:
    return f'prior_{setting[0]}'


def run_prior_setting(setting: tuple, log=print) -> bool:
    """Every fit of one setting of D38: datasets as the outer loop, the cells within. False: stopped."""
    _, mean, sd = setting
    n = int(load().raw['stages']['eval'])
    for k in range(1, n + 1):
        for cell_key, variant in PRIOR_CELLS:
            if _fit(_settings_name(setting), _prior_fit(cell_key, variant, k), {'media_prior': {'mean': mean, 'sd': sd}, 'mcse_totals': True}, log) is None:
                return False
    return True


def _totals(res: dict) -> pd.Series:
    t = pd.DataFrame(res['engine']['totals'])
    return t.set_index(['product', 'channel', 'window'])['contribution'].astype(float).sort_index()


def verify_baseline(log=print) -> dict:
    """D38, verification 2. Every baseline fit against its frozen fit: the same verdict under the
    frozen rule, and every scored channel total within REPRODUCTION_TOLERANCE of the frozen value,
    relative to the largest total of the fit. Written to revision/prior_baseline_verification.json."""
    study = load()
    n, out = int(study.raw['stages']['eval']), {'tolerance': REPRODUCTION_TOLERANCE, 'fits': {}, 'missing': [], 'passed': True}
    for k in range(1, n + 1):
        for cell_key, variant in PRIOR_CELLS:
            fit = _prior_fit(cell_key, variant, k)
            new, old = read_at(tree_dir(study, _settings_name(BASELINE)), fit), read_at(frozen_dir(study), fit)
            if new is None or old is None or new['run']['status'] == 'void_sleep':
                out['missing'].append(fit.key)
                out['passed'] = False
                continue
            v_new, v_old = results.verdict(study, new)[0], results.verdict(study, old)[0]
            row = {'verdict': v_new, 'frozen_verdict': v_old, 'max_rel_dev': None}
            if new['run']['status'] == 'ok' and old['run']['status'] == 'ok':
                a, b = _totals(new), _totals(old)
                row['max_rel_dev'] = float((a - b).abs().max() / b.abs().max()) if a.index.equals(b.index) else float('inf')
            row['reproduced'] = bool(v_new == v_old and (row['max_rel_dev'] is not None and row['max_rel_dev'] <= REPRODUCTION_TOLERANCE
                                                         or new['run']['status'] != 'ok' and old['run']['status'] != 'ok'))
            out['fits'][fit.key] = row
            out['passed'] = out['passed'] and row['reproduced']
    devs = [r['max_rel_dev'] for r in out['fits'].values() if r['max_rel_dev'] is not None]
    out['largest_rel_dev'] = max(devs) if devs else None
    results.write_json(root(study) / 'prior_baseline_verification.json', out)
    log(f'baseline verification: {sum(r["reproduced"] for r in out["fits"].values())} of {len(out["fits"])} fits reproduce their frozen fit '
        f'(largest relative deviation {out["largest_rel_dev"]}); {len(out["missing"])} missing; ' + ('PASSED' if out['passed'] else 'NOT PASSED'))
    return out


def _verified(study: Study) -> tuple[bool, str]:
    for name in ('prior_check.json', 'prior_baseline_verification.json'):
        p = root(study) / name
        if not p.exists() or not json.loads(p.read_text()).get('passed'):
            return False, f'{name} is missing or did not pass (D38: no variant runs until it does, or the owner decides)'
    return True, ''


def run_prior_variants(log=print) -> bool:
    """The four variants of D38: datasets as the outer loop, then the settings, the cells within."""
    study = load()
    ok, why = _verified(study)
    if not ok:
        log(f'STOPPED: {why}')
        return False
    for k in range(1, int(study.raw['stages']['eval']) + 1):
        for setting in PRIOR_SETTINGS[1:]:
            for cell_key, variant in PRIOR_CELLS:
                _, mean, sd = setting
                if _fit(_settings_name(setting), _prior_fit(cell_key, variant, k), {'media_prior': {'mean': mean, 'sd': sd}, 'mcse_totals': True}, log) is None:
                    return False
    return True


def prior_predictive_fits(study: Study) -> list:
    return [Fit(cell, Dataset(cell.family, cell.profile, 'eval', 1)) for cell in study.cells()
            if cell.configuration in PRIOR_PREDICTIVE_CONFIGURATIONS]


def run_prior_predictive(log=print) -> bool:
    """D38: prior draws of the total media share, both Bayesian platforms' national and geographic
    configurations on the first evaluation dataset of every generator and profile, base settings."""
    for fit in prior_predictive_fits(load()):
        if _fit('prior_predictive', fit, {'prior_predictive': PRIOR_PREDICTIVE_DRAWS}, log) is None:
            return False
    return True


def seed_fits() -> list:
    """(fitting seed, fit) of D39 in running order: the missing seed-1 fits, then seeds 2 to 5 as the
    outer loop, the cells in SEED_CELLS order, the datasets within."""
    out = []
    for seed in SEEDS:
        for cell_key, variant, source in SEED_CELLS:
            if seed == 1 and source != 'new':
                continue
            cell = Cell.parse(cell_key)
            out += [(seed, Fit(cell, Dataset(cell.family, cell.profile, 'eval', k), variant)) for k in SEED_DATASETS]
    return out


def run_seeds(log=print) -> bool:
    for seed, fit in seed_fits():
        settings = {'seed': seed, **({} if fit.cell.platform == 'robyn' else {'mcse_totals': True})}
        if _fit(f'seed{seed}', fit, settings, log) is None:
            return False
    return True


# ---------------------------------------------------------------- D44: PyMC-Marketing's priors and geographic pooling

# (cell, settings variant, where the default-prior baseline is)
PYMC_PRIOR_CELLS = (('google/media16/pymc/national', 'repair', 'frozen'),
                    ('pymclabs/media16/pymc/national', 'base', 'frozen'),
                    ('meta/reference/pymc/national', 'base', 'seed1 (datasets 1 to 3) and new'))
PYMC_GEO_CELL = ('google/reference/pymc/geo', 'base')
SPEND_SHARE = {'beta_prior': 'spend_share'}
PER_CELL = {'media_params': 'per_cell'}


def _eval_fits(cell_key: str, variant: str) -> list:
    return [_prior_fit(cell_key, variant, k) for k in range(1, int(load().raw['stages']['eval']) + 1)]


def run_pymc_verify(log=print) -> dict | None:
    """D44, verification: the default prior through the revised adapter against the frozen fit, on the
    first evaluation dataset of the two national cells that have frozen fits. Written to
    revision/pymc_baseline_verification.json; a cell that fails has its baseline refitted."""
    study, out = load(), {'tolerance': REPRODUCTION_TOLERANCE, 'fits': {}, 'passed': True}
    for cell_key, variant, source in PYMC_PRIOR_CELLS:
        if source != 'frozen':
            continue
        fit = _prior_fit(cell_key, variant, 1)
        new = _fit('pymc_verify', fit, {'mcse_totals': True}, log)
        if new is None:
            return None
        old = read_at(frozen_dir(study), fit)
        v_new, v_old = results.verdict(study, new)[0], results.verdict(study, old)[0]
        a, b = _totals(new), _totals(old)
        dev = float((a - b).abs().max() / b.abs().max()) if a.index.equals(b.index) else float('inf')
        row = {'cell': cell_key, 'verdict': v_new, 'frozen_verdict': v_old, 'max_rel_dev': dev, 'reproduced': bool(v_new == v_old and dev <= REPRODUCTION_TOLERANCE)}
        out['fits'][fit.key] = row
        out['passed'] = out['passed'] and row['reproduced']
        log(f'pymc verification, {fit.key}: verdict {v_new} (frozen {v_old}), largest relative deviation {dev:.2e}: '
            + ('reproduced' if row['reproduced'] else 'NOT reproduced'))
    results.write_json(root(study) / 'pymc_baseline_verification.json', out)
    return out


def _pymc_baseline_source(study: Study, cell_key: str, source: str) -> str:
    """'frozen', or 'refit' when the cell has no frozen fits or its verification did not pass (D44)."""
    if source != 'frozen':
        return 'refit'
    p = root(study) / 'pymc_baseline_verification.json'
    rows = json.loads(p.read_text())['fits'] if p.exists() else {}
    hit = [r for r in rows.values() if r.get('cell') == cell_key]
    return 'frozen' if hit and all(r['reproduced'] for r in hit) else 'refit'


def run_pymc_prior_predictive(log=print) -> bool:
    for cell_key, variant, _ in PYMC_PRIOR_CELLS:
        if _fit('pymc_prior_predictive', _prior_fit(cell_key, variant, 1), {**SPEND_SHARE, 'prior_predictive': PRIOR_PREDICTIVE_DRAWS}, log) is None:
            return False
    return True


def _run_cell(name: str, cell_key: str, variant: str, settings: dict, log, skip_stored_in: str | None = None) -> bool:
    study = load()
    for fit in _eval_fits(cell_key, variant):
        if skip_stored_in and read_at(tree_dir(study, skip_stored_in), fit) is not None:
            continue
        if _fit(name, fit, {**settings, 'mcse_totals': True}, log) is None:
            return False
    return True


def run_pymc(log=print) -> None:
    """Everything of D44 in its order; resumable (a stored fit is not run again)."""
    study = load()
    check = run_pymc_verify(log)
    if check is None or not run_pymc_prior_predictive(log):
        return
    google, pymclabs, meta = PYMC_PRIOR_CELLS
    if not _run_cell('pymc_spend_share', google[0], google[1], SPEND_SHARE, log):
        return
    if not _run_cell('pymc_geo_per_cell', *PYMC_GEO_CELL, PER_CELL, log):
        return
    if not _run_cell('pymc_spend_share', pymclabs[0], pymclabs[1], SPEND_SHARE, log):
        return
    if not _run_cell('pymc_default', meta[0], meta[1], {}, log, skip_stored_in='seed1'):      # datasets 1 to 3: the seed-1 fits of D39
        return
    if not _run_cell('pymc_spend_share', meta[0], meta[1], SPEND_SHARE, log):
        return
    for cell_key, variant, source in PYMC_PRIOR_CELLS:      # a cell whose verification failed: its baseline on all ten datasets
        if source == 'frozen' and _pymc_baseline_source(study, cell_key, source) == 'refit':
            if not _run_cell('pymc_default', cell_key, variant, {}, log):
                return
    log(f'D44 fits complete: {sum(hours(study).values()):.2f} h of the {CAP_H:.0f} h cap')


def run_all(log=print) -> None:
    """Everything of D38 and D39 in their order; resumable (a stored fit is not run again)."""
    study = load()
    check = run_prior_check(log)
    if check is None:
        return
    if not check['passed']:
        log('STOPPED: the override does not reproduce the default prior\'s parameters (D38, verification 1)')
        return
    if not run_prior_setting(BASELINE, log):
        return
    if not verify_baseline(log)['passed']:
        log('NOTE: the baseline does not reproduce the frozen fits (D38, verification 2): the prior variants will not run')
    if not run_prior_predictive(log) or not run_seeds(log) or not run_prior_variants(log):
        return
    used = sum(hours(study).values())
    log(f'revision fits complete: {used:.2f} h of the {CAP_H:.0f} h cap')


def status(log=print) -> None:
    study = load()
    h = hours(study)
    for name, v in h.items():
        n = len(list((tree_dir(study, name) / 'fits').glob('**/*.json')))
        log(f'{name:18s} {v:6.2f} h  {n:4d} stored results')
    log(f'{"total":18s} {sum(h.values()):6.2f} h of the {CAP_H:.0f} h cap (D37)')
