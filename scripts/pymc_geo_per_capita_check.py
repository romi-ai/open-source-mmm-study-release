"""Exploratory test of PyMC-Marketing's geographic model on per-capita data (decisions.md D72).

Every accepted geographic PyMC-Marketing fit of the study exported straight-line response curves.
The study shares the saturation shape across geographies and did not divide the data by
population. This test refits the cell of D44's pooling test, google/reference/pymc/geo at its
frozen settings and seed on all ten evaluation datasets, with one change: each geography's media
and KPI are divided by its population (the adapter's setting per_capita). Shapes stay shared.

Nothing here is a study fit. The fits go to a tree of their own with its own ledger,
results/<study>/exploration/pymc_geo_per_capita/, outside the study's allowance and the
revision's ledger. Since the result entered the paper (D73), the paper's asset builder reads that
tree: the ten fit records, fits.csv, summary.json, the two verification records and the ledger,
which it holds to the 13 runs the record of deviations states.

Run from the study root with the driver environment, in this order:

    .venv-oss/bin/python scripts/pymc_geo_per_capita_check.py dev            one attempt at the adapter's quick settings (not a result)
    .venv-oss/bin/python scripts/pymc_geo_per_capita_check.py verify         the adapter with the setting off repeats a stored output exactly
    .venv-oss/bin/python scripts/pymc_geo_per_capita_check.py run            the ten fits; refuses unless the verification passed
    .venv-oss/bin/python scripts/pymc_geo_per_capita_check.py verify-after   the verification once more, after the fits
    .venv-oss/bin/python scripts/pymc_geo_per_capita_check.py summarize      the statistics of D44's pooling rows for three settings

The verification repeats a run of scripts/pymc_geo_draws_check.py (D66), whose stored output it
needs, and like that run it repeats only on the machine the study ran on with PyTensor's shared
cache as it stands there. It runs twice, before the fits and after them, because the fits add
entries to that cache, and entries added to it have changed the draws of an earlier model before
(D66); each run writes a record of its own. Cap on machine time (D72): 13 runs x the 30-minute
deadline = 6.5 hours. The 13 runs took 17.9 minutes.

Each step runs once. On a tree that holds the test, as the released results do, `dev`, the two
verifications and `run` report what is recorded and start nothing, so the commands above can be
repeated there without adding to the ledger; `summarize` rewrites fits.csv and summary.json from
the stored fits. To run the test anew, point OSSTUDY_RESULTS at a copy of the results without
exploration/pymc_geo_per_capita/. A verification before the fits is refused once a fit is
stored, and one after them until all ten are (D74).
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

NAME = 'pymc_geo_per_capita'
SETTINGS = {'per_capita': True, 'mcse_totals': True}       # mcse_totals as in D44's fits; it changes no draw
VERIFY_RUN = 'geo_released_hash0_a'                         # D66: the released adapter, shared cache, google-reference-e02
RUNS, CAP_H = 13, 6.5                                       # one development attempt, two verifications, ten fits
VERIFICATIONS = {'before': 'verify_option_off_before_the_fits.json', 'after': 'verify_option_off_after_the_fits.json'}
MAX_SLEEP_REATTEMPTS = 2
SETTING_NAMES = ('shared_shape', 'per_cell', 'per_capita')  # frozen; D44; this test
BEND_SUPPORTED, BEND_STRAIGHT, FITS_NEEDED = 0.95, 0.02, 8  # D72: fixed before the fits
RHAT_DISAGREE, FITS_DISAGREE = 1.2, 3


def reading(bends: list, rhats: list, fits: int = 10) -> str:
    """D72's reading of the per-capita fits, fixed before they ran. bends: the median bend of each
    fit that saved curves; rhats: the worst R-hat of each fit. Counts are out of the `fits` planned."""
    bends = [b for b in bends if b is not None and np.isfinite(b)]
    if len(bends) > fits or len(rhats) > fits:
        raise ValueError('more fits than planned')
    if sum(r is None or not np.isfinite(r) or r >= RHAT_DISAGREE for r in rhats) >= FITS_DISAGREE:
        return 'unresolved: chains disagree'
    if sum(b < BEND_SUPPORTED for b in bends) >= FITS_NEEDED:
        return 'supported'
    if sum(abs(b - 1.0) <= BEND_STRAIGHT + 1e-9 for b in bends) >= FITS_NEEDED:      # 0.98 and 1.02 count as within 0.02 of 1
        return 'not supported'
    return 'unresolved'


def _module(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _root(study) -> Path:
    from osstudy import revision
    return revision.frozen_dir(study) / 'exploration' / NAME


def _tree():
    """The study with its results directory switched to this test's tree (this process and its children)."""
    from osstudy.config import load
    study = load()
    root = _root(study)
    os.environ['OSSTUDY_RESULTS'] = str(root)
    if study.results_dir != root / study.version:
        raise RuntimeError(f'the results directory is {study.results_dir}, not the tree of this test')
    return study


def _ledger(study) -> list:
    from osstudy import results
    p = _root(study) / study.version / 'ledger.jsonl'
    return list(results.read_jsonl(p)) if p.exists() else []


def _hours(study) -> float:
    return sum(e['seconds'] for e in _ledger(study)) / 3600.0


def dev_recorded(ledger: list, fit_key: str) -> bool:
    """Whether a development attempt of this fit is on the ledger already (D74: it is not run twice)."""
    return any(e.get('kind') == 'development' and e.get('fit') == fit_key for e in ledger)


def verification_step(when: str, record_exists: bool, fits_stored: int, fits: int = 10) -> str:
    """What a verification may do (D74): 'recorded' if its record exists, which is never written twice;
    'run' before the fits if none is stored, and after them if all are. Anything else stops."""
    if when not in VERIFICATIONS:
        raise ValueError(when)
    if record_exists:
        return 'recorded'
    if when == 'before' and fits_stored:
        raise SystemExit(f'STOPPED: {fits_stored} per-capita fits are stored; a verification before the fits can no longer be made')
    if when == 'after' and fits_stored < fits:
        raise SystemExit(f'STOPPED: {fits_stored} of {fits} per-capita fits are stored; the verification after the fits waits for all of them')
    return 'run'


def _fits_stored(study) -> int:
    from osstudy import revision
    found = (revision.read_at(_root(study) / study.version, fit) for fit in _fits())
    return sum(1 for r in found if r is not None and r['run']['status'] != 'void_sleep')


def _budget(study) -> None:
    used, need = _hours(study), study.execution['timeout_min'] / 60.0
    if used + need > CAP_H:
        raise SystemExit(f'STOPPED: {used:.2f} h used of the cap of {CAP_H:.0f} h; a fit needs {need:.1f} h of room')


def _fits():
    from osstudy import revision
    return revision._eval_fits(*revision.PYMC_GEO_CELL)


def dev() -> None:
    from osstudy import results, runner
    study = _tree()
    fit = _fits()[0]
    if dev_recorded(_ledger(study), fit.key):
        print(f'dev: {fit.key}: a development attempt is on the ledger already; not run again')
        return
    _budget(study)
    res = runner.run_fit(fit, study, kind='development', note='D72: the per_capita path at quick settings',
                         extra_env={'OSSTUDY_SET': json.dumps(SETTINGS), 'OSSTUDY_QUICK': '1'}, store=False)
    d = (res.get('engine') or {}).get('diagnostics') or {}
    resp = (res.get('engine') or {}).get('response') or {}
    print(f"dev: {fit.key}: status {res['run']['status']}, verdict {results.verdict(study, res)[0]}, {res['run']['runtime_s'] / 60:.2f} min")
    print('  checks:', {k: d.get(k) for k in ('check_insample_deviation', 'check_removal_deviation')}, resp.get('status'), resp.get('checks'))
    print('  per_capita recorded:', bool(d.get('per_capita')), '| settings:', {k: res['engine']['settings'].get(k) for k in ('per_capita', 'quick', 'media_params')}
          if 'settings' in (res.get('engine') or {}) else None)
    if res['run']['status'] != 'ok':
        print('  error:', str(res['run'].get('error'))[-1500:])


def verify(when: str = 'before') -> None:
    """The adapter with per_capita off against D66's stored output of the same run: every total and
    cell value has to be equal. Run through D66's own function, so the two runs differ in the
    adapter file alone. `when`: before the ten fits or after them; a record is never written twice."""
    from osstudy import results
    from osstudy.config import load
    study = load()
    target = _root(study) / VERIFICATIONS[when]
    if verification_step(when, target.exists(), _fits_stored(study)) == 'recorded':
        print(f"verification {when} the fits: recorded already (passed: {json.loads(target.read_text())['verification']['passed']}); not run again")
        return
    draws = _module('pymc_geo_draws_check')
    stored = json.loads((study.results_dir / 'sensitivity' / 's6_draws' / f'{VERIFY_RUN}.json').read_text())
    _budget(study)
    target.parent.mkdir(parents=True, exist_ok=True)
    draws.fit(study, VERIFY_RUN, target)
    new = json.loads(target.read_text())
    cmp = draws.compare(stored['engine'], new['engine'])
    same_fitted = stored['engine'].get('fitted') == new['engine'].get('fitted')
    same_curves = (stored['engine'].get('response') or {}).get('curves') == (new['engine'].get('response') or {}).get('curves')
    record = {'when': f'{when} the fits', 'run': VERIFY_RUN, 'dataset': new['check']['dataset'], 'minutes': new['check']['minutes'],
              'adapter_sha256_then': stored['check']['adapter_sha256'], 'adapter_sha256_now': new['check']['adapter_sha256'],
              'comparison': cmp, 'fitted_equal': bool(same_fitted), 'curves_equal': bool(same_curves),
              'passed': bool(cmp['identical'] and same_fitted and same_curves)}
    target.write_text(json.dumps({'verification': record, **new}, indent=1))
    tree = _tree()
    (tree.results_dir).mkdir(parents=True, exist_ok=True)
    results.ledger_add(tree, 'development', new['check']['minutes'] * 60.0, stage='eval', fit=f"verification, per_capita off: {new['check']['dataset']}")
    print(json.dumps(record, indent=1))


def run() -> None:
    from osstudy import results, revision, runner
    study = _tree()
    v = _root(study) / VERIFICATIONS['before']
    if not v.exists() or not json.loads(v.read_text())['verification']['passed']:
        raise SystemExit('STOPPED: the verification has not passed; no per-capita fit starts (D72)')
    for fit in _fits():
        existing = revision.read_at(study.results_dir, fit)
        if existing is not None and existing['run']['status'] != 'void_sleep':
            print(f'{fit.key}: stored')
            continue
        for _ in range(1 + MAX_SLEEP_REATTEMPTS):
            _budget(study)
            runner.wait_for_quiet(print)
            res = runner.run_fit(fit, study, kind='exploration', note='D72: per-capita data', extra_env={'OSSTUDY_SET': json.dumps(SETTINGS)})
            verdict, why = results.verdict(study, res)
            print(f"{fit.key}: {verdict} in {res['run']['runtime_s'] / 60:.2f} min" + (f' ({str(why)[:140]})' if verdict != 'accepted' else ''), flush=True)
            if res['run']['status'] != 'void_sleep':
                break
        else:
            raise SystemExit(f'STOPPED: {fit.key} voided by sleep {1 + MAX_SLEEP_REATTEMPTS} times; rerun to resume')
    print(f'{_hours(study) * 60:.1f} machine-minutes in this tree so far')


def table(study) -> pd.DataFrame:
    """One row per fit and setting, with the columns of D44's table (scripts/revision_report.py)."""
    from osstudy import revision
    rr = _module('revision_report')
    sources = dict(zip(SETTING_NAMES, (revision.frozen_dir(study), revision.tree_dir(study, 'pymc_geo_per_cell'), _root(study) / study.version)))
    rows = []
    for setting, directory in sources.items():
        for fit in _fits():
            res = revision.read_at(directory, fit)
            if res is None or res['run']['status'] == 'void_sleep':
                continue
            rows.append({'setting': setting, **rr._fit_row(study, fit, res), **rr._alloc(study, fit, res), **rr._bends(res)})
    return pd.DataFrame(rows)


def summarize_table(f: pd.DataFrame) -> dict:
    base = f[f['setting'] == SETTING_NAMES[0]].set_index('dataset')
    out = {}
    for setting in SETTING_NAMES:
        g = f[f['setting'] == setting]
        if not len(g):
            continue
        done = g[g['status'] == 'ok']
        paired = done.set_index('dataset').join(base[['train_contrib_err_media', 'estimated_share']], rsuffix='_base', how='inner')
        gain = done['alloc_gain_realized_pct'].dropna() if 'alloc_gain_realized_pct' in done else pd.Series(dtype=float)
        med = lambda col: float(done[col].median()) if col in done and done[col].notna().any() else None
        out[setting] = {
            'fits': int(len(g)), 'completed': int(len(done)), 'accepted': int((g['verdict'] == 'accepted').sum()),
            'bend_median': med('bend_median'), 'bend_by_dataset': {k: (None if pd.isna(v) else round(float(v), 4)) for k, v in done.set_index('dataset')['bend_median'].items()}
            if 'bend_median' in done else {},
            'true_share_median': med('true_share'), 'estimated_share_median': med('estimated_share'),
            'contrib_err_media_median': med('train_contrib_err_media'),
            'paired_with_frozen': int(len(paired)),
            'lower_error_than_frozen': int(((paired['train_contrib_err_media'] - paired['train_contrib_err_media_base']).dropna() < 0).sum()),
            'share_higher_than_frozen': int(((paired['estimated_share'] - paired['estimated_share_base']).dropna() > 0).sum()),
            'plans': int(len(gain)), 'plans_worse_than_existing': int((gain < 0).sum()), 'realized_gain_median': float(gain.median()) if len(gain) else None,
            'achievable_gain_median': med('alloc_gain_true_pct'), 'estimated_gain_median': med('alloc_gain_predicted_pct'),
            'fits_with_divergences': int((g['divergences'].fillna(0) > 0).sum()), 'rhat_max': float(g['rhat_max'].max()),
            'fits_rhat_at_or_above_1.2': int((g['rhat_max'] >= RHAT_DISAGREE).sum()), 'ess_bulk_min': float(g['ess_bulk_min'].min()),
            'runtime_min_total': float(g['runtime_min'].sum())}
    return out


def summarize() -> None:
    from osstudy.config import load
    study = load()
    f = table(study)
    out = _root(study)
    out.mkdir(parents=True, exist_ok=True)
    f.to_csv(out / 'fits.csv', index=False)
    s = summarize_table(f)
    pc = f[f['setting'] == 'per_capita']
    if len(pc):
        s['reading'] = reading([b for b in pc.get('bend_median', pd.Series(dtype=float)).tolist()], pc['rhat_max'].tolist())
    s['machine_minutes_in_tree'] = round(_hours(study) * 60, 2)
    s['verifications_passed'] = {when: (json.loads((out / name).read_text())['verification']['passed'] if (out / name).exists() else None)
                                 for when, name in VERIFICATIONS.items()}
    (out / 'summary.json').write_text(json.dumps(s, indent=1))
    cols = [c for c in ('setting', 'dataset', 'verdict', 'rhat_max', 'divergences', 'bend_median', 'estimated_share', 'true_share',
                        'train_contrib_err_media', 'alloc_gain_realized_pct', 'runtime_min') if c in f.columns]
    print(f[cols].round(3).to_string(index=False))
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk != 'bend_by_dataset'} if isinstance(v, dict) else v) for k, v in s.items()}, indent=1))


if __name__ == '__main__':
    commands = {'dev': dev, 'verify': verify, 'run': run, 'verify-after': lambda: verify('after'), 'summarize': summarize}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        raise SystemExit(__doc__)
    commands[sys.argv[1]]()
