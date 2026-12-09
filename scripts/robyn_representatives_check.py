"""S7: the spread across Robyn's cluster representatives (docs/oss_laptop_v1/decisions.md D49).
A post hoc analysis, specified before it ran; the frozen results stay the primary results and this
script never writes under the frozen fits.

What runs. Robyn's national model on the reference profile of each generator, the 30 evaluation
datasets, at the frozen settings and seed (osstudy.engines.robyn.settings_for, unchanged: 5 trials of
2,000 iterations, seed 1, 14 cores, no time-series validation, the frozen hyperparameter ranges), one
run per dataset. The R companion scripts/robyn_representatives.R runs the frozen adapter's input,
search and clustering verbatim and rebuilds every cluster representative (top_sol) as the adapter
rebuilds the selected model, with the adapter's three checks; a representative that fails one is
recorded with the check and the deviation and excluded. The frozen adapter (osstudy/engines/robyn.py,
robyn.R) is not edited: this script builds Robyn's input with the adapter's own functions and passes
the companion exactly the adapter's arguments.

Order and machine time (D37, D49). Dataset number is the outer loop (e01 to e10), the three
generators within it, so a stop leaves the families balanced. Every engine run, development attempts
included, is timed from before its process starts to after it exits, as osstudy.runner times a fit,
and recorded in S7's own ledger, results/<version>/sensitivity/s7/ledger.jsonl: one level above the
path the D16 budget check sums and outside the revision tree, so neither changes. The cap is CAP_H
machine-hours; no run starts unless its full deadline (execution.timeout_min) still fits under it. A
refit the cap leaves unrun is reported as budget-limited. A run the machine slept through is void and
attempted again (at most MAX_SLEEP_REATTEMPTS times), as in the sensitivity analyses.

Records, under results/<version>/sensitivity/s7/:
  attempts/<attempt id>/   the companion's raw output, the log and the memory samples of each run
  attempts.jsonl, ledger.jsonl
  refits/<dataset>.json    the latest attempt of each refit: run (status, times, machine), provenance,
                           and the engine output with every representative and its checks
  fits/eval/<family>/reference/robyn__national/<dataset>/<solID>.json
                           one fit record of the frozen format per passing representative (run,
                           provenance, engine), which osstudy.scoring.score_fit scores as the frozen
                           fits were scored
and beside the other sensitivity summaries, results/<version>/sensitivity/:
  s7_robyn_representatives.csv       one row per representative
  s7_robyn_representatives_fits.csv  one row per refit, with the frozen fit's values beside the selected
                                     representative's and the reproduction checks
  s7_robyn_representatives_generators.csv
                                     one row per generator: the median, minimum and maximum of each
                                     per-refit figure, and the counts against their chance values

Usage (driver environment, .venv-oss/bin/python):
  scripts/robyn_representatives_check.py run [--limit N]     the refits in their order; resumable
  scripts/robyn_representatives_check.py dev <dataset> [--quick]
                                                             a development attempt: ledgered, never a result
  scripts/robyn_representatives_check.py summarize           the three summaries
  scripts/robyn_representatives_check.py status
  scripts/robyn_representatives_check.py engine <dataset> <output.json>
                                                             one refit in this process (what `run` launches)
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from osstudy import results  # noqa: E402
from osstudy.config import ENVS, Cell, Dataset, Fit, Study, child_env, load, location  # noqa: E402

CAP_H = 15.0                    # D49: 30 refits at their full 30-minute deadline
MAX_SLEEP_REATTEMPTS = 2
CONFIGURATION = 'robyn/national'
PROFILE = 'reference'
VIEW = 'national-brand'
COMPANION = ROOT / 'scripts' / 'robyn_representatives.R'
LIBRARY = ROOT / 'scripts' / 'robyn_representatives_lib.R'
REPRODUCTION_TOL = 1e-6         # D49: of the mean training KPI

# What is reported (D49), with the paper's names: column -> (name, the direction that is better)
METRICS = {
    'train_contrib_err_media': ('contribution error, % of the true media effect', 'low'),
    'train_media_err_rel': ('media bias, % of the true media effect', None),
    'train_misallocation': ('misallocation, points', 'low'),
    'test_mape': ('test MAPE, %', 'low'),
    'zero_curves': ('zero response curves', 'low'),
    'alloc_gain_predicted_pct': ('model-estimated gain, % of R(1)', None),
    'alloc_gain_realized_pct': ('realized gain, % of R(1)', 'high'),
}
RANKED = {'train_contrib_err_media': 'contrib_err', 'alloc_gain_realized_pct': 'realized_gain'}


# ---------------------------------------------------------------- paths and order

def s7_dir(study: Study) -> Path:
    return location('OSSTUDY_RESULTS') / study.version / 'sensitivity' / 's7'


def summary_dir(study: Study) -> Path:
    return location('OSSTUDY_RESULTS') / study.version / 'sensitivity'


def frozen_dir(study: Study) -> Path:
    return location('OSSTUDY_RESULTS') / study.version


def order(study: Study) -> list:
    """The refits in their fixed order: dataset number outer, the generators within (config order)."""
    n = int(study.raw['stages']['eval'])
    return [Fit(Cell(family, PROFILE, CONFIGURATION), Dataset(family, PROFILE, 'eval', k))
            for k in range(1, n + 1) for family in study.families]


def refit_path(study: Study, dataset: str) -> Path:
    return s7_dir(study) / 'refits' / f'{dataset}.json'


def rep_path(study: Study, fit: Fit, sol_id: str) -> Path:
    c = fit.cell
    return (s7_dir(study) / 'fits' / fit.dataset.stage / c.family / c.profile / c.configuration.replace('/', '__')
            / fit.dataset.key / f'{sol_id}.json')


# ---------------------------------------------------------------- ledger and cap

def ledger_path(study: Study) -> Path:
    return s7_dir(study) / 'ledger.jsonl'


def hours(study: Study) -> float:
    return sum(e['seconds'] for e in results.read_jsonl(ledger_path(study))) / 3600.0


def budget_allows(study: Study) -> tuple[bool, str]:
    """D37's guard under S7's cap: the run's full deadline must still fit."""
    need, used = float(study.execution['timeout_min']) / 60.0, hours(study)
    return used + need <= CAP_H, f'{used:.2f} h used of the S7 cap of {CAP_H:.0f} h; a run needs its full {need:.2f} h deadline'


# ---------------------------------------------------------------- engine: one refit, in the driver environment

def _rep_engine(rep: dict, res: dict, obs, context: list, dropped_context: list, log: str, settings: dict,
                version: str, timing: dict, study: Study) -> dict:
    """One passing representative as an engine output of the frozen format (osstudy.engines.robyn.run,
    national: the single product 'all')."""
    from osstudy.engines import robyn
    from osstudy.engines._common import allocation_response
    product, out = 'all', {}
    fitted, cells, totals = [], [], []
    for w in ('train', 'test'):
        o = rep[w]
        fitted += [{'product': product, 'geography': 'national', 'window': w, 'date': d, 'fitted': float(v)}
                   for d, v in zip(o['dates'], o['fitted'])]
        missing = set(obs.channels) - set(o['contribution']) - set(res['dropped_channels'])
        if missing:
            raise RuntimeError(f'{rep["solID"]}: no {w} contribution for {sorted(missing)}')
        for ch in obs.channels:
            rec = {'product': product, 'channel': ch, 'window': w, 'contribution': float(o['contribution'].get(ch, 0.0)), 'lo': None, 'hi': None}
            totals.append(rec)
            cells.append({**rec, 'geography': 'national'})
    model = {**rep['diagnostics'], 'dropped_channels': res['dropped_channels'], 'context': context,
             'dropped_context': dropped_context, 'engine_log_tail': log[-1500:]}
    out['fitted'], out['cells'], out['totals'] = fitted, cells, totals
    out['diagnostics'] = {'bayesian': False, 'models': {product: model},
                          'reconstruction_max_dev': max(model['reconstruction_max_dev'].values()),
                          'search_s': model['timing_s']['search']}
    grid = settings['allocation_grid']
    responses = [(product, rep['response'], res['dropped_channels'])]
    allocation_response(out, study, grid, lambda clock: robyn._curves(responses, obs.channels, grid))
    out['response']['seconds'] = round(float(model['timing_s']['response']), 3)
    out.update(status='ok', engine_version=version, settings=settings, timing_s=timing)
    return out


def engine(dataset: str, output: str) -> None:
    """One refit: the adapter's input and arguments, the companion instead of robyn.R."""
    from osstudy import bundle
    from osstudy.engines import robyn
    from osstudy.engines._common import recording
    study = load()
    settings = robyn.settings_for(CONFIGURATION)
    with recording(output, robyn.engine_version, settings) as out:
        timer = out['_timer']
        obs = bundle.load_observed(dataset, VIEW)
        if obs.products != ['all']:
            raise ValueError(f'{CONFIGURATION} expects a single-product bundle, found {obs.products}')
        timer.mark('import')
        inp, context, dropped_context = robyn._input(obs, 'all')
        timer.mark('data')
        robyn.SCRIPT = COMPANION            # the adapter's _fit builds the command; only the script differs
        with tempfile.TemporaryDirectory(prefix='robyn_s7_') as tmp:
            res, log = robyn._fit(inp, obs.channels, context, settings, Path(tmp))
        timer.mark('fit')
        version = robyn.engine_version()
        reps = []
        for rep in res['representatives']:
            entry = {k: rep.get(k) for k in ('solID', 'cluster', 'selected', 'nrmse', 'decomp.rssd', 'status', 'failed_check', 'error', 'checks')}
            if rep['status'] == 'ok':
                entry['engine'] = _rep_engine(rep, res, obs, context, dropped_context, log, settings, version, dict(timer.parts), study)
            reps.append(entry)
        timer.mark('predict')
        out['representatives'] = reps
        for k in ('selection', 'shared_checks', 'pareto', 'n_pareto_models', 'n_clusters', 'convergence_messages', 'mean_train_kpi', 'dropped_channels'):
            out[k] = res.get(k)
        out['companion_timing_s'] = res.get('timing_s')
        out['context'], out['dropped_context'] = context, dropped_context
        out['engine_log_tail'] = log[-3000:]


# ---------------------------------------------------------------- running: one monitored process, as osstudy.runner

def _sha(*paths) -> str:
    return results.sha256_files(*paths)[:16]


def provenance(study: Study, fit: Fit) -> dict:
    """As osstudy.results.provenance, with the S7 code's fingerprint and its own dirty flag. The
    adapter fingerprint is the current one: robyn.py, robyn.R and _common.py equal the frozen files,
    and the differences in _diag.py and bundle.py (the Bayesian diagnostics, the writing of bundles)
    are not on Robyn's path (frozen_adapters/README.md)."""
    prov = results.provenance(study, fit)
    script = Path(__file__).resolve()
    prov['s7_code_sha256'] = _sha(script, COMPANION, LIBRARY)
    prov['s7_dirty'] = bool(results._git('status', '--porcelain', '--', *(str(p.relative_to(ROOT)) for p in (script, COMPANION, LIBRARY))))
    return prov


def run_process(study: Study, fit: Fit, kind: str, quick: bool, log=print) -> dict:
    """One attempt of the refit `fit`, monitored and timed as osstudy.runner.run_fit monitors and times
    a fit (deadline, process-tree memory, memory pressure, sleep), recorded in S7's attempts and ledger.
    Returns the result: run, provenance, engine (the refit's output)."""
    from osstudy import runner
    import psutil
    ex = study.execution
    attempt_id = uuid.uuid4().hex
    adir = s7_dir(study) / 'attempts' / attempt_id
    adir.mkdir(parents=True, exist_ok=True)
    output = adir / 'engine_output.json'
    cmd = [str(ENVS['driver']), str(Path(__file__).resolve()), 'engine', fit.dataset.key, str(output)]
    extra = {'OSSTUDY_QUICK': '1'} if quick else {}
    env = child_env(**extra)
    for var in ('OSSTUDY_SET', 'OSSTUDY_CHAINS') + (() if quick else ('OSSTUDY_QUICK',)):
        env.pop(var, None)                 # the frozen settings: no override can reach the adapter's settings
    deadline = float(ex['timeout_min']) * 60.0
    mem_limit = float(ex['memory_stop_gib']) * 2 ** 30
    power = runner.power_source()
    prov = provenance(study, fit)
    started_at = results.now()
    usage0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    wall0, mono0 = time.time(), time.monotonic()
    proc, interrupted = None, None
    peak, samples, status, error, loads = 0, [], None, None, []
    try:
        with open(adir / 'log.txt', 'w') as fh:
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
            ps = psutil.Process(proc.pid)
            pressure_since, last_pressure = None, 0.0
            while True:
                remaining = deadline - (time.monotonic() - mono0)
                try:
                    proc.wait(timeout=max(min(runner.SAMPLE_S, remaining), 0.01))
                    runner._kill(proc)
                    if time.monotonic() - mono0 > deadline:
                        status, error = 'timeout', (f'no result within {ex["timeout_min"]} min; the process finished '
                                                    f'{time.monotonic() - mono0 - deadline:.1f} s after the deadline (censored)')
                    break
                except subprocess.TimeoutExpired:
                    pass
                elapsed = time.monotonic() - mono0
                if (time.time() - wall0) - elapsed > runner.SLEEP_TOLERANCE_S:
                    runner._kill(proc)
                    break
                rss = runner._tree_rss(ps)
                peak = max(peak, rss)
                samples.append((round(elapsed, 1), rss))
                if rss > mem_limit:
                    runner._kill(proc)
                    status, error = 'memory', f'process-tree memory {rss / 2 ** 30:.1f} GiB above the {ex["memory_stop_gib"]} GiB limit; the process group was killed'
                    break
                if elapsed - last_pressure >= 5.0:
                    last_pressure = elapsed
                    loads.append(os.getloadavg()[0])
                    level = runner._pressure_level()
                    if level is not None and level >= 2:
                        pressure_since = elapsed if pressure_since is None else pressure_since
                        if elapsed - pressure_since >= float(ex['pressure_stop_s']):
                            runner._kill(proc)
                            status, error = 'memory_pressure', (f'system memory pressure level {level} sustained for '
                                                                f'{ex["pressure_stop_s"]} s; the process group was killed')
                            break
                    else:
                        pressure_since = None
                if elapsed > deadline:
                    runner._kill(proc)
                    status, error = 'timeout', f'no result after {ex["timeout_min"]} min; the process group was killed (censored)'
                    break
    except BaseException as exc:            # the operator's interrupt included: the engine must not outlive this process
        interrupted = exc
        if proc is not None:
            runner._kill(proc)
        status, error = 'interrupted', f'interrupted ({type(exc).__name__}); the process group was killed'
    wall, mono = time.time() - wall0, time.monotonic() - mono0
    usage1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_s = (usage1.ru_utime + usage1.ru_stime) - (usage0.ru_utime + usage0.ru_stime)
    slept = max(wall - mono, 0.0)
    eng = None
    if status is None:
        try:
            eng = json.loads(output.read_text())
        except (OSError, json.JSONDecodeError):
            eng = None
        if not isinstance(eng, dict):
            status, error, eng = 'adapter_error', f'the engine step exited {proc.returncode} without writing an output', None
        elif eng.get('status') != 'ok':
            status, error = 'adapter_error', eng.get('error') or f'status {eng.get("status")!r}'
        else:
            status = 'ok'
    if slept > runner.SLEEP_TOLERANCE_S:
        error = f'the machine slept {slept:.0f} s during the attempt ({status}{": " + error if error else ""}); not a measurement'
        status = 'void_sleep'
    run = {'fit': fit.key, 'cell': fit.cell.key, 'dataset': fit.dataset.key, 'stage': fit.dataset.stage, 'settings_variant': 'base',
           'analysis': 's7', 'attempt_id': attempt_id, 'started_at': started_at, 'status': status, 'error': error,
           'runtime_s': round(wall, 2), 'runtime_monotonic_s': round(mono, 2), 'slept_s': round(slept, 2),
           'peak_rss_gib': round(peak / 2 ** 30, 3), 'cpu_s': round(cpu_s, 1), 'cpu_cores_used': round(cpu_s / mono, 2) if mono > 0 else None,
           'exit_code': proc.returncode if proc is not None else None, 'power': power, 'kind': kind, 'quick': quick,
           'hardware': runner.hardware(),
           'loadavg_1m_mean': round(sum(loads) / len(loads), 2) if loads else None, 'loadavg_1m_max': round(max(loads), 2) if loads else None}
    result = {'schema': 1, 'run': run, 'provenance': prov, 'engine': eng}
    results.write_json(adir / 'result.json', result)
    results.write_json(adir / 'memory_samples.json', {'interval_s': runner.SAMPLE_S, 'elapsed_s_rss_bytes': samples})
    results.append_jsonl(s7_dir(study) / 'attempts.jsonl', {
        'attempt_id': attempt_id, 'fit': fit.key, 'dataset': fit.dataset.key, 'kind': kind, 'quick': quick, 'started_at': started_at,
        'status': status, 'error': (error or '')[:300] or None, 'runtime_s': round(wall, 2), 'peak_rss_gib': round(peak / 2 ** 30, 3), **prov})
    results.append_jsonl(ledger_path(study), {'kind': kind, 'seconds': round(mono, 2), 'recorded_at': results.now(),
                                              'attempt_id': attempt_id, 'fit': fit.key, 'quick': quick})
    if interrupted is not None:
        raise interrupted
    return result


def store(study: Study, fit: Fit, result: dict) -> int:
    """The refit's result, and a fit record of the frozen format for each passing representative.
    Returns the number of representative records written."""
    results.write_json(refit_path(study, fit.dataset.key), result)
    stale = rep_path(study, fit, 'x').parent
    if stale.exists():                      # a rerun replaces the dataset's records; its earlier attempt stays in attempts/
        shutil.rmtree(stale)
    n = 0
    for rep in (result.get('engine') or {}).get('representatives') or []:
        if rep['status'] != 'ok':
            continue
        run = {**result['run'], 'representative': rep['solID'], 'selected': bool(rep['selected']), 'cluster': rep.get('cluster')}
        results.write_json(rep_path(study, fit, rep['solID']), {'schema': 1, 'run': run, 'provenance': result['provenance'], 'engine': rep['engine']})
        n += 1
    return n


def _attempt(study: Study, fit: Fit, kind: str, quick: bool, log) -> dict | None:
    """One refit with D37's guard and the sleep rule. None: the cap or repeated sleep stopped it."""
    from osstudy import runner
    for _ in range(1 + MAX_SLEEP_REATTEMPTS):
        ok, why = budget_allows(study)
        if not ok:
            log(f'STOPPED: budget: {why}. The remaining refits are budget-limited.')
            return None
        runner.wait_for_quiet(log)
        res = run_process(study, fit, kind, quick, log)
        reps = (res.get('engine') or {}).get('representatives') or []
        log(f'{fit.key}: {res["run"]["status"]} in {res["run"]["runtime_s"] / 60:.2f} min; '
            f'{sum(r["status"] == "ok" for r in reps)} of {len(reps)} representatives pass the rebuild checks'
            + (f' ({str(res["run"]["error"])[:200]})' if res['run']['status'] != 'ok' else '') + f'; S7 ledger {hours(study):.2f} h')
        if res['run']['status'] != 'void_sleep':
            return res
    log(f'STOPPED: {fit.key} voided by sleep {1 + MAX_SLEEP_REATTEMPTS} times; not a measurement; rerun to resume')
    return None


def run(limit: int | None = None, log=print) -> None:
    """The refits in their order; a refit with a stored result is not run again."""
    study = load()
    done = 0
    for fit in order(study):
        p = refit_path(study, fit.dataset.key)
        if p.exists() and json.loads(p.read_text())['run']['status'] != 'void_sleep':
            continue
        if limit is not None and done >= limit:
            log(f'stopped after {done} refit(s) (--limit)')
            return
        res = _attempt(study, fit, 's7', False, log)
        if res is None:
            return
        n = store(study, fit, res)
        log(f'{fit.key}: stored with {n} representative records')
        done += 1
    log(f'S7 refits complete: {hours(study):.2f} h of the {CAP_H:.0f} h cap')


def dev(dataset: str, quick: bool, log=print) -> None:
    """A development attempt of the companion: ledgered under the cap, stored with the attempt only."""
    study = load()
    fit = Fit(Cell(Dataset.parse(dataset).family, PROFILE, CONFIGURATION), Dataset.parse(dataset))
    res = _attempt(study, fit, 'development', quick, log)
    if res is not None:
        log(f'attempt {res["run"]["attempt_id"]}: {s7_dir(study) / "attempts" / res["run"]["attempt_id"]}')


# ---------------------------------------------------------------- analysis

def reproduction(frozen_engine: dict, refit: dict) -> dict:
    """The refit's selected representative against the frozen selected model (D49): engine versions,
    model id, training NRMSE, fitted values and window contributions. `bitwise` when all are equal
    exactly; `within 1e-6` when the id is the same and every fitted value and contribution is within
    REPRODUCTION_TOL of the refit's mean training KPI; otherwise `not reproduced`."""
    out = {'same_versions': frozen_engine.get('engine_version') == refit.get('engine_version')}
    fm = frozen_engine['diagnostics']['models']['all']
    out['frozen_model'] = fm['selected_model']
    out['frozen_nrmse'] = fm.get('nrmse')
    sel = (refit.get('selection') or {}).get('selected')
    out['refit_model'] = sel
    # where a difference arose: a frozen model missing from the refit's Pareto models means the search itself
    # differed (Robyn or the environment); present, it means the selection or the rebuild differed
    out['frozen_model_in_pareto'] = out['frozen_model'] in {r.get('solID') for r in refit.get('pareto') or []}
    rep = next((r for r in refit.get('representatives') or [] if r['solID'] == sel), None)
    if rep is None or rep['status'] != 'ok':
        out.update(refit_nrmse=rep.get('nrmse') if rep else None, max_dev_of_mean_kpi=None,
                   reproduction='not reproduced', why='the selected representative is missing or failed its rebuild checks')
        return out
    e = rep['engine']
    out['refit_nrmse'] = e['diagnostics']['models']['all'].get('nrmse')
    same_id = out['frozen_model'] == sel

    def keyed(eng, name, key, value):
        return {tuple(x[k] for k in key): float(x[value]) for x in eng[name]}
    fa, fb = keyed(frozen_engine, 'fitted', ('window', 'date'), 'fitted'), keyed(e, 'fitted', ('window', 'date'), 'fitted')
    ta, tb = keyed(frozen_engine, 'totals', ('window', 'channel'), 'contribution'), keyed(e, 'totals', ('window', 'channel'), 'contribution')
    if fa.keys() != fb.keys() or ta.keys() != tb.keys():
        out.update(max_dev_of_mean_kpi=None, reproduction='not reproduced', why='the weeks or channels differ')
        return out
    scale = float(refit['mean_train_kpi'])
    dev = max(max(abs(fa[k] - fb[k]) for k in fa), max(abs(ta[k] - tb[k]) for k in ta)) / scale
    out['max_dev_of_mean_kpi'] = dev
    exact = same_id and out['frozen_nrmse'] == out['refit_nrmse'] and all(fa[k] == fb[k] for k in fa) and all(ta[k] == tb[k] for k in ta)
    out['reproduction'] = 'bitwise' if exact else 'within 1e-6' if same_id and dev <= REPRODUCTION_TOL else 'not reproduced'
    out['why'] = None if out['reproduction'] != 'not reproduced' else ('a different model was selected' if not same_id else f'deviation {dev:.2e} of the mean KPI')
    return out


def zero_curves(engine_out: dict) -> int | None:
    """Channels whose saved response curve is identically zero (osstudy.sensitivity, S5: the curve's
    largest value <= 0); None when the allocation step did not complete."""
    resp = engine_out.get('response') or {}
    if resp.get('status') != 'ok':
        return None
    return int(sum(1 for c in resp['curves'] if max(c['values']) <= 0))


def rank_of_selected(values: pd.Series, selected: pd.Series, better: str) -> tuple[float, int]:
    """(k, n): the selected representative's rank among the n representatives with a value, 1 the best
    ('low' or 'high' is better), ties sharing the best rank; k is NaN when the selected has no value.
    Under a random choice among n distinct values the expected rank is (n+1)/2."""
    ok = values.notna()
    n = int(ok.sum())
    sel = values[selected.astype(bool) & ok]
    if len(sel) != 1:
        return float('nan'), n
    v = float(sel.iloc[0])
    strictly_better = (values[ok] < v) if better == 'low' else (values[ok] > v)
    return float(1 + int(strictly_better.sum())), n


def distinct_values(values: pd.Series) -> int:
    """The number of distinct values among the representatives that have one. The chance values,
    (n+1)/2 and (n-1)/n, assume all n are distinct; any tie, with the selected representative or
    between two others, breaks that, and this count, against n, shows where it happens."""
    return int(values.dropna().nunique())


def tied_with_selected(values: pd.Series, selected: pd.Series) -> float:
    """The number of other representatives whose value equals the selected one's exactly (NaN when the
    selected has no value): they share its rank, the best of the tied ones."""
    ok = values.notna()
    sel = values[selected.astype(bool) & ok]
    if len(sel) != 1:
        return float('nan')
    return float(int((values[ok & ~selected.astype(bool)] == float(sel.iloc[0])).sum()))


FROZEN_TOL = 1e-9               # points: the selected representative's metrics against the frozen scorecard


def metrics_vs_frozen(row: dict) -> dict:
    """The selected representative's reported metrics against the frozen fit's (D49's reproduction
    check, extended to the scored metrics: the response curves behind the allocation gains are not in
    the fitted values or contributions). The largest absolute difference over the metrics both have,
    and whether every one is within FROZEN_TOL; a metric present on one side only fails."""
    diffs, one_sided = [], []
    for m in METRICS:
        a, b = row.get(f'{m}_selected', np.nan), row.get(f'{m}_frozen', np.nan)
        if pd.notna(a) and pd.notna(b):
            diffs.append(abs(float(a) - float(b)))
        elif pd.notna(a) != pd.notna(b):
            one_sided.append(m)
    worst = max(diffs) if diffs else np.nan
    return {'metrics_max_abs_diff_vs_frozen': worst, 'metrics_one_sided': ','.join(one_sided) or None,
            'metrics_reproduced': bool(diffs) and not one_sided and worst <= FROZEN_TOL}


def per_refit(reps: pd.DataFrame) -> dict:
    """The per-refit figures of D49 from one refit's representatives (rows with `selected`, `status`
    and the METRICS columns; failed rebuilds have status 'failed' and no metrics)."""
    reps = reps.copy()
    for m in METRICS:
        if m not in reps:
            reps[m] = np.nan                 # no representative was scored on it
    ok = reps[reps['status'] == 'ok']
    row = {'n': len(ok), 'failed_rebuilds': int((reps['status'] != 'ok').sum()),
           'selected_passed': bool(ok['selected'].astype(bool).any())}
    for m in METRICS:
        col = ok[m] if m in ok else pd.Series(dtype=float)
        row[f'{m}_min'] = float(col.min()) if col.notna().any() else np.nan
        row[f'{m}_median'] = float(col.median()) if col.notna().any() else np.nan
        row[f'{m}_max'] = float(col.max()) if col.notna().any() else np.nan
        sel = ok[ok['selected'].astype(bool)]
        row[f'{m}_selected'] = float(sel[m].iloc[0]) if len(sel) == 1 and m in sel and pd.notna(sel[m].iloc[0]) else np.nan
    for m, short in RANKED.items():
        k, n = rank_of_selected(ok[m], ok['selected'], METRICS[m][1])
        row[f'rank_{short}'], row[f'rank_{short}_n'] = k, n
        row[f'tied_{short}'] = tied_with_selected(ok[m], ok['selected'])
        row[f'rank_{short}_distinct'] = distinct_values(ok[m])
        row[f'rank_{short}_chance'] = (n + 1) / 2 if n else np.nan
        row[f'some_better_{short}'] = bool(k > 1) if np.isfinite(k) else None
        row[f'some_better_{short}_chance'] = (n - 1) / n if n else np.nan
    best = ok.loc[ok['train_contrib_err_media'].idxmin()] if ok['train_contrib_err_media'].notna().any() else None
    row['lowest_error_solID'] = best['solID'] if best is not None else None
    for m in METRICS:
        row[f'{m}_lowest_error_rep'] = float(best[m]) if best is not None and pd.notna(best[m]) else np.nan
    return row


def per_generator(fits: pd.DataFrame) -> pd.DataFrame:
    """Per generator: the median, minimum and maximum over its refits of each per-refit figure; the
    number of refits in which some representative is better than the selected one, beside the number
    expected under a random choice (the sum over refits of (n-1)/n, from the refits' own counts), on
    contribution error and on realized gain."""
    rows = []
    figures = [c for c in fits.columns if c not in ('family', 'dataset', 'seed_index', 'lowest_error_solID', 'status', 'reproduction', 'why',
                                                    'frozen_model', 'refit_model', 'same_versions', 'selected_passed',
                                                    'metrics_reproduced', 'metrics_one_sided', 'power')
               and not c.startswith('some_better_') and pd.api.types.is_numeric_dtype(fits[c])]
    for family, g in fits.groupby('family', sort=False):
        row = {'family': family, 'refits': len(g), 'completed': int((g['status'] == 'ok').sum())}
        for short in RANKED.values():
            have = g[g[f'some_better_{short}'].notna()]
            row[f'some_better_{short}'] = int(have[f'some_better_{short}'].astype(bool).sum())
            row[f'some_better_{short}_chance'] = float(have[f'some_better_{short}_chance'].sum())
            row[f'some_better_{short}_refits'] = len(have)
        for c in figures:
            row[f'{c}__median'], row[f'{c}__min'], row[f'{c}__max'] = g[c].median(), g[c].min(), g[c].max()
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(log=print) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The summaries of D49 from the stored refits and representative records, scored with the
    study's scorer and allocation; the frozen scorecard's values beside them."""
    from osstudy import scoring
    study = load()
    sc = pd.read_csv(frozen_dir(study) / 'scorecard.csv')
    rep_rows, fit_rows = [], []
    for fit in order(study):
        p = refit_path(study, fit.dataset.key)
        base = {'family': fit.cell.family, 'dataset': fit.dataset.key, 'seed_index': fit.dataset.index}
        if not p.exists():
            fit_rows.append({**base, 'status': 'budget-limited (not run)'})
            continue
        result = json.loads(p.read_text())
        eng = result.get('engine') or {}
        frow = {**base, 'status': result['run']['status'], 'runtime_min': result['run']['runtime_s'] / 60.0,
                'power': result['run']['power'], 'n_clusters': eng.get('n_clusters'), 'n_pareto_models': eng.get('n_pareto_models')}
        if result['run']['status'] != 'ok':
            fit_rows.append(frow)
            continue
        frozen = json.loads((frozen_dir(study) / 'fits' / 'eval' / fit.cell.family / PROFILE / 'robyn__national' / f'{fit.dataset.key}.json').read_text())
        frow.update(reproduction(frozen['engine'], eng))
        rows = []
        for rep in eng['representatives']:
            r = {**base, 'solID': rep['solID'], 'cluster': rep.get('cluster'), 'selected': bool(rep['selected']), 'status': rep['status'],
                 'failed_check': rep.get('failed_check'), 'nrmse_train': rep.get('nrmse'), 'decomp_rssd': rep.get('decomp.rssd'),
                 'check_media_dev': (rep.get('checks') or {}).get('media', {}).get('dev'),
                 'check_prophet_dev': (rep.get('checks') or {}).get('prophet', {}).get('dev'),
                 'check_fit_dev': ((rep.get('checks') or {}).get('reconstruction') or {}).get('fit_dev'),
                 'check_worst_term_dev': ((rep.get('checks') or {}).get('reconstruction') or {}).get('worst_dev')}
            if rep['status'] == 'ok':
                record = json.loads(rep_path(study, fit, rep['solID']).read_text())
                v, why = results.verdict(study, record)
                r['verdict'] = v
                if v == 'accepted':
                    scored = scoring.score_fit(study, fit, record)
                    r.update({m: scored.get(m, np.nan) for m in METRICS if m != 'zero_curves'})
                    r['alloc_status'] = record['engine']['response']['status']
                r['zero_curves'] = zero_curves(record['engine'])
            rows.append(r)
        reps = pd.DataFrame(rows)
        rep_rows += rows
        frow.update(per_refit(reps))
        fz = sc[(sc['cell'] == fit.cell.key) & (sc['dataset'] == fit.dataset.key) & (sc['settings_variant'] == 'base')]
        for m in METRICS:
            if m in fz:
                frow[f'{m}_frozen'] = float(fz[m].iloc[0]) if len(fz) == 1 else np.nan
        frow['zero_curves_frozen'] = zero_curves(frozen['engine'])         # not a scorecard column: from the frozen record
        frow.update(metrics_vs_frozen(frow))
        fit_rows.append(frow)
        log(f'{fit.key}: {frow["reproduction"]} (dev {frow.get("max_dev_of_mean_kpi")}); metrics against the frozen scorecard: '
            f'{"reproduced" if frow["metrics_reproduced"] else "NOT reproduced"} (largest difference {frow["metrics_max_abs_diff_vs_frozen"]:.1e}'
            + (f'; only one side: {frow["metrics_one_sided"]}' if frow['metrics_one_sided'] else '') + f'); n {frow["n"]}, failed {frow["failed_rebuilds"]}; '
            f'contribution error {frow["train_contrib_err_media_min"]:.1f} to {frow["train_contrib_err_media_max"]:.1f}, '
            f'selected {frow["train_contrib_err_media_selected"]:.1f} (rank {frow["rank_contrib_err"]:.0f} of {frow["rank_contrib_err_n"]})')
    reps_df, fits_df = pd.DataFrame(rep_rows), pd.DataFrame(fit_rows)
    out = summary_dir(study)
    out.mkdir(parents=True, exist_ok=True)
    reps_df.to_csv(out / 's7_robyn_representatives.csv', index=False)
    fits_df.to_csv(out / 's7_robyn_representatives_fits.csv', index=False)
    gen = per_generator(fits_df[fits_df['status'] == 'ok']) if (fits_df['status'] == 'ok').any() else pd.DataFrame()
    gen.to_csv(out / 's7_robyn_representatives_generators.csv', index=False)
    log(f'wrote {out / "s7_robyn_representatives.csv"} ({len(reps_df)} rows), {out / "s7_robyn_representatives_fits.csv"} ({len(fits_df)} rows) '
        f'and {out / "s7_robyn_representatives_generators.csv"} ({len(gen)} rows)')
    for _, g in gen.iterrows():
        log(f'{g["family"]}: {g["completed"]} of {g["refits"]} refits; some representative has a lower contribution error than the selected one in '
            f'{g["some_better_contrib_err"]} of {g["some_better_contrib_err_refits"]} (chance {g["some_better_contrib_err_chance"]:.1f}); '
            f'a higher realized gain in {g["some_better_realized_gain"]} of {g["some_better_realized_gain_refits"]} (chance {g["some_better_realized_gain_chance"]:.1f})')
    return reps_df, fits_df, gen


def status(log=print) -> None:
    study = load()
    stored = [f for f in order(study) if refit_path(study, f.dataset.key).exists()]
    log(f'{len(stored)} of {len(order(study))} refits stored; S7 ledger {hours(study):.2f} h of the {CAP_H:.0f} h cap')


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--limit', type=int)
    d = sub.add_parser('dev')
    d.add_argument('dataset')
    d.add_argument('--quick', action='store_true')
    sub.add_parser('summarize')
    sub.add_parser('status')
    e = sub.add_parser('engine')
    e.add_argument('dataset')
    e.add_argument('output')
    a = ap.parse_args(argv)
    log = lambda m: print(f'[{results.now()}] {m}', flush=True)  # noqa: E731
    if a.cmd == 'run':
        run(a.limit, log)
    elif a.cmd == 'dev':
        dev(a.dataset, a.quick, log)
    elif a.cmd == 'summarize':
        summarize(log)
    elif a.cmd == 'status':
        status(log)
    else:
        engine(a.dataset, a.output)


if __name__ == '__main__':
    main()
