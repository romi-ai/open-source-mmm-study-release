"""Results of the study: one file per fit, every attempt kept, a ledger of machine time.

    results/<version>/fits/<stage>/<family>/<profile>/<platform>__<mode>[__<variant>]/<dataset>.json
        the result of the fit's latest attempt (written atomically); a settings variant other than
        'base' (the repaired configuration, osstudy/screen.py) has its own directory:
          run         fit, cell, dataset, stage, settings_variant, attempt_id, started_at, status, error,
                      runtime_s (the complete iteration: from before the adapter process is launched
                      to after it has exited with its output persisted), runtime_monotonic_s, slept_s,
                      peak_rss_gib (process tree), cpu_s (process tree), cpu_cores_used, power, hardware
          provenance  study commit and dirty flag, config hash, observed-bundle hash, adapter hash
          engine      the adapter's output (osstudy/engines/_common.py)
    results/<version>/attempts/<attempt_id>/    the adapter's raw output, log and memory samples
    results/<version>/attempts.jsonl            one line per attempt, append-only (immutable ids)
    results/<version>/ledger.jsonl              one line per timed activity (fits, generation, audits,
                                                scoring); the budget of protocol section 7 is read from it

Run statuses:
    ok              the adapter completed; acceptance is judged separately (`verdict`)
    timeout         killed at the per-fit deadline (a censored duration, never a 30-minute fit)
    memory          killed above the process-tree memory limit
    memory_pressure killed under sustained system memory pressure
    adapter_error   the adapter failed or left no output
    void_sleep      the machine slept during the attempt: not a measurement; the fit is attempted again

Verdicts for an ok run (`verdict`): accepted, or unconverged with the criteria it missed
(acceptance.bayesian: finite rank-normalised split R-hat <= rhat_max, bulk and tail ESS >= the
minimum, divergent transitions <= divergences_max, over every free parameter and decision
quantity of every component model; missing diagnostics fail), or failed_checks for Robyn
(non-finite outputs or a reconstruction outside tolerance).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .config import ROOT, Fit, Study, load

RUN_FAILURES = ('timeout', 'memory', 'memory_pressure', 'adapter_error', 'void_sleep')


def fit_path(study: Study, fit: Fit) -> Path:
    c = fit.cell
    conf = c.configuration.replace('/', '__') + ('' if fit.variant == 'base' else f'__{fit.variant}')
    return study.results_dir / 'fits' / fit.dataset.stage / c.family / c.profile / conf / f'{fit.dataset.key}.json'


def attempt_dir(study: Study, attempt_id: str) -> Path:
    return study.results_dir / 'attempts' / attempt_id


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=_json))
    os.replace(tmp, path)


def append_jsonl(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a') as f:
        f.write(json.dumps(obj, default=_json) + '\n')
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: Path) -> list:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _json(x):
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def read(study: Study, fit: Fit) -> dict | None:
    p = fit_path(study, fit)
    return json.loads(p.read_text()) if p.exists() else None


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


# ---------------------------------------------------------------- provenance

def _git(*args) -> str | None:
    try:
        out = subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def sha256_files(*paths) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(Path(p).read_bytes())
    return h.hexdigest()


def adapter_hash(platform: str, package: Path | None = None) -> str:
    """The fingerprint of a platform's adapter: its own code, the two modules the adapters share and
    the code that reads the data. `package` points at another copy of those files (the frozen ones
    in frozen_adapters/)."""
    d = package or ROOT / 'osstudy'
    files = [d / 'engines' / f'{platform}.py', d / 'engines' / '_common.py', d / 'engines' / '_diag.py', d / 'bundle.py']
    if platform == 'robyn':
        files.append(d / 'engines' / 'robyn.R')
    return sha256_files(*files)[:16]


def provenance(study: Study, fit: Fit) -> dict:
    from . import bundle
    return {
        'commit': _git('rev-parse', '--short', 'HEAD'),
        'dirty': bool(_git('status', '--porcelain', '--', 'osstudy', str(study.path.relative_to(ROOT)) if study.path.is_relative_to(ROOT) else 'configs')),
        'config_sha256': sha256_files(study.path)[:16],
        'observed_sha256': bundle.observed_sha256(study, fit.dataset, study.view_of(fit.cell.configuration))[:16],
        'adapter_sha256': adapter_hash(fit.cell.platform),
    }


# ---------------------------------------------------------------- acceptance

def _finite(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def verdict(study: Study, result: dict) -> tuple[str, str | None]:
    """('accepted', None), or why not: (run status, error) for a run that did not complete,
    ('unconverged', which criteria) or ('failed_checks', what) for one that did."""
    run = result['run']
    if run['status'] != 'ok':
        return run['status'], run.get('error')
    engine = result.get('engine') or {}
    d = engine.get('diagnostics') or {}
    rows, cells = engine.get('totals') or [], engine.get('cells') or []
    if not rows or not cells or not engine.get('fitted'):
        return 'failed_checks', 'no fitted values or contributions in the output'
    values = ([r.get('contribution') for r in rows] + [c.get('contribution') for c in cells]   # cells: the geographic metrics
              + [r.get('fitted') for r in engine['fitted']])                                    # a missing field fails like a NaN
    if any(_finite(v) is None for v in values):
        return 'failed_checks', 'non-finite fitted values or contributions'
    if d.get('bayesian'):
        rules = study.acceptance['bayesian']
        models = d.get('models') or {'model': d}
        problems = []
        for name, m in models.items():
            rhat, bulk, tail, div = (_finite(m.get(k)) for k in ('rhat_max', 'ess_bulk_min', 'ess_tail_min', 'divergences'))
            if None in (rhat, bulk, tail, div) or not m.get('finite', False):
                problems.append(f'{name}: diagnostics missing or not finite')
                continue
            if rhat > rules['rhat_max']:
                problems.append(f'{name}: R-hat {rhat:.3f} > {rules["rhat_max"]}')
            if bulk < rules['ess_bulk_min']:
                problems.append(f'{name}: bulk ESS {bulk:.0f} < {rules["ess_bulk_min"]}')
            if tail < rules['ess_tail_min']:
                problems.append(f'{name}: tail ESS {tail:.0f} < {rules["ess_tail_min"]}')
            if div > rules['divergences_max']:
                problems.append(f'{name}: {div:.0f} divergent transitions > {rules["divergences_max"]}')
        return ('unconverged', '; '.join(problems)) if problems else ('accepted', None)
    tol = study.acceptance['robyn']['reconstruction_tolerance']
    dev = _finite(d.get('reconstruction_max_dev'))
    if dev is None or dev > tol:
        return 'failed_checks', f'Robyn reconstruction deviation {dev} outside {tol}'
    return 'accepted', None


# ---------------------------------------------------------------- ledger

def ledger_path(study: Study) -> Path:
    return study.results_dir / 'ledger.jsonl'


def ledger_add(study: Study, kind: str, seconds: float, **fields) -> None:
    """Record machine time. kind: 'fit' (stage dev | eval), 'generation', 'audit', 'scoring', 'development'
    (adapter and settings development fits before the screen)."""
    append_jsonl(ledger_path(study), {'kind': kind, 'seconds': round(float(seconds), 2), 'recorded_at': now(), **fields})


def ledger_hours(study: Study) -> dict:
    """Active machine-hours used so far: total, development (every fit before the freeze: adapter and
    settings development and the screen), evaluation fits, non-fitting (generation, audits, scoring)."""
    out = {'total': 0.0, 'development': 0.0, 'evaluation': 0.0, 'non_fitting': 0.0}
    for e in read_jsonl(ledger_path(study)):
        h = e['seconds'] / 3600.0
        out['total'] += h
        if e['kind'] in ('fit', 'development'):
            out['evaluation' if e.get('stage') == 'eval' else 'development'] += h
        else:
            out['non_fitting'] += h
    return out


def budget_allows(study: Study, stage: str) -> tuple[bool, str]:
    """Whether another fit may start: the full per-fit deadline must still fit in the stage's
    allowance and in the total less the non-fitting reserve (never start an unfinishable fit)."""
    ex = study.execution
    used = ledger_hours(study)
    need = ex['timeout_min'] / 60.0
    al = ex['allowance_h']
    fitting_cap = al['total'] - max(al['reserve_non_fitting'], used['non_fitting'])
    fitting_used = used['development'] + used['evaluation']
    if fitting_used + need > fitting_cap:
        return False, (f'budget: {fitting_used:.2f} h of fits used; another fit\'s {need:.2f} h deadline would exceed the '
                       f'{fitting_cap:.1f} h left for fitting within the {al["total"]} h allowance')
    if stage == 'dev' and used['development'] + need > al['development']:
        return False, (f'budget: {used["development"]:.2f} h of the {al["development"]} h development allowance used; '
                       f'another fit\'s {need:.2f} h deadline would exceed it')
    return True, ''
