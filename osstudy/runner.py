"""Run one fit under the study's execution rules (protocol section 7).

One fit at a time, each in a fresh process of its platform's environment. The complete iteration is
timed from before the process is launched until it has exited with its output on disk: imports,
compilation, fitting or search, prediction, attribution and diagnostics are all inside.

While the process runs, a monitor checks, once a second (SAMPLE_S):
  * the resident memory of the whole process tree (the adapter, R, Robyn's workers); above
    execution.memory_stop_gib the process group is killed and the attempt recorded as 'memory';
  * the deadline, execution.timeout_min, on the monotonic clock; past it the group is killed, and a
    process that finishes after it is treated the same ('timeout': a censored duration);
  * sleep: macOS's monotonic clock stops while the machine sleeps and the wall clock does not, so
    a gap between the two is time asleep. A fit that straddles a sleep is not a measurement of
    anything: the group is killed as soon as the gap is seen (or the gap is found at the end),
    the attempt is recorded as 'void_sleep' and attempted again; this is not a retry of a failure;
and every five seconds:
  * the system's memory pressure level (kern.memorystatus_vm_pressure_level); at warn or critical
    for execution.pressure_stop_s in a row the group is killed ('memory_pressure'), so that stop
    has five-second granularity (decisions.md D13);
  * the 1-minute load average (recorded as its mean and maximum), the evidence of a concurrent
    workload that starts during a fit. `wait_for_quiet` keeps a fit from starting beside one.

An exception in the runner, the operator's interrupt included, kills the process group (the engine
runs in its own session and would otherwise outlive the runner), records the attempt as
'interrupted' with its machine time, and is re-raised. `cpu_s` and `cpu_cores_used` come from
RUSAGE_CHILDREN, which counts only descendants their parent reaped: for a killed group (timeout,
memory, sleep, interruption) the workers that died unreaped are missing from them, so those
fields are informational for failed attempts.

A failed attempt is not retried on unchanged settings. Every attempt has an immutable id and a
line in attempts.jsonl; its machine time goes to the ledger, and no fit starts unless its full
deadline still fits in the remaining allowance.
"""
from __future__ import annotations

import json
import os
import platform
import resource
import signal
import subprocess
import time
import uuid

import psutil

from . import results
from .config import ENVS, ROOT, Fit, Study, child_env, load

SLEEP_TOLERANCE_S = 5.0
SAMPLE_S = 1.0
QUIET_CPU_PCT = 20.0        # system-wide CPU use (between fits: other workloads only) below which a fit may start
QUIET_HOLD_S = 60.0         # ... and it must stay below for this long,
QUIET_HOLD_AFTER_BUSY_S = 180.0   # or this long once other work has been seen: it may come in short bursts
QUIET_RECHECK_S = 60.0
ENGINE_ENV = {'meridian': 'meridian', 'pymc': 'pymc', 'robyn': 'driver'}


def _tree_rss(proc: psutil.Process) -> int:
    total = 0
    try:
        procs = [proc] + proc.children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return 0
    for p in procs:
        try:
            total += p.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            pass
    return total


def _pressure_level() -> int | None:
    """1 normal, 2 warn, 4 critical (macOS); None where the sysctl does not exist."""
    try:
        out = subprocess.run(['sysctl', '-n', 'kern.memorystatus_vm_pressure_level'], capture_output=True, text=True, timeout=5)
        return int(out.stdout.strip()) if out.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def power_source() -> str:
    try:
        out = subprocess.run(['pmset', '-g', 'batt'], capture_output=True, text=True, timeout=5).stdout
        return 'ac' if "'AC Power'" in out else 'battery' if 'Battery Power' in out else 'unknown'
    except (OSError, subprocess.SubprocessError):
        return 'unknown'


def hardware() -> dict:
    def sysctl(name):
        try:
            return subprocess.run(['sysctl', '-n', name], capture_output=True, text=True, timeout=5).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    return {'cpu': sysctl('machdep.cpu.brand_string'), 'model': sysctl('hw.model'), 'physical_cores': psutil.cpu_count(logical=False),
            'logical_cores': psutil.cpu_count(), 'memory_bytes': psutil.virtual_memory().total, 'os': platform.platform()}


def _kill(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def wait_for_quiet(log=print) -> float:
    """Before a timed fit: wait while another workload keeps the machine busy (protocol section 7: no
    concurrent heavy workloads during measured runs). Nothing of the study runs between fits, so the
    system-wide CPU use, sampled every five seconds, is other work's; it must stay under
    QUIET_CPU_PCT for QUIET_HOLD_S in a row, or QUIET_HOLD_AFTER_BUSY_S once other work has been
    seen, since other work may run as short jobs in a series.
    The wait is not part of any fit's time. Returns the seconds waited."""
    waited, said, hold = 0.0, -1e9, QUIET_HOLD_S
    while True:
        quiet_for, busy = 0.0, 0.0
        while quiet_for < hold:
            busy = psutil.cpu_percent(interval=5.0)
            if busy >= QUIET_CPU_PCT:
                break
            quiet_for += 5.0
        waited += quiet_for
        if quiet_for >= hold:
            if hold > QUIET_HOLD_S:
                log(f'resuming: the machine has been quiet for {hold / 60:.0f} min ({busy:.0f}% CPU) after {waited / 60:.0f} min')
            return waited
        hold = QUIET_HOLD_AFTER_BUSY_S
        if waited - said >= 1800:
            log(f'waiting: other workloads use {busy:.0f}% of the CPU; fits start below {QUIET_CPU_PCT:.0f}%')
            said = waited
        time.sleep(QUIET_RECHECK_S)
        waited += QUIET_RECHECK_S + 5.0


def run_fit(fit: Fit, study: Study | None = None, kind: str = 'fit', note: str | None = None, extra_env: dict | None = None,
            store: bool = True) -> dict:
    """Run one attempt of `fit` and return its result. `kind` is the ledger entry ('fit' for the
    screen and the evaluation, 'development' for adapter and settings development). With
    `store=False` the result is kept with the attempt only and does not become the fit's result
    (development attempts on candidate settings). A fit of a settings variant other than 'base'
    passes the variant's settings to the adapter through OSSTUDY_SET, which the adapter merges into
    its settings and records (under the key `development_overrides`, the mechanism's name); an
    OSSTUDY_SET in `extra_env` is merged over the variant's settings."""
    study = study or load()
    ex = study.execution
    attempt_id = uuid.uuid4().hex
    adir = results.attempt_dir(study, attempt_id)
    adir.mkdir(parents=True, exist_ok=True)
    output = adir / 'engine_output.json'
    python = str(ENVS[ENGINE_ENV[fit.cell.platform]])
    cmd = [python, '-m', f'osstudy.engines.{fit.cell.platform}', fit.cell.configuration, fit.dataset.key, str(output)]
    variant = study.variant_settings(fit.cell.platform, fit.variant)
    chains = study.engine_settings(fit.cell.platform).get('chains')
    extra_env = dict(extra_env or {})
    overrides = {**variant, **json.loads(extra_env.pop('OSSTUDY_SET', '{}'))}      # a caller's overrides on top of the variant's (D39)
    env = child_env(OSSTUDY_CONFIG=study.path, **({'OSSTUDY_CHAINS': chains} if chains is not None else {}),   # else the adapter's own default
                    **({'OSSTUDY_SET': json.dumps(overrides)} if overrides else {}), **extra_env)
    deadline = float(ex['timeout_min']) * 60.0
    mem_limit = float(ex['memory_stop_gib']) * 2 ** 30
    power = power_source()
    prov = results.provenance(study, fit)
    started_at = results.now()
    usage0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    wall0, mono0 = time.time(), time.monotonic()            # timing begins before the process starts
    proc, interrupted = None, None
    peak, samples, status, error, loads = 0, [], None, None, []
    try:
        with open(adir / 'log.txt', 'w') as log:
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            ps = psutil.Process(proc.pid)
            pressure_since, last_pressure = None, 0.0
            while True:
                remaining = deadline - (time.monotonic() - mono0)
                try:
                    proc.wait(timeout=max(min(SAMPLE_S, remaining), 0.01))      # never waits past the deadline
                    _kill(proc)                                                 # stragglers: workers of an exited adapter
                    if time.monotonic() - mono0 > deadline:                     # finished, but after the deadline
                        status, error = 'timeout', (f'no result within {ex["timeout_min"]} min; the process finished '
                                                    f'{time.monotonic() - mono0 - deadline:.1f} s after the deadline (censored)')
                    break
                except subprocess.TimeoutExpired:
                    pass
                elapsed = time.monotonic() - mono0
                if (time.time() - wall0) - elapsed > SLEEP_TOLERANCE_S:          # the machine slept: not a measurement, stop now
                    _kill(proc)
                    break
                rss = _tree_rss(ps)
                peak = max(peak, rss)
                samples.append((round(elapsed, 1), rss))
                if rss > mem_limit:
                    _kill(proc)
                    status, error = 'memory', f'process-tree memory {rss / 2 ** 30:.1f} GiB above the {ex["memory_stop_gib"]} GiB limit; the process group was killed'
                    break
                if elapsed - last_pressure >= 5.0:
                    last_pressure = elapsed
                    loads.append(os.getloadavg()[0])
                    level = _pressure_level()
                    if level is not None and level >= 2:
                        pressure_since = elapsed if pressure_since is None else pressure_since
                        if elapsed - pressure_since >= float(ex['pressure_stop_s']):
                            _kill(proc)
                            status, error = 'memory_pressure', (f'system memory pressure level {level} sustained for '
                                                                f'{ex["pressure_stop_s"]} s; the process group was killed')
                            break
                    else:
                        pressure_since = None
                if elapsed > deadline:
                    _kill(proc)
                    status, error = 'timeout', (f'no result after {ex["timeout_min"]} min; the process group was killed '
                                                f'(censored: the fit needs at least this long)')
                    break
    except BaseException as exc:                                     # KeyboardInterrupt included: the engine must not outlive the runner
        interrupted = exc
        if proc is not None:                                         # the whole group: workers can outlive an exited adapter
            _kill(proc)
        status, error = 'interrupted', f'the runner was interrupted ({type(exc).__name__}); the process group was killed'
        store = False                                                # not a measurement: never the fit's result
    wall, mono = time.time() - wall0, time.monotonic() - mono0   # ... and ends after the output is persisted
    usage1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_s = (usage1.ru_utime + usage1.ru_stime) - (usage0.ru_utime + usage0.ru_stime)
    slept = max(wall - mono, 0.0)

    engine = None
    if status is None:
        try:
            engine = json.loads(output.read_text())
        except (OSError, json.JSONDecodeError):
            engine = None
        if engine is None:
            status, error = 'adapter_error', f'{python} exited {proc.returncode} without writing an output'
        elif not isinstance(engine, dict):
            status, error, engine = 'adapter_error', f'the adapter wrote a JSON {type(engine).__name__}, not an object', None
        elif engine.get('status') != 'ok':
            status, error = 'adapter_error', engine.get('error') or f'adapter status {engine.get("status")!r}'
        else:
            status = 'ok'
    if slept > SLEEP_TOLERANCE_S:
        error = f'the machine slept {slept:.0f} s during the attempt ({status}{": " + error if error else ""}); not a measurement'
        status = 'void_sleep'
    result = {
        'schema': 1,
        'run': {'fit': fit.key, 'cell': fit.cell.key, 'dataset': fit.dataset.key, 'stage': fit.dataset.stage,
                'settings_variant': fit.variant, 'attempt_id': attempt_id, 'started_at': started_at, 'status': status, 'error': error,
                'runtime_s': round(wall, 2), 'runtime_monotonic_s': round(mono, 2), 'slept_s': round(slept, 2),
                'peak_rss_gib': round(peak / 2 ** 30, 3), 'cpu_s': round(cpu_s, 1),
                'cpu_cores_used': round(cpu_s / mono, 2) if mono > 0 else None,
                'exit_code': proc.returncode if proc is not None else None, 'power': power, 'kind': kind, 'note': note, 'hardware': hardware(),
                'loadavg_1m_mean': round(sum(loads) / len(loads), 2) if loads else None, 'loadavg_1m_max': round(max(loads), 2) if loads else None},
        'provenance': prov,
        'engine': engine,
    }
    results.write_json(adir / 'result.json', result)
    results.write_json(adir / 'memory_samples.json', {'interval_s': SAMPLE_S, 'elapsed_s_rss_bytes': samples})
    v, why = results.verdict(study, result)
    results.append_jsonl(study.results_dir / 'attempts.jsonl', {
        'attempt_id': attempt_id, 'fit': fit.key, 'cell': fit.cell.key, 'dataset': fit.dataset.key, 'stage': fit.dataset.stage,
        'settings_variant': fit.variant, 'kind': kind, 'note': note, 'started_at': started_at, 'status': status, 'verdict': v, 'why': why, 'runtime_s': round(wall, 2),
        'peak_rss_gib': round(peak / 2 ** 30, 3), 'stored': store, **prov})
    results.ledger_add(study, kind, mono, stage=fit.dataset.stage, attempt_id=attempt_id, fit=fit.key)
    if store:
        results.write_json(results.fit_path(study, fit), result)
    if interrupted is not None:
        raise interrupted
    return result
