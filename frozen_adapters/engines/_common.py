"""What every engine adapter shares: the engine-output schema, its timer and its writer.

An adapter runs as a fresh process:  <env python> -m osstudy.engines.<platform> <configuration> <dataset> <output.json>

It reads the observed bundle (osstudy.bundle.load_observed: no truth, no held-out KPI), fits, and
writes one JSON of raw quantities; every metric is computed by osstudy.scoring.

    engine_version   package versions the fit ran with
    settings         the settings as run (the study's engines.<platform>, plus what the adapter fixed)
    fitted           [{product, geography, window, date, fitted}] expected KPI per week at the model's
                     grain, training and test weeks (the test weeks are a forecast conditional on
                     their media and controls)
    cells            [{product, geography, channel, window, contribution, lo, hi}] removal contribution
                     in KPI units summed over the window: expected KPI with the channel's media as
                     observed minus the same with the channel's media at zero in every week
                     (carryover into the window included). Bayesian platforms report the posterior
                     mean and the equal-tailed interval of scoring.interval; Robyn reports its
                     point decomposition and no interval. A national model has geography 'national'.
    totals           the same summed over geographies, per product (intervals from the summed draws)
    response         the allocation response (osstudy/allocation.py, decisions.md D11), computed AFTER
                     every output above and the diagnostics (`allocation_response`): status (ok,
                     failed, skipped_deadline: its own completion status, which never discards the
                     primary outputs), grid (the multipliers m of allocation.model_grid), curves
                     [{product, channel, values}] with values[i] the channel's window-plan response
                     V(grid[i]) = test-window KPI with its test-week media x grid[i] minus the same with
                     it at zero, every earlier week as observed, all geographies, the fitted media
                     scaling held fixed (the posterior mean, or Robyn's point estimate), the adapter's
                     consistency checks, and seconds, the time the step took inside the iteration
    diagnostics      Bayesian: rhat_max, ess_bulk_min, ess_tail_min over every free parameter and
                     every decision quantity (window contribution totals), divergences, tree-depth
                     saturation, per component model under `models`. Robyn: the selected model,
                     its search and reconstruction checks.
    timing_s         where the time went inside the process (imports, data, fit, predict, diagnostics)
    status, error    'ok', or 'failed' with the error and traceback

The runner (osstudy.runner) times the whole process from before its launch to after its exit and
samples its memory; nothing here measures the outcome it is judged on.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import numpy as np

T0 = time.time()     # module import = the adapter process's first lines


class Timer:
    def __init__(self):
        self.parts = {'startup': round(time.time() - T0, 3)}
        self._last = time.time()

    def mark(self, name: str) -> None:
        now = time.time()
        self.parts[name] = round(self.parts.get(name, 0.0) + now - self._last, 3)
        self._last = now


def interval(draws: np.ndarray, level: float, axis=0):
    lo = (1.0 - level) / 2.0
    return np.quantile(draws, lo, axis=axis), np.quantile(draws, 1.0 - lo, axis=axis)


def write_output(path: str | Path, out: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(out, default=_json))
    os.replace(tmp, path)


def _json(x):
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if hasattr(x, 'strftime'):
        return x.strftime('%Y-%m-%d')
    return str(x)


@contextmanager
def recording(output: str | Path, engine_version, settings: dict):
    """Wrap one adapter run: the body fills `out`; on exit status, version, settings and timing are
    added and the file is written. A failure is written as status 'failed' with its error, never
    as zeros, and the process exits 1."""
    out, timer = {}, Timer()
    out['_timer'] = timer
    failed = None
    try:
        yield out
        out['status'] = 'ok'
    except Exception as e:      # noqa: BLE001 - recorded with its traceback
        failed = e
        for k in ('fitted', 'cells', 'totals'):
            out.pop(k, None)
        out.update(status='failed', error=f'{type(e).__name__}: {e}', traceback=traceback.format_exc())
    out.pop('_timer')
    try:
        out['engine_version'] = engine_version() if callable(engine_version) else engine_version
    except Exception as e:      # noqa: BLE001
        out['engine_version'] = f'unavailable ({type(e).__name__}: {e})'
    out['settings'] = settings
    timer.mark('write')
    out['timing_s'] = timer.parts
    write_output(output, out)
    if failed is not None:
        print(out['traceback'], file=sys.stderr)
        sys.exit(1)


def allocation_grid(study) -> list:
    """The multipliers of the allocation response curves: configs allocation.model_grid [lo, hi, step]."""
    lo, hi, step = (float(v) for v in study.raw['allocation']['model_grid'])
    return [round(lo + step * k, 10) for k in range(int(round((hi - lo) / step)) + 1)]


ALLOCATION_MARGIN_S = 60.0       # kept free before the per-fit deadline for writing the output


class AllocationDeadline(Exception):
    pass


class AllocationClock:
    """Lets the allocation step take another sub-step only while this process's elapsed time, plus
    twice the longest sub-step so far, stays ALLOCATION_MARGIN_S inside the per-fit deadline; the
    primary outputs are then written before the runner's deadline can kill the process."""

    def __init__(self, study):
        self.deadline = float(study.execution['timeout_min']) * 60.0 - ALLOCATION_MARGIN_S
        self.longest = 0.0

    def step(self, fn, *args, **kwargs):
        elapsed = time.time() - T0
        if elapsed + 2.0 * self.longest > self.deadline:
            raise AllocationDeadline(f'{elapsed:.0f} s elapsed; the next step could pass the deadline less {ALLOCATION_MARGIN_S:.0f} s')
        t = time.time()
        res = fn(*args, **kwargs)
        self.longest = max(self.longest, time.time() - t)
        return res


def allocation_response(out: dict, study, grid: list, compute) -> None:
    """Run the allocation step `compute(clock) -> {'curves': [...], 'checks': {...}}` after the primary
    outputs are in `out`, and record it under out['response'] with its own status: any error or the
    deadline guard ends the step without touching the primary outputs."""
    t0 = time.time()
    try:
        res = {'status': 'ok', **compute(AllocationClock(study))}
    except AllocationDeadline as e:
        res = {'status': 'skipped_deadline', 'error': str(e)}
    except Exception as e:      # noqa: BLE001 - recorded; the fit's primary outputs stand
        res = {'status': 'failed', 'error': f'{type(e).__name__}: {e}', 'traceback': traceback.format_exc()[-4000:]}
    out['response'] = {**res, 'grid': grid, 'window': 'test', 'seconds': round(time.time() - t0, 3)}


def overrides() -> dict:
    """Engine-setting overrides of a development attempt (OSSTUDY_SET, a JSON object; set by
    `python -m osstudy fit --development --set k=v`). They are part of the recorded settings."""
    raw = os.environ.get('OSSTUDY_SET')
    if not raw:
        return {}
    out = {}
    for k, v in json.loads(raw).items():
        try:
            out[k] = json.loads(v) if isinstance(v, str) else v
        except json.JSONDecodeError:
            out[k] = v
    return {**out, 'development_overrides': sorted(out)}


def parse_args(argv=None):
    argv = list(argv if argv is not None else sys.argv[1:])
    if len(argv) != 3:
        sys.exit('usage: python -m osstudy.engines.<platform> <configuration> <dataset> <output.json>')
    return argv[0], argv[1], argv[2]
