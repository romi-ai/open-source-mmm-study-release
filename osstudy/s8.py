"""S8: the rerun of Meridian with the settings suggested in the pre-publication review of its
configuration (docs/oss_laptop_v1/decisions.md D50).

Two suggested settings differ from the study's in every Meridian model: the outcome declared as
revenue with Meridian's contribution prior, and a fit on the training weeks alone with the test
window's response taken from incremental_outcome with new_data. S8 runs them together, once, on
every Meridian cell with evaluation fits in the paper, beside the stored results, which it never
touches. This module launches and verifies the fits; osstudy/s8_summary.py summarises them.

Trees, each results/<version>/sensitivity/s8/<tree>/<version>/ (fits, attempts, ledger), selected
through OSSTUDY_RESULTS:
  dev                    development attempts of the new adapter paths (never a result)
  check_route_frozen     D50, check 2a: short-chain fits at the frozen settings with route_check
  check_route_suggested  D50, check 2b: the same with the suggested outcome type and prior, the
                         test weeks still in the model
  check_end_to_end       D50, check 3: short-chain fits with S8's settings, one per configuration type
  eval                   the 210 fits

Machine time. S8's own cap, CAP_H, over every attempt of every S8 tree; no fit starts unless its
full deadline still fits (D37's guard). The ledgers lie two levels below sensitivity/, so neither
the check of the closed 72-hour allowance (sensitivity/*/<version>/ledger.jsonl) nor the
revision's (revision/*/<version>/ledger.jsonl) sees them.

What a formal fit (a check or an evaluation fit) must be. It runs from a repository whose commit
and status git reports, with no uncommitted change in the code or the configuration, with the
frozen configuration file and the freeze record's settings for every variant at hand, and with
none of the environment variables that change an adapter's settings; quick mode is switched on or
off explicitly for every fit. The code is pinned when the command starts: if a fingerprint
changes while it runs, no further fit is launched. Its record is then verified (that it is the
record of this fit on this dataset's observed data, the code and configuration fingerprints, the
engine version, and every recorded setting against the frozen settings of the cell's variant with
S8's own on top) and stamped: the record carries the fingerprints of the code that launched it,
LAUNCH_FILES included, and whether it passed. A stored record is reused only if its stamp says it passed and
is of the current code, and it passes the settings' verification again: a check is otherwise run
again, an evaluation fit stops the run, since running one again is the owner's decision. So a
change to the launching code is never certified by fits made before it. The checks' record is
marked pending when the checks start and says passed only when all eight have; it carries the
fingerprints of the code that passed them, and the evaluation does not start under other code.
One S8 fitting command runs at a time (a lock).

Order of the evaluation: dataset number as the outer loop, the 21 cells within it (CELLS). The
first pass (e01 of every cell) is checked before the rest run, and that check reads no accuracy.
Every evaluation fit starts on mains power; a fit that ends off it is recorded and its time is not
used.
"""
from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import bundle, results, runner, scoring
from .config import ROOT, Cell, Dataset, Fit, Study, load, location
from .engines._common import allocation_grid

CAP_H = 105.0                   # D50: 210 fits at their full 30-minute deadline (the owner's decision of 2026-11-24)
MAX_SLEEP_REATTEMPTS = 2
KIND = 'sensitivity'
TOLERANCE = 1e-9                # D50: the checks of the new_data route, relative (osstudy/engines/meridian.py S8_TOLERANCE)
FROZEN_CHECK_TOLERANCE = 1e-3   # the frozen response check's own (osstudy/engines/meridian.py JOINT_TOLERANCE)
SETTINGS = {'kpi_type': 'revenue', 'media_prior_type': 'contribution', 'fit_window': 'training'}

# D50: the frozen roster's Meridian cells at their frozen settings variant, in the roster's order ...
ROSTER_CELLS = (('pymclabs/reference/meridian/geo', 'repair'), ('google/reference/meridian/national', 'base'),
                ('meta/reference/meridian/national', 'base'), ('google/media16/meridian/national', 'repair'),
                ('pymclabs/media16/meridian/national', 'repair'), ('pymclabs/media16/meridian/geo', 'repair'),
                ('pymclabs/product/meridian/per_product_geo', 'repair'), ('google/product/meridian/per_product', 'repair'),
                ('pymclabs/geo16/meridian/national', 'repair'), ('google/geo16/meridian/national', 'base'))
# ... and the cells that only the screen under the R-hat < 1.2 standard admitted (D17), in the order of its record
FURTHER_CELLS = (('pymclabs/reference/meridian/national', 'base'), ('google/reference/meridian/geo', 'base'),
                 ('meta/reference/meridian/geo', 'base'), ('google/media16/meridian/geo', 'base'),
                 ('meta/media16/meridian/national', 'base'), ('meta/media16/meridian/geo', 'base'),
                 ('meta/product/meridian/per_product', 'base'), ('pymclabs/product/meridian/per_product', 'base'),
                 ('pymclabs/geo16/meridian/geo', 'base'), ('google/geo16/meridian/geo', 'base'),
                 ('meta/geo16/meridian/national', 'base'))
CELLS = tuple((c, v, 'frozen') for c, v in ROSTER_CELLS) + tuple((c, v, 'practitioner') for c, v in FURTHER_CELLS)

# D50, checks 2 and 3: (configuration type, cell, development dataset); the cells are at base settings in quick mode
ROUTE_CHECKS = (('national', 'google/reference/meridian/national', 'google-reference-d01'),
                ('geo', 'pymclabs/reference/meridian/geo', 'pymclabs-reference-d01'))
END_TO_END_CHECKS = ROUTE_CHECKS + (('per_product', 'google/product/meridian/per_product', 'google-product-d01'),
                                    ('per_product_geo', 'pymclabs/product/meridian/per_product_geo', 'pymclabs-product-d01'))
CHECK_TREES = {'check_route_frozen': {'route_check': True},
               'check_route_suggested': {'kpi_type': 'revenue', 'media_prior_type': 'contribution', 'route_check': True},
               'check_end_to_end': dict(SETTINGS)}

# The suggested convergence rule (D50): the knot values and the weekly time effects need only R-hat < SUGGESTED_RHAT
TIME_VARIABLES = ('knot_values', 'mu_t')
SUGGESTED_RHAT = 1.2

# Environment variables that change an adapter's settings or precision; a formal fit runs with none of them set
SETTING_VARIABLES = ('OSSTUDY_QUICK', 'OSSTUDY_SET', 'OSSTUDY_MERIDIAN_KPI_SCALING', 'OSSTUDY_MERIDIAN_MEDIA_HISTORY',
                     'MERIDIAN_ENABLE_JAX_X64', 'MERIDIAN_BACKEND')
QUICK = {'chains': 2, 'adapt': 100, 'burnin': 50, 'keep': 100, 'quick': True}      # the adapters' short-chain mode
SAMPLER_KEYS = ('backend', 'chains', 'adapt', 'burnin', 'keep', 'seed', 'target_accept', 'max_lag')
# The files that launch a fit and verify its record; with the adapter's files and the configuration they are the code that
# produces a formal record, and every formal record is stamped with their fingerprint ...
LAUNCH_FILES = ('s8.py', 'runner.py', 'results.py', 'config.py')
# ... and those whose work the checks also exercise: the scorer and the allocation it calls. The checks' fingerprint
# (runner_sha256) covers these files and the scoring settings in force, the amendments to the frozen configuration included
CHECK_FILES = LAUNCH_FILES + ('scoring.py', 'allocation.py')
FINGERPRINTS = ('config_sha256', 'adapter_sha256', 'launch_sha256')
PINNED = FINGERPRINTS + ('runner_sha256',)      # what must not change while a formal command runs
NO_HOLDOUT = 'none: the model is fitted on the training weeks alone (decisions.md D50)'

# The frozen results tree, read once at import: `tree` later points OSSTUDY_RESULTS at an S8 tree for
# this process and its children (fit adapters, which never import this module).
FROZEN_RESULTS = location('OSSTUDY_RESULTS')


def frozen_dir(study: Study) -> Path:
    return FROZEN_RESULTS / study.version


def root(study: Study) -> Path:
    return frozen_dir(study) / 'sensitivity' / 's8'


def tree(name: str) -> Study:
    """The study with its results directory switched to an S8 tree (this process and its children)."""
    study = load()
    os.environ['OSSTUDY_RESULTS'] = str(root(study) / name)
    return study


def tree_dir(study: Study, name: str) -> Path:
    return root(study) / name / study.version


def hours(study: Study) -> dict:
    """Machine-hours recorded so far, per S8 tree."""
    return {p.parent.parent.name: sum(e['seconds'] for e in results.read_jsonl(p)) / 3600.0
            for p in sorted(root(study).glob(f'*/{study.version}/ledger.jsonl'))}


def budget_allows(study: Study) -> tuple[bool, str]:
    need, used = study.execution['timeout_min'] / 60.0, sum(hours(study).values())
    return (used + need <= CAP_H), f'{used:.2f} h used of the S8 cap of {CAP_H:.0f} h (every S8 tree; D50)'


def fit_path_at(directory: Path, fit: Fit) -> Path:
    c = fit.cell
    conf = c.configuration.replace('/', '__') + ('' if fit.variant == 'base' else f'__{fit.variant}')
    return directory / 'fits' / fit.dataset.stage / c.family / c.profile / conf / f'{fit.dataset.key}.json'


def read_at(directory: Path, fit: Fit) -> dict | None:
    """A fit's stored result in the results directory `directory` (the frozen one, or a tree's)."""
    p = fit_path_at(directory, fit)
    return json.loads(p.read_text()) if p.exists() else None


def fits(study: Study, passes: int | None = None) -> list:
    """The evaluation fits in their fixed order: dataset number as the outer loop, CELLS within it."""
    n = int(passes or study.raw['stages']['eval'])
    return [Fit(Cell.parse(c), Dataset(Cell.parse(c).family, Cell.parse(c).profile, 'eval', k), v)
            for k in range(1, n + 1) for c, v, _ in CELLS]


def stored_dir(study: Study, fit: Fit) -> Path:
    """Where the stored fit of the study's own settings is: the frozen tree for the roster's cells,
    the tree of the analysis under the R-hat < 1.2 standard for the others."""
    where = {c: w for c, _, w in CELLS}[fit.cell.key]
    return frozen_dir(study) if where == 'frozen' else frozen_dir(study) / 'sensitivity' / 'practitioner' / study.version


def stored(study: Study, fit: Fit) -> dict | None:
    return read_at(stored_dir(study, fit), fit)


@contextmanager
def lock(study: Study):
    """One S8 fitting command at a time: two could both see a fit missing, start it twice and pass
    the cap between them. The lock is released when the process ends, however it ends."""
    path = root(study) / 'lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError(f'another S8 fitting command is running (lock: {path})') from None
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


# ---------------------------------------------------------------- the code and the settings of a formal fit

def frozen_record(study: Study) -> dict | None:
    p = frozen_dir(study) / 'freeze.json'
    return json.loads(p.read_text()) if p.exists() else None


def frozen_settings(study: Study, configuration: str, variant: str) -> tuple[dict | None, str | None]:
    """The settings and the engine version the freeze record holds for a configuration's variant, or
    (None, None) where it holds none: a verification that needs them then fails; it is never skipped."""
    fz = ((frozen_record(study) or {}).get('configurations') or {}).get(configuration) or {}
    settings = fz.get('settings') if variant == 'base' else fz.get(variant)
    return (settings, fz.get('engine_version')) if settings and fz.get('engine_version') else (None, None)


def formal_variants() -> list:
    """Every (configuration, variant) a formal fit runs: the evaluation's cells, and the checks' at base settings."""
    return sorted({(Cell.parse(c).configuration, v) for c, v, _ in CELLS} | {(Cell.parse(c).configuration, 'base') for _, c, _ in END_TO_END_CHECKS})


def git_state() -> dict:
    """The commit and whether the code or the configuration (the amendments file included) has an
    uncommitted change, as git reports them. A query that fails is not a clean answer: the
    repository then counts as changed, and `git_ok` is False."""
    def git(*args):
        try:
            out = subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None
    commit, status = git('rev-parse', '--short', 'HEAD'), git('status', '--porcelain', '--', 'osstudy', 'configs')
    return {'commit': commit or None, 'dirty': status is None or bool(status), 'git_ok': bool(commit) and status is not None}


def scoring_settings(study: Study) -> dict:
    """The scoring settings in force that the configuration's fingerprint does not cover: the
    amendments made after the freeze and the allocation settings with them applied."""
    return {'amendments': study.amendments, 'allocation': study.scoring_allocation}


def code_state(study: Study) -> dict:
    """The code a formal fit runs under: the commit and whether anything is uncommitted (git_state),
    and the fingerprints of the configuration, the adapter, the files that launch and verify a fit
    (LAUNCH_FILES), and what the checks exercise: CHECK_FILES with the scoring settings in force."""
    def sha(files, extra=b''):
        h = hashlib.sha256()
        for f in files:
            h.update((ROOT / 'osstudy' / f).read_bytes())
        h.update(extra)
        return h.hexdigest()[:16]
    return {**git_state(), 'config_sha256': results.sha256_files(study.path)[:16], 'adapter_sha256': results.adapter_hash('meridian'),
            'launch_sha256': sha(LAUNCH_FILES),
            'runner_sha256': sha(CHECK_FILES, json.dumps(scoring_settings(study), sort_keys=True, default=str).encode())}


def environment_problems(study: Study, state: dict | None = None) -> list:
    """What in the environment or the repository stands in the way of a formal fit; empty when nothing
    does. `state` is the command's snapshot of the code (code_state); it is read here only if none is given."""
    problems = [f'{v} is set in the environment' for v in SETTING_VARIABLES if os.environ.get(v) is not None]
    state = state or code_state(study)
    if not state.get('git_ok'):
        problems.append('git did not report the commit and the status of the repository: a formal fit needs both')
    elif state['dirty']:
        problems.append('uncommitted changes in osstudy/ or configs/: a formal fit runs from a clean commit')
    frozen = frozen_record(study)
    if frozen is None:
        problems.append('no freeze record (freeze.json): the settings of a formal fit are verified against it')
        return problems
    if frozen.get('config_sha256') != results.sha256_files(study.path):
        problems.append('the configuration file is not the frozen one')
    missing = [f'{c} ({v})' for c, v in formal_variants() if frozen_settings(study, c, v)[0] is None]
    if missing:
        problems.append(f"the freeze record holds no settings or engine version for {', '.join(missing)}")
    return problems


def code_changes(state: dict, pinned: dict) -> list:
    """How the code `state` differs from the code a formal command pinned when it started; empty when it does not."""
    problems = [f'{k} is now {state.get(k)}, the command started under {pinned.get(k)}' for k in PINNED if state.get(k) != pinned.get(k)]
    if not state.get('git_ok'):
        problems.append('git no longer reports the commit and the status of the repository')
    elif state.get('dirty'):
        problems.append('the code or the configuration now has an uncommitted change')
    return problems


def current_observed(study: Study, fit: Fit) -> str:
    """The fingerprint of the observed data of the fit's dataset as it is on disk now, as a record carries it."""
    return bundle.observed_sha256(study, fit.dataset, study.view_of(fit.cell.configuration))[:16]


def observed_of(record: dict | None) -> str | None:
    """The fingerprint of the observed data a stored record says it ran on."""
    return ((record or {}).get('provenance') or {}).get('observed_sha256')


def expected_observed(study: Study, fit: Fit, formal: str) -> str | None:
    """The fingerprint of the observed data a formal fit's record must carry: for an evaluation fit
    that of its stored counterpart, the fit it is paired with; for a check that of the data on disk."""
    return observed_of(stored(study, fit)) if formal == 'evaluation' else current_observed(study, fit)


def endpoint_keys(study: Study, products) -> set:
    """The labels a response check must carry: for every product, the first and the last multiplier of
    the allocation grid, as the adapter writes them."""
    grid = allocation_grid(study)
    return {f'{p} m={m}' for p in products for m in (grid[0], grid[-1])}


def identity_problems(study: Study, fit: Fit, res: dict, formal: str) -> list:
    """Whether a record is the record of this fit, on this dataset's observed data; empty when it is.
    A record of another dataset in this fit's place would otherwise be paired with the wrong stored fit."""
    run, prov = res['run'], res.get('provenance') or {}
    problems = [f'the record\'s {k} is {run.get(k)!r}, not {v!r}'
                for k, v in (('fit', fit.key), ('cell', fit.cell.key), ('dataset', fit.dataset.key), ('stage', fit.dataset.stage),
                             ('settings_variant', fit.variant)) if run.get(k) != v]
    observed = expected_observed(study, fit, formal)
    if not observed:
        problems.append('no fingerprint of the observed data to hold the record to')
    elif prov.get('observed_sha256') != observed:
        problems.append(f"observed data {prov.get('observed_sha256')}, not {observed}")
    return problems


def expected_settings(study: Study, fit: Fit, extra: dict, quick: bool) -> dict:
    """The sampler settings a fit must record: the study's for the cell's variant, in quick mode the
    short chains; and S8's own settings `extra` on top."""
    s = {**study.engine_settings('meridian'), **study.variant_settings('meridian', fit.variant)}
    return {**{k: s[k] for k in SAMPLER_KEYS}, **({k: v for k, v in QUICK.items() if k != 'quick'} if quick else {}), **extra}


def settings_problems(study: Study, fit: Fit, res: dict, extra: dict, quick: bool) -> list:
    """How the settings a completed fit recorded differ from those it must have run with; empty when
    they do not. Beyond the sampler's and S8's own, every setting of the freeze record of the
    configuration's variant must be unchanged, with the engine version, and nothing else may have
    been overridden. A freeze record without that variant is itself a problem."""
    if res['run']['status'] != 'ok':
        return []
    s, problems = (res['engine'] or {}).get('settings') or {}, []
    for k, v in expected_settings(study, fit, extra, quick).items():
        if s.get(k) != v:
            problems.append(f'setting {k} is {s.get(k)!r}, not {v!r}')
    if bool(s.get('quick')) != quick:
        problems.append(f"quick mode is {'on' if s.get('quick') else 'off'}")
    overridden = set(extra) | set(study.variant_settings('meridian', fit.variant))
    if set(s.get('development_overrides') or []) != overridden:
        problems.append(f"overridden settings {sorted(s.get('development_overrides') or [])}, not {sorted(overridden)}")
    for k in ('kpi_scaling', 'media_history', 'prior_predictive', 'media_prior', 'mcse_totals'):
        if s.get(k) is not None:
            problems.append(f'setting {k} is {s.get(k)!r}')
    if extra.get('fit_window') == 'training' and s.get('holdout') != NO_HOLDOUT:
        problems.append(f"setting holdout is {s.get('holdout')!r}")
    was, version = frozen_settings(study, fit.cell.configuration, fit.variant)
    if was is None:
        return problems + [f'the freeze record holds no settings or engine version for {fit.cell.configuration} ({fit.variant})']
    skip = set(SAMPLER_KEYS) | set(extra) | {'development_overrides', 'quick'} | ({'holdout'} if extra.get('fit_window') == 'training' else set())
    for k, v in was.items():
        if k not in skip and s.get(k) != v:
            problems.append(f'setting {k} is {s.get(k)!r}, the frozen record has {v!r}')
    if (res['engine'] or {}).get('engine_version') != version:
        problems.append(f"engine version {(res['engine'] or {}).get('engine_version')!r}, the frozen record has {version!r}")
    return problems


def new_record_problems(study: Study, fit: Fit, res: dict, extra: dict, quick: bool, state: dict, formal: str) -> list:
    """Whether the record a formal fit has just written is the record of that fit, made by the code
    that launched it, `state`, from a clean repository, at the settings it must have; empty when it is."""
    prov = res.get('provenance') or {}
    problems = identity_problems(study, fit, res, formal)
    if prov.get('dirty', True) or state.get('dirty', True) or not state.get('git_ok'):
        problems.append('made with uncommitted changes in the code or the configuration, or without git\'s report on them')
    if not prov.get('commit') or prov.get('commit') != state.get('commit'):
        problems.append(f"commit {prov.get('commit')}, the launching code is at {state.get('commit')}")
    for k in ('config_sha256', 'adapter_sha256'):
        if prov.get(k) != state[k]:
            problems.append(f'{k} {prov.get(k)}, the launching code has {state[k]}')
    return problems + settings_problems(study, fit, res, extra, quick)


def stamp(formal: str, tree_name: str, state: dict, problems: list) -> dict:
    """What S8 writes into a formal record: the code that launched it and whether it passed its verification."""
    return {'formal': formal, 'tree': tree_name, 'stamped_at': results.now(), 'verified': not problems, 'problems': list(problems),
            'code': {'commit': state['commit'], **{k: state[k] for k in FINGERPRINTS}}}


def stored_record_problems(study: Study, fit: Fit, res: dict, extra: dict, quick: bool, formal: str, state: dict | None = None) -> list:
    """Whether a stored formal record may stand under the code `state` (the current code unless
    given); empty when it may. It must be the record of this fit on this dataset's observed data;
    its stamp must say it passed; the code that launched it, the adapter and the configuration must
    be that code's; and it must pass the settings' verification again."""
    state = state or code_state(study)
    mark, prov = res.get('s8') or {}, res.get('provenance') or {}
    if not mark:
        return ['no verification stamp: the code that launched it is not on record']
    problems = identity_problems(study, fit, res, formal)
    if mark.get('verified') is not True:
        problems.append(f"it failed its verification when it was made: {'; '.join(mark.get('problems') or ['no reason recorded'])[:300]}")
    if mark.get('formal') != formal:
        problems.append(f"stamped as {mark.get('formal')!r}, not as {formal!r}")
    for k in FINGERPRINTS:
        if (mark.get('code') or {}).get(k) != state[k]:
            problems.append(f"{k} {(mark.get('code') or {}).get(k)}, the current code has {state[k]}")
    for k in ('commit', 'config_sha256', 'adapter_sha256'):
        if not prov.get(k) or prov.get(k) != (mark.get('code') or {}).get(k):
            problems.append(f"the record's {k} {prov.get(k)} is not its stamp's")
    if prov.get('dirty', True):
        problems.append('made with uncommitted changes in the code or the configuration')
    return problems + settings_problems(study, fit, res, extra, quick)


# ---------------------------------------------------------------- the suggested convergence rule

def suggested_verdict(study: Study, result: dict) -> tuple[str, str | None]:
    """The convergence rule suggested in the review, as D50 fixes it. A completed fit with finite
    outputs is accepted when, in every component model, no transition diverged, the largest R-hat
    over every monitored variable is below SUGGESTED_RHAT, and every monitored variable other than
    TIME_VARIABLES meets the frozen limits (R-hat, bulk and tail ESS). It needs the per-variable
    diagnostics; a record without them is not accepted."""
    v, why = results.verdict(study, result)
    if result['run']['status'] != 'ok' or v == 'failed_checks':
        return v, why
    models = ((result.get('engine') or {}).get('diagnostics') or {}).get('models')
    if not models:
        return 'unconverged', 'no per-model diagnostics'
    rules, problems = study.acceptance['bayesian'], []
    for name, m in models.items():
        per = m.get('per_variable')
        if not per:
            return 'unconverged', f'{name}: no per-variable diagnostics'
        every = [d for d in per.values() if d['n_scalars']]
        strict = [d for var, d in per.items() if var not in TIME_VARIABLES and d['n_scalars']]
        if not m.get('finite', False) or not all(d['finite'] for d in per.values()) or not strict:
            problems.append(f'{name}: diagnostics missing or not finite')
            continue
        worst = max(d['rhat_max'] for d in every)
        rhat, bulk, tail = max(d['rhat_max'] for d in strict), min(d['ess_bulk_min'] for d in strict), min(d['ess_tail_min'] for d in strict)
        div = m.get('divergences')
        if worst >= SUGGESTED_RHAT:
            problems.append(f'{name}: R-hat {worst:.3f} >= {SUGGESTED_RHAT}')
        if rhat > rules['rhat_max']:
            problems.append(f'{name}: R-hat {rhat:.3f} > {rules["rhat_max"]} outside the time parameters')
        if bulk < rules['ess_bulk_min']:
            problems.append(f'{name}: bulk ESS {bulk:.0f} < {rules["ess_bulk_min"]} outside the time parameters')
        if tail < rules['ess_tail_min']:
            problems.append(f'{name}: tail ESS {tail:.0f} < {rules["ess_tail_min"]} outside the time parameters')
        if div is None or div > rules['divergences_max']:
            problems.append(f'{name}: {div} divergent transitions > {rules["divergences_max"]}')
    return ('unconverged', '; '.join(problems)) if problems else ('accepted', None)


# ---------------------------------------------------------------- running

def _fit(name: str, fit: Fit, settings: dict, log, quick: bool = False, store: bool = True, kind: str = KIND, formal: str | None = None,
         pinned: dict | None = None) -> dict | None:
    """One fit in the tree `name` with `settings` merged over its variant's (runner.run_fit), unless
    the tree already holds it. None: the cap, repeated sleep, the power source or a record that
    fails its verification stopped it; the callers stop too.

    `formal` is 'check' or 'evaluation' for a fit whose record counts. A new record is verified
    against the code that launched it and stamped with that code and the verdict
    (new_record_problems, stamp); one that fails stops the run, and stays in the tree with its
    failure on it. A stored record stands only under the code that made it
    (stored_record_problems): a stored check that does not is run again, its first attempt staying
    in the attempts folder and the ledger; a stored evaluation fit that does not stops the run. An
    evaluation fit starts only on mains power.

    `pinned` is the code the formal command started under (code_state), which its preflight held
    against the checks' record. The code is read again before every fit; if it is no longer the
    pinned code, nothing more is launched or reused."""
    study = tree(name)
    state = None
    if formal:
        if pinned is None:
            raise ValueError('a formal fit runs under the code its command pinned')
        state = code_state(study)                                    # the code that launches this fit, read before it starts
        changed = code_changes(state, pinned)
        if changed:
            log(f"STOPPED: {fit.key} not started: the code changed while the command ran ({'; '.join(changed)[:300]})")
            return None
    existing = read_at(study.results_dir, fit) if store else None
    if existing is not None and existing['run']['status'] != 'void_sleep':
        stale = stored_record_problems(study, fit, existing, settings, quick, formal, state) if formal else []
        if not stale:
            return existing
        if formal == 'evaluation':
            log(f"STOPPED: {fit.key}: the stored record does not stand under the current code and settings ({'; '.join(stale)[:300]}). "
                'Running an evaluation fit again is the owner\'s decision (D50).')
            return None
        log(f"{name}: {fit.key}: the stored check does not stand under the current code and settings ({'; '.join(stale)[:200]}); it is run again")
    # quick mode and the two sensitivity switches are set for every fit, so that none is inherited from the shell
    env = {'OSSTUDY_QUICK': '1' if quick else '0', 'OSSTUDY_MERIDIAN_KPI_SCALING': '', 'OSSTUDY_MERIDIAN_MEDIA_HISTORY': '',
           **({'OSSTUDY_SET': json.dumps(settings)} if settings else {})}
    for _ in range(1 + MAX_SLEEP_REATTEMPTS):
        ok, why = budget_allows(study)
        if not ok:
            log(f'STOPPED: budget: {why}. The remaining fits are not run.')
            return None
        runner.wait_for_quiet(log)
        power = runner.power_source() if formal == 'evaluation' else 'ac'      # read before every launch, not once at the start
        if power != 'ac':
            log(f'STOPPED: {fit.key} not started: power source {power}, not mains (D50)')
            return None
        if formal:      # ... and so is the code, since the wait or a voided attempt may have let time pass
            state = code_state(study)
            changed = code_changes(state, pinned)
            if changed:
                log(f"STOPPED: {fit.key} not started: the code changed while the command ran ({'; '.join(changed)[:300]})")
                return None
        res = runner.run_fit(fit, study, kind=kind, extra_env=env, store=store)
        v, why = results.verdict(study, res)
        log(f'{name}: {fit.key}: {v} in {res["run"]["runtime_s"] / 60:.2f} min' + (f' ({str(why)[:140]})' if v != 'accepted' else ''))
        if res['run']['status'] != 'void_sleep':
            if not formal:
                return res
            power = runner.power_source() if formal == 'evaluation' else 'ac'
            if power != 'ac':      # it started on mains and did not end on it: its time is not used
                results.append_jsonl(root(study) / 'off_mains.jsonl', {'attempt_id': res['run']['attempt_id'], 'fit': fit.key, 'at': results.now(),
                                                                       'power_after': power})
                log(f'{fit.key}: the machine was off mains power when the fit ended; its time is not used')
            wrong = new_record_problems(study, fit, res, settings, quick, state, formal)
            res['s8'] = stamp(formal, name, state, wrong)
            results.write_json(fit_path_at(study.results_dir, fit), res)      # the record, now with its stamp; the attempt's copy is the runner's
            if wrong:
                log(f"STOPPED: {fit.key}: the new record fails its verification ({'; '.join(wrong)[:400]})")
                results.write_json(root(study) / 'stopped.json', {'recorded_at': results.now(), 'tree': name, 'fit': fit.key,
                                                                  'attempt_id': res['run']['attempt_id'], 'problems': wrong})
                return None
            return res
    log(f'STOPPED: {fit.key} voided by sleep {1 + MAX_SLEEP_REATTEMPTS} times; not a measurement; rerun to resume')
    return None


def run_dev(cell_key: str, dataset_key: str, variant: str, settings: dict, quick: bool, log=print) -> dict | None:
    """A development attempt of the new adapter paths: ledgered, kept with the attempt only, never a result."""
    study = load()
    with lock(study):
        return _fit('dev', Fit(Cell.parse(cell_key), Dataset.parse(dataset_key), variant), settings, log, quick=quick, store=False, kind='development')


def _check_fit(tree_name: str, cell_key: str, dataset_key: str, log, pinned: dict) -> tuple[Fit, dict | None]:
    fit = Fit(Cell.parse(cell_key), Dataset.parse(dataset_key), 'base')
    return fit, _fit(tree_name, fit, CHECK_TREES[tree_name], log, quick=True, formal='check', pinned=pinned)


def _number_within(dev, limit: float) -> bool:
    """A deviation is a finite number within the limit (NaN is not)."""
    return isinstance(dev, (int, float)) and not isinstance(dev, bool) and bool(np.isfinite(dev)) and dev <= limit


def _route_outcome(study: Study, res: dict) -> dict:
    """What one route-check fit showed (D50, check 2): per product, the largest deviations of the
    response and of the test window's contributions between the two routes. It passes only if the
    fit and its allocation step completed; the comparison covered what D50 specifies, every
    multiplier of the allocation grid through new data of the last max_lag training weeks and the
    test weeks; every value agrees within the tolerance; and the frozen route's own check carries
    exactly the grid's two ends for every product (endpoint_keys), each a finite deviation within
    its tolerance."""
    if res['run']['status'] != 'ok':
        return {'ok': False, 'status': res['run']['status'], 'error': res['run'].get('error')}
    rc = (res['engine'] or {}).get('route_check')
    resp = (res['engine'] or {}).get('response') or {}
    if not rc or not rc.get('products'):
        return {'ok': False, 'status': 'ok', 'error': 'the record holds no route check', 'allocation_status': resp.get('status')}
    products = rc['products']
    parts = [v[k] for v in products.values() for k in ('response', 'contribution')]
    rel = [p['max_elementwise_rel'] for p in parts]
    grid, weeks = len(allocation_grid(study)), int(study.engine_settings('meridian')['max_lag']) + int(study.calendar['test_weeks'])
    covered = all(v.get('multipliers') == grid and v.get('weeks_in_new_data') == weeks and (v.get('channels') or 0) >= 1 for v in products.values())
    frozen = (resp.get('checks') or {}).get('joint_expected_outcome_rel_dev') or {}
    frozen_ok = set(frozen) == endpoint_keys(study, products) and all(_number_within(v, FROZEN_CHECK_TOLERANCE) for v in frozen.values())
    agree = all(p['within'] for p in parts) and all(_number_within(x, TOLERANCE) for x in rel) and not any(p['zero_reference_differs'] for p in parts)
    return {'ok': bool(rc['ok'] and rc['tolerance'] == TOLERANCE and resp.get('status') == 'ok' and covered and frozen_ok and agree),
            'status': 'ok', 'tolerance': rc['tolerance'], 'allocation_status': resp.get('status'), 'covers_the_specified_route': covered,
            'frozen_check_within': frozen_ok, 'frozen_check_rel_dev': frozen,
            'response_max_elementwise_rel': [v['response']['max_elementwise_rel'] for v in products.values()],
            'contribution_max_elementwise_rel': [v['contribution']['max_elementwise_rel'] for v in products.values()],
            'zero_references': sum(p['zero_reference'] for p in parts), 'zero_reference_differs': sum(p['zero_reference_differs'] for p in parts),
            'multipliers': sorted({v.get('multipliers') for v in products.values()}, key=str), 'multipliers_specified': grid,
            'weeks_in_new_data': sorted({v.get('weeks_in_new_data') for v in products.values()}, key=str), 'weeks_specified': weeks}


def _within(dev) -> bool:
    """A check's deviation is a finite number within the tolerance (NaN is not)."""
    return _number_within(dev, TOLERANCE)


def end_to_end_problems(study: Study, fit: Fit, res: dict) -> list:
    """What is wrong with one fit of S8's settings as a record (D50, check 3 and the first pass);
    empty when nothing is. It reads no accuracy: the scorer is run only to see that it accepts the
    record, and rejects a copy that does not say its held-out prediction was not computed."""
    if res['run']['status'] != 'ok':
        return [f"status {res['run']['status']}: {str(res['run'].get('error'))[:200]}"]
    eng, problems = res['engine'], []
    s = eng.get('settings') or {}
    for k, v in SETTINGS.items():
        if s.get(k) != v:
            problems.append(f'setting {k} is {s.get(k)!r}, not {v!r}')
    p = eng.get('precision') or {}
    if not (p.get('jax_enable_x64') is True and p.get('float_dtype') == 'float64' and p.get('MERIDIAN_ENABLE_JAX_X64') is None):
        problems.append(f'precision {p}')
    if (eng.get('heldout_prediction') or {}).get('computed') is not False:
        problems.append('the record does not say that the held-out prediction was not computed')
    if any(r['window'] != 'train' for r in eng.get('fitted') or []):
        problems.append('fitted values outside the training weeks')
    n_train = study.calendar['train_weeks']
    for name, m in ((eng.get('diagnostics') or {}).get('models') or {}).items():
        d, sc = m.get('s8') or {}, m.get('kpi_scaling') or {}
        if (d.get('kpi_type'), d.get('media_prior_type'), d.get('fit_window')) != ('revenue', 'contribution', 'training'):
            problems.append(f'{name}: built as {d}')
        if m.get('n_times') != n_train:
            problems.append(f"{name}: {m.get('n_times')} weeks in the model, not {n_train}")
        if not (sc.get('training_mean') is not None and np.isclose(sc.get('achieved_mean'), sc['training_mean'], rtol=TOLERANCE)
                and np.isclose(sc.get('achieved_sd'), sc['training_sd'], rtol=TOLERANCE)):
            problems.append(f'{name}: KPI scaling {sc}')
        if not _within((d.get('checks') or {}).get('train_removal_rel_dev')):
            problems.append(f"{name}: per-fit check {(d.get('checks') or {}).get('train_removal_rel_dev')}")
    if not (eng.get('diagnostics') or {}).get('models'):
        problems.append('no per-model diagnostics')
    resp = eng.get('response') or {}
    if resp.get('status') != 'ok':
        problems.append(f"allocation step {resp.get('status')}: {str(resp.get('error'))[:200]}")
    else:
        devs = (resp.get('checks') or {}).get('rewritten_media_removal_rel_dev') or {}
        ends = endpoint_keys(study, (eng.get('diagnostics') or {}).get('models') or {})      # exactly the grid's two ends for every component model
        if resp.get('route') != 'new_data (decisions.md D50)' or set(devs) != ends or not all(_within(v) for v in devs.values()):
            problems.append(f'response check {devs}')
        grid = len(allocation_grid(study))
        if not resp.get('curves') or any(len(c.get('values') or []) != grid for c in resp['curves']):
            problems.append(f'the response curves do not hold the {grid} multipliers of the allocation grid')
    try:
        scored = scoring.score_fit(study, fit, res)
        if resp.get('status') == 'ok' and not (scored.get('alloc_products', 0) >= 1 and np.isfinite(scored.get('alloc_regret_pct', np.nan))):
            problems.append('the allocation metrics are not filled')
        if any(k in scored for k in ('test_mape', 'test_nrmse', 'test_geo_mape')):
            problems.append('held-out prediction metrics were computed')
    except Exception as e:      # noqa: BLE001 - reported
        problems.append(f'the scorer rejects the record: {type(e).__name__}: {str(e)[:200]}')
    bare = copy.deepcopy(res)
    bare['engine'].pop('heldout_prediction', None)
    try:
        scoring.score_fit(study, fit, bare)
        problems.append('the scorer accepts a copy that does not say its held-out prediction was not computed')
    except ValueError:
        pass
    return problems


def knot_problems(study: Study, fit: Fit, res: dict) -> list:
    """The knots of each component model against those of the stored fit of the same dataset (D50)."""
    old = stored(study, fit)
    if old is None or old['run']['status'] != 'ok' or res['run']['status'] != 'ok':
        return [] if res['run']['status'] != 'ok' else [f'no completed stored fit of {fit.key} to compare the knots with']
    a, b = res['engine']['diagnostics']['models'], old['engine']['diagnostics']['models']
    return [f"{name}: knots {m.get('knots')} differ from the stored fit's {b.get(name, {}).get('knots')}"
            for name, m in a.items() if m.get('knots') != b.get(name, {}).get('knots')]


def run_checks(log=print) -> dict | None:
    """D50, checks 2 and 3, on development datasets in quick mode, in order; the first that fails
    stops the work, and no later fit is launched. The record, sensitivity/s8/checks.json, is marked
    pending as soon as the checks start, so an earlier pass is no longer in force; it says passed
    only when all eight have, and otherwise where the checks failed or stopped. It carries the
    fingerprints of the code that ran them. None: the environment kept the checks from starting,
    and the record is left as it was."""
    study = load()
    with lock(study):
        pinned = code_state(study)      # one snapshot at entry: the code these checks pass or fail, which must not change while they run
        problems = environment_problems(study, pinned)
        if problems:
            log('NOT STARTED: ' + '; '.join(problems))
            return None
        path = root(study) / 'checks.json'
        record = {'recorded_at': results.now(), 'tolerance': TOLERANCE, 'code': pinned, 'ok': False, 'state': 'pending',
                  'route': {}, 'end_to_end': {}}
        results.write_json(path, record)

        def close(state: str, where: str | None = None) -> dict:
            record.update(state=state, ok=state == 'passed', hours=hours(study), **({'stopped_at': where} if where else {}))
            results.write_json(path, record)
            log(f"checks {'passed' if record['ok'] else state.upper() + ' at ' + str(where) + '; no later check was run'}; record: {path}")
            return record
        plan = [('route', f'{name}/{kind}', name, cell, ds) for name in ('check_route_frozen', 'check_route_suggested') for kind, cell, ds in ROUTE_CHECKS]
        plan += [('end_to_end', kind, 'check_end_to_end', cell, ds) for kind, cell, ds in END_TO_END_CHECKS]
        for part, key, name, cell_key, ds in plan:
            fit, res = _check_fit(name, cell_key, ds, log, pinned)
            if res is None:      # the cap, sleep, changed code, or a record that failed its verification: no verdict, and no pass either
                return close('stopped', f'{part} {key}')
            if part == 'route':
                outcome = _route_outcome(study, res)
            else:
                found = end_to_end_problems(tree(name), fit, res)
                outcome = {'ok': not found, 'problems': found}
            record[part][key] = {'fit': fit.key, 'attempt_id': res['run']['attempt_id'], **outcome}
            log(f"{part} {key}: {'ok' if outcome['ok'] else 'FAILED'} " + json.dumps({a: b for a, b in outcome.items() if a != 'ok'}, default=str)[:300])
            if not outcome['ok']:
                return close('failed', f'{part} {key}')
        changed = code_changes(code_state(study), pinned)            # ... nor may it have changed by the end
        return close('stopped', 'the code changed while the checks ran: ' + '; '.join(changed)[:300]) if changed else close('passed')


def preflight(study: Study, state: dict | None = None) -> list:
    """What stands in the way of the evaluation (D50); empty when nothing does. `state` is the
    command's snapshot of the code, the one the run is then pinned to; it is read here only if
    none is given."""
    now = state or code_state(study)
    problems = environment_problems(study, now)
    p = root(study) / 'checks.json'
    checks = json.loads(p.read_text()) if p.exists() else {}
    if not (checks.get('ok') is True and checks.get('state') == 'passed'):
        problems.append('checks 2 and 3 have not passed (python -m osstudy s8 checks)')
    elif any((checks.get('code') or {}).get(k) != now[k] for k in PINNED):
        problems.append('checks 2 and 3 passed under other code than the current; they are run again first')
    if runner.power_source() != 'ac':
        problems.append(f'power source {runner.power_source()}, not mains')
    missing, other = [], []
    for f in fits(study):      # each stored counterpart is read once: it must exist, and have run on the observed data now on disk
        old = stored(study, f)
        if old is None:
            missing.append(f.key)
        elif not observed_of(old) or observed_of(old) != current_observed(study, f):
            other.append(f.key)
    if missing:
        problems.append(f'{len(missing)} fits have no stored counterpart, e.g. {missing[:3]}')
    if other:
        problems.append(f'the observed data of {len(other)} fits is not what the stored fit ran on, e.g. {other[:3]}')
    return problems


def first_pass_problems(study: Study) -> dict:
    """D50: the first pass, e01 of every cell, checked before the rest run. Per fit, what is wrong
    with the record; accuracy is not read."""
    ev = tree('eval')
    out = {}
    for fit in fits(study, passes=1):
        res = read_at(ev.results_dir, fit)
        out[fit.key] = ['not run'] if res is None else (stored_record_problems(ev, fit, res, SETTINGS, False, 'evaluation')
                                                        + end_to_end_problems(ev, fit, res) + knot_problems(study, fit, res))
    return out


def run_eval(log=print, first_pass_only: bool = False) -> bool:
    """The 210 fits in their fixed order, resumable. The first pass is checked before the rest
    run; if it fails, the run stops with the evidence in sensitivity/s8/first_pass.json."""
    study = load()
    with lock(study):
        pinned = code_state(study)      # one snapshot at entry: the preflight holds it against the checks' record, and every fit runs under it or not at all
        problems = preflight(study, pinned)
        if problems:
            log('NOT STARTED: ' + '; '.join(problems))
            return False
        n_cells = len(CELLS)
        for i, fit in enumerate(fits(study)):
            if i == n_cells:      # the first pass is complete
                fp = first_pass_problems(study)
                ok = not any(fp.values())
                results.write_json(root(study) / 'first_pass.json', {'recorded_at': results.now(), 'ok': ok, 'code': code_state(study), 'fits': fp})
                log(f"first pass: {'ok' if ok else 'FAILED: ' + json.dumps({k: v for k, v in fp.items() if v})[:1500]}")
                if not ok or first_pass_only:
                    return ok
            if _fit('eval', fit, SETTINGS, log, formal='evaluation', pinned=pinned) is None:
                return False
        changed = code_changes(code_state(study), pinned)
        if changed:
            log(f"STOPPED: the code changed while the command ran ({'; '.join(changed)[:300]})")
            return False
        log('S8 evaluation fits complete')
        return True


def status(log=print) -> None:
    study = load()
    h = hours(study)
    log(f'S8 machine time: {sum(h.values()):.2f} h of the {CAP_H:.0f} h cap; per tree: ' + ', '.join(f'{k} {v:.2f}' for k, v in h.items()))
    ev = tree_dir(study, 'eval')
    done = [f for f in fits(study) if read_at(ev, f) is not None]
    log(f'evaluation: {len(done)} of {len(fits(study))} fits stored')
    p = root(study) / 'checks.json'
    log(f"checks.json: {json.loads(p.read_text()).get('state')}" if p.exists() else 'checks.json: not written')
    p = root(study) / 'first_pass.json'
    log(f"first_pass.json: {'ok' if json.loads(p.read_text()).get('ok') else 'FAILED'}" if p.exists() else 'first_pass.json: not written')
    if (root(study) / 'stopped.json').exists():
        log(f"stopped.json: {json.loads((root(study) / 'stopped.json').read_text())}")
    blocked = environment_problems(study)
    log('code: ' + json.dumps(code_state(study)) + ('; a formal fit would not start: ' + '; '.join(blocked) if blocked else ''))
