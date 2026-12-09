"""Tests of S8, the rerun of Meridian with the settings suggested in the pre-publication review of its
configuration (docs/oss_laptop_v1/decisions.md D50): the cells and their order, the cap, the lock,
what a formal fit must be (settings, code, power), the stamp on a formal record and when a stored
record stands, the checks and where they stop, the suggested convergence rule, the scorer's
exception for records without a held-out prediction, the checks of a record, the first pass, the
summaries and which records they count, and the adapter's settings. The test of what the adapter
builds runs Meridian without sampling and is marked slow."""
import copy
import json
import subprocess
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from osstudy import allocation, bundle, results, runner, s8, scoring
from osstudy import s8_summary as summary
from osstudy.config import ENVS, ROOT, Cell, Dataset, Fit, child_env, load, location
from osstudy.engines import meridian

from test_study import _engine, _raw, _result

STATE = {'commit': 'abc1234', 'dirty': False, 'git_ok': True, 'config_sha256': 'c' * 16, 'adapter_sha256': 'a' * 16, 'launch_sha256': 'l' * 16,
         'runner_sha256': 'r' * 16}
OBSERVED = 'o' * 16
JOINT = {'all m=0.5': 1e-16, 'all m=1.5': 2e-16}        # the frozen route's own check at the grid's two ends
VERSION = 'google-meridian 2.1.0'
CONFIGURATIONS = ('meridian/national', 'meridian/geo', 'meridian/per_product', 'meridian/per_product_geo')


def _freeze(study, drop=(), **top):
    """A freeze record with the settings and the engine version of every variant a formal fit runs; `drop` removes entries."""
    base = {**study.engine_settings('meridian'), 'interval': 0.9, 'adstock': 'geometric', 'holdout': 'test weeks in ModelSpec.holdout_id'}
    conf = {c: {'engine_version': VERSION, 'settings': {**base, 'configuration': c},
                'repair': {**base, **study.variant_settings('meridian', 'repair'), 'configuration': c, 'development_overrides': ['keep']}}
            for c in CONFIGURATIONS}
    for c, key in drop:
        conf[c].pop(key)
    results.write_json(s8.frozen_dir(study) / 'freeze.json', {'config_sha256': results.sha256_files(study.path), 'configurations': conf, **top})


@pytest.fixture()
def study(tmp_path, monkeypatch):
    for k, d in (('OSSTUDY_DATA', 'data'), ('OSSTUDY_TRUTH', 'truth'), ('OSSTUDY_RESULTS', 'results')):
        monkeypatch.setenv(k, str(tmp_path / d))
    for v in s8.SETTING_VARIABLES:
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(s8, 'FROZEN_RESULTS', tmp_path / 'results')
    monkeypatch.setattr(s8, 'code_state', lambda study: dict(STATE))          # a clean repository, the current code
    monkeypatch.setattr(s8, 'expected_observed', lambda study, fit, formal: OBSERVED)       # the observed data every fit must have run on ...
    monkeypatch.setattr(s8, 'current_observed', lambda study, fit: OBSERVED)                # ... and has on disk
    monkeypatch.setattr(runner, 'wait_for_quiet', lambda *a, **k: 0.0)
    monkeypatch.setattr(runner, 'power_source', lambda: 'ac')
    study = load()
    _freeze(study)
    return study


REAL = location('OSSTUDY_RESULTS') / 'oss_laptop_v1'


def _formal(study, fit, extra=None, quick=False, status='ok', tree='eval', stamped=True, **change):
    """The record of a formal fit as the current code writes and stamps it at the settings it must have.
    `change` alters its recorded settings; `stamped=False` gives the record as the runner hands it over."""
    extra = dict(s8.SETTINGS if extra is None else extra)
    was, _ = s8.frozen_settings(study, fit.cell.configuration, fit.variant)
    settings = {**(was or {}), **s8.expected_settings(study, fit, extra, quick),
                'development_overrides': sorted(set(extra) | set(study.variant_settings('meridian', fit.variant)))}
    if quick:
        settings['quick'] = True
    if extra.get('fit_window') == 'training':
        settings['holdout'] = s8.NO_HOLDOUT
    settings.update(change)
    res = {'run': {'fit': fit.key, 'cell': fit.cell.key, 'dataset': fit.dataset.key, 'stage': fit.dataset.stage, 'status': status, 'error': None,
                   'runtime_s': 60.0, 'attempt_id': f'{abs(hash((fit.key, tree))):032x}'[:32], 'settings_variant': fit.variant, 'power': 'ac'},
           'provenance': {**{k: STATE[k] for k in ('commit', 'dirty', 'config_sha256', 'adapter_sha256')}, 'observed_sha256': OBSERVED},
           'engine': {'settings': settings, 'engine_version': VERSION, 'totals': [{'contribution': 1.0}],
                      'cells': [{'contribution': 1.0}], 'fitted': [{'fitted': 1.0}],
                      'diagnostics': {'bayesian': True, 'rhat_max': 1.0, 'ess_bulk_min': 900, 'ess_tail_min': 900, 'divergences': 0, 'finite': True}}}
    if stamped:
        res['s8'] = s8.stamp('evaluation' if tree == 'eval' else 'check', tree, STATE, [])
    return res


def _engine_stub(monkeypatch, make):
    """Replace the engine: `make(fit, extra_env)` returns the record of each launched fit, as the runner
    hands it over (no stamp). Returns the list of launches."""
    launched = []

    def run_fit(fit, study, kind='fit', extra_env=None, store=True, **kw):
        launched.append((fit.key, dict(extra_env or {}), kind))
        res = make(fit, extra_env or {})
        res.pop('s8', None)
        if store:
            results.write_json(results.fit_path(study, fit), res)
        return res
    monkeypatch.setattr(runner, 'run_fit', run_fit)
    return launched


# ---------------------------------------------------------------- cells, order, stored counterparts

def test_cells_and_order(study):
    keys = [c for c, _, _ in s8.CELLS]
    assert len(keys) == 21 and len(set(keys)) == 21 and all(Cell.parse(k).platform == 'meridian' for k in keys)
    assert [w for _, _, w in s8.CELLS] == ['frozen'] * 10 + ['practitioner'] * 11
    assert all(v == 'base' for _, v in s8.FURTHER_CELLS)
    fits = s8.fits(study)
    assert len(fits) == 210 and len({f.key for f in fits}) == 210
    assert [f.cell.key for f in fits[:21]] == keys and {f.dataset.index for f in fits[:21]} == {1}      # the first pass: e01 of every cell
    assert [f.dataset.index for f in fits[::21]] == list(range(1, 11))                                  # dataset number is the outer loop
    assert all(f.dataset.stage == 'eval' and f.dataset.family == f.cell.family and f.dataset.profile == f.cell.profile for f in fits)
    assert {f.variant for f in fits if f.cell.key == 'pymclabs/reference/meridian/geo'} == {'repair'}
    assert s8.CAP_H == len(fits) * study.execution['timeout_min'] / 60.0                                # D50: every fit at its full deadline
    assert s8.formal_variants() == [(c, v) for c in sorted(CONFIGURATIONS) for v in ('base', 'repair')]  # each configuration at both variants


def test_cells_are_the_stored_evaluations():
    """The roster's Meridian cells in the roster's order and variants; the further cells in the order
    of the screen under the R-hat < 1.2 standard; a stored fit for each of the 210; and the freeze
    record's settings and engine version for every variant a formal fit runs."""
    if not (REAL / 'freeze.json').exists():
        pytest.skip('the freeze record and the stored fits are in the results archive')
    roster = json.loads((REAL / 'freeze.json').read_text())['roster']
    frozen = [(c, roster.get('variants', {}).get(c, 'base')) for c in roster['cells'] if '/meridian/' in c]
    assert list(s8.ROSTER_CELLS) == frozen
    screen = json.loads((REAL / 'sensitivity' / 'practitioner' / 'oss_laptop_v1' / 'screen_practitioner.json').read_text())
    further = [(c, v['variant']) for c, v in screen.items() if '/meridian/' in c and v['decision'] == 'admitted' and c not in roster['cells']]
    assert list(s8.FURTHER_CELLS) == further
    study = load()
    stored = [s8.stored(study, f) for f in s8.fits(study)]
    assert all(r is not None for r in stored) and len(stored) == 210
    for configuration, variant in s8.formal_variants():
        settings, version = s8.frozen_settings(study, configuration, variant)
        assert settings and version.startswith('google-meridian 2.1.0') and settings['keep'] == (2000 if variant == 'repair' else 1000)


# ---------------------------------------------------------------- the cap and the lock

def test_cap_counts_s8_trees_only_and_reserves_a_full_deadline(study, monkeypatch):
    frozen = study.results_dir
    results.append_jsonl(frozen / 'ledger.jsonl', {'kind': 'fit', 'seconds': 60 * 3600})
    results.append_jsonl(frozen / 'sensitivity' / 's1' / study.version / 'ledger.jsonl', {'kind': 'sensitivity', 'seconds': 5 * 3600})
    results.append_jsonl(frozen / 'revision' / 'seed2' / study.version / 'ledger.jsonl', {'kind': 'revision', 'seconds': 9 * 3600})
    assert s8.budget_allows(study)[0] and s8.hours(study) == {}
    results.append_jsonl(s8.tree_dir(study, 'eval') / 'ledger.jsonl', {'kind': 'sensitivity', 'seconds': 104.0 * 3600})
    results.append_jsonl(s8.tree_dir(study, 'dev') / 'ledger.jsonl', {'kind': 'development', 'seconds': 0.5 * 3600})
    assert s8.budget_allows(study)[0]                                                # 104.5 + 0.5 <= 105
    results.append_jsonl(s8.tree_dir(study, 'check_end_to_end') / 'ledger.jsonl', {'kind': 'sensitivity', 'seconds': 36})
    ok, why = s8.budget_allows(study)                                                # 104.51 + 0.5 > 105
    assert not ok and '104.51 h' in why and np.isclose(sum(s8.hours(study).values()), 104.51)
    from osstudy import revision, sensitivity
    monkeypatch.setattr(sensitivity, 'FROZEN_RESULTS', frozen.parent)
    monkeypatch.setattr(revision, 'FROZEN_RESULTS', frozen.parent)
    assert np.isclose(sensitivity._all_hours(study), 65.0)                           # the closed allowance does not see S8 ...
    assert np.isclose(sum(revision.hours(study).values()), 9.0)                      # ... nor does the revision's cap


def test_a_fit_does_not_start_beyond_the_cap(study, monkeypatch):
    monkeypatch.setattr(runner, 'run_fit', lambda *a, **k: pytest.fail('a fit started beyond the cap'))
    results.append_jsonl(s8.tree_dir(study, 'eval') / 'ledger.jsonl', {'kind': 'sensitivity', 'seconds': 104.6 * 3600})
    log = []
    assert s8._fit('eval', s8.fits(study)[0], s8.SETTINGS, log.append, formal='evaluation', pinned=dict(STATE)) is None and 'not run' in log[-1]


def test_one_fitting_command_at_a_time(study, monkeypatch):
    """A second fitting command, while one holds the lock, starts nothing; once the first is done, it may run."""
    monkeypatch.setattr(runner, 'run_fit', lambda *a, **k: pytest.fail('a fit started beside another command'))
    monkeypatch.setattr(s8, 'preflight', lambda study, state=None: ['held back for the test'])
    with s8.lock(study):
        for command in (lambda: s8.run_eval(lambda m: None), lambda: s8.run_checks(lambda m: None),
                        lambda: s8.run_dev('google/reference/meridian/national', 'google-reference-d01', 'base', {}, True, lambda m: None)):
            with pytest.raises(RuntimeError, match='another S8 fitting command is running'):
                command()
    assert s8.run_eval(lambda m: None) is False                                      # the lock is free again; the preflight answers


# ---------------------------------------------------------------- what a formal fit must be

def test_quick_mode_and_sensitivity_switches_are_never_inherited(study, monkeypatch):
    """With OSSTUDY_QUICK=1 in the shell, an evaluation fit is still launched with quick mode off,
    and a formal command does not start at all."""
    fit = s8.fits(study)[0]                                                          # a repaired cell: 4 chains, 2,000 kept draws
    launched = _engine_stub(monkeypatch, lambda f, env: _formal(study, f))
    monkeypatch.setenv('OSSTUDY_QUICK', '1')
    monkeypatch.setenv('OSSTUDY_MERIDIAN_MEDIA_HISTORY', 'training')
    assert s8._fit('eval', fit, s8.SETTINGS, lambda m: None, formal='evaluation', pinned=dict(STATE)) is not None
    env = launched[0][1]
    assert env['OSSTUDY_QUICK'] == '0' and env['OSSTUDY_MERIDIAN_KPI_SCALING'] == '' and env['OSSTUDY_MERIDIAN_MEDIA_HISTORY'] == ''
    assert json.loads(env['OSSTUDY_SET']) == s8.SETTINGS
    assert child_env(**env)['OSSTUDY_QUICK'] == '0'                                  # the child's value is the explicit one
    blocked = ' | '.join(s8.environment_problems(study))
    assert 'OSSTUDY_QUICK is set' in blocked and 'OSSTUDY_MERIDIAN_MEDIA_HISTORY is set' in blocked
    log = []
    assert s8.run_checks(log.append) is None and 'NOT STARTED' in log[-1] and len(launched) == 1
    assert s8.run_eval(log.append) is False and 'OSSTUDY_QUICK is set' in log[-1] and len(launched) == 1


def test_recorded_settings_are_verified_against_the_cells_variant(study):
    repaired, base = s8.fits(study)[0], s8.fits(study)[1]
    assert s8.expected_settings(study, repaired, s8.SETTINGS, False)['keep'] == 2000 and s8.expected_settings(study, base, s8.SETTINGS, False)['keep'] == 1000
    assert s8.settings_problems(study, repaired, _formal(study, repaired), s8.SETTINGS, False) == []
    assert s8.settings_problems(study, base, _formal(study, base), s8.SETTINGS, False) == []
    problems = lambda **change: ' | '.join(s8.settings_problems(study, repaired, _formal(study, repaired, **change), s8.SETTINGS, False))
    ran_quick = ' | '.join(s8.settings_problems(study, repaired, _formal(study, repaired, quick=True), s8.SETTINGS, False))   # an evaluation fit in quick mode
    assert 'setting chains is 2, not 4' in ran_quick and 'setting keep is 100, not 2000' in ran_quick and 'quick mode is on' in ran_quick
    assert 'setting keep is 1000, not 2000' in problems(keep=1000)                    # the base variant's draws in a repaired cell
    assert 'setting seed is 2, not 1' in problems(seed=2) and 'setting target_accept' in problems(target_accept=0.9)
    assert 'setting fit_window' in problems(fit_window=None) and 'setting holdout' in problems(holdout='test weeks in ModelSpec.holdout_id')
    assert 'overridden settings' in problems(development_overrides=['fit_window', 'keep', 'kpi_type', 'max_lag', 'media_prior_type'])
    assert "setting kpi_scaling is 'training'" in problems(kpi_scaling='training') and 'setting media_history' in problems(media_history='training')
    assert 'setting interval is 0.8, the frozen record has 0.9' in problems(interval=0.8)       # a setting S8 does not touch, against the freeze record
    newer = _formal(study, repaired)
    newer['engine']['engine_version'] = 'google-meridian 2.2.0'
    assert 'engine version' in ' | '.join(s8.settings_problems(study, repaired, newer, s8.SETTINGS, False))
    check = s8.CHECK_TREES['check_route_frozen']                                      # a check runs in quick mode, and must say so
    assert s8.settings_problems(study, base, _formal(study, base, extra=check, quick=True), check, True) == []
    assert 'quick mode is off' in ' | '.join(s8.settings_problems(study, base, _formal(study, base, extra=check), check, True))
    assert "setting kpi_type is 'revenue', the frozen record has 'non_revenue'" in s8.settings_problems(
        study, base, _formal(study, base, extra=check, quick=True, kpi_type='revenue'), check, True)
    assert s8.settings_problems(study, base, _formal(study, base, status='timeout', keep=5), s8.SETTINGS, False) == []      # no settings to verify


def test_formal_fits_need_the_frozen_settings_of_every_variant(study):
    """Without the freeze record, or without a variant's settings or engine version in it, the
    verification fails; it is never skipped."""
    repaired, base = s8.fits(study)[0], s8.fits(study)[1]                             # meridian/geo (repair), meridian/national (base)
    assert s8.environment_problems(study) == []
    (s8.frozen_dir(study) / 'freeze.json').unlink()
    assert s8.environment_problems(study) == ['no freeze record (freeze.json): the settings of a formal fit are verified against it']
    newer = _formal(study, base)
    newer['engine']['engine_version'] = 'google-meridian 2.2.0'
    for fit, record in ((base, newer), (repaired, _formal(study, repaired))):
        found = s8.settings_problems(study, fit, record, s8.SETTINGS, False)
        assert found == [f'the freeze record holds no settings or engine version for {fit.cell.configuration} ({fit.variant})']
    _freeze(study)
    good = _formal(study, repaired)
    _freeze(study, drop=[('meridian/geo', 'repair'), ('meridian/national', 'engine_version')])
    blocked = s8.environment_problems(study)
    assert blocked == ['the freeze record holds no settings or engine version for meridian/geo (repair), meridian/national (base), meridian/national (repair)']
    assert 'meridian/geo (repair)' in s8.settings_problems(study, repaired, good, s8.SETTINGS, False)[-1]
    monkey = lambda: s8.run_checks(lambda m: None)
    assert monkey() is None                                                           # a formal command does not start
    _freeze(study, config_sha256='other')
    assert s8.environment_problems(study) == ['the configuration file is not the frozen one']


# ---------------------------------------------------------------- the stamp, and when a stored record stands

def test_a_formal_record_is_stamped_with_the_code_that_launched_it(study, monkeypatch):
    fit = s8.fits(study)[0]
    _engine_stub(monkeypatch, lambda f, env: _formal(study, f))
    res = s8._fit('eval', fit, s8.SETTINGS, lambda m: None, formal='evaluation', pinned=dict(STATE))
    on_disk = s8.read_at(s8.tree_dir(study, 'eval'), fit)
    assert res['s8'] == on_disk['s8'] and on_disk['s8']['verified'] is True and on_disk['s8']['problems'] == [] and on_disk['s8']['formal'] == 'evaluation'
    assert on_disk['s8']['code'] == {k: STATE[k] for k in ('commit', 'config_sha256', 'adapter_sha256', 'launch_sha256')}
    assert s8.stored_record_problems(study, fit, on_disk, s8.SETTINGS, False, 'evaluation') == []
    dev = s8._fit('dev', fit, {}, lambda m: None, store=False, kind='development')    # a development attempt is no formal record
    assert 's8' not in dev


def test_a_stored_record_stands_only_under_the_code_that_made_it(study):
    fit = s8.fits(study)[1]
    good = _formal(study, fit)
    stands = lambda record, state=None, formal='evaluation': s8.stored_record_problems(study, fit, record, s8.SETTINGS, False, formal, state)
    problems = lambda change, state=None: ' | '.join(stands(change(copy.deepcopy(good)) or good, state))
    edit = lambda f: (lambda r: (f(r), r)[1])
    assert stands(good) == [] and "stamped as 'evaluation', not as 'check'" in stands(good, formal='check')
    assert problems(edit(lambda r: r.pop('s8'))) == 'no verification stamp: the code that launched it is not on record'
    assert 'failed its verification when it was made: setting keep' in problems(edit(lambda r: r['s8'].update(verified=False, problems=['setting keep is 5'])))
    for key in s8.FINGERPRINTS:                                                       # the launching files' fingerprint among them
        assert f'{key} xxxxxxxxxxxxxxxx, the current code has' in problems(edit(lambda r, k=key: r['s8']['code'].update({k: 'x' * 16})))
        assert f'{key} {STATE[key]}, the current code has yyyy' in ' | '.join(stands(good, {**STATE, key: 'yyyy'}))
    assert "the record's adapter_sha256 bbbbbbbbbbbbbbbb is not its stamp's" in problems(edit(lambda r: r['provenance'].update(adapter_sha256='b' * 16)))
    assert 'uncommitted changes' in problems(edit(lambda r: r['provenance'].update(dirty=True)))
    assert 'setting keep is 5, not 1000' in problems(edit(lambda r: r['engine']['settings'].update(keep=5)))      # verified again, whatever the stamp says
    assert "the record's commit None is not its stamp's" in problems(edit(lambda r: r['provenance'].update(commit=None)))
    assert stands(good, {**STATE, 'runner_sha256': 'z' * 16, 'commit': 'def5678'}) == []


def test_a_stored_record_of_other_code_is_not_reused(study, monkeypatch):
    """A stored check of another adapter, another launching code, a dirty repository, or with no
    stamp is run again; a stored evaluation fit of that kind stops the run and is not run again."""
    fit = s8.fits(study)[1]
    check = s8.CHECK_TREES['check_route_frozen']
    launched = _engine_stub(monkeypatch, lambda f, env: _formal(study, f, extra=json.loads(env['OSSTUDY_SET']), quick=env['OSSTUDY_QUICK'] == '1'))

    def stored_as(tree, change, **kw):
        old = _formal(study, fit, tree=tree, **kw)
        change(old)
        results.write_json(results.fit_path(s8.tree(tree), fit), old)
    changes = (lambda r: r['s8']['code'].update(adapter_sha256='b' * 16), lambda r: r['s8']['code'].update(launch_sha256='m' * 16),
               lambda r: r['provenance'].update(dirty=True), lambda r: r['s8']['code'].update(config_sha256='d' * 16), lambda r: r.pop('s8'))
    for change in changes:
        stored_as('check_route_frozen', change, extra=check, quick=True)
        n, log = len(launched), []
        res = s8._fit('check_route_frozen', fit, check, log.append, quick=True, formal='check', pinned=dict(STATE))
        assert len(launched) == n + 1 and 'it is run again' in log[0] and res['s8']['verified'] and res['s8']['code']['launch_sha256'] == 'l' * 16
        assert s8._fit('check_route_frozen', fit, check, log.append, quick=True, formal='check', pinned=dict(STATE)) == res and len(launched) == n + 1   # now reused
    for change in changes:
        stored_as('eval', change)
        before = s8.read_at(s8.tree_dir(study, 'eval'), fit)
        n, log = len(launched), []
        assert s8._fit('eval', fit, s8.SETTINGS, log.append, formal='evaluation', pinned=dict(STATE)) is None and len(launched) == n
        assert "owner's decision" in log[-1] and s8.read_at(s8.tree_dir(study, 'eval'), fit) == before      # left as it was


def test_a_new_record_that_fails_its_verification_stops_the_run_and_says_so_on_the_record(study, monkeypatch):
    fit = s8.fits(study)[0]
    launched = _engine_stub(monkeypatch, lambda f, env: _formal(study, f, keep=5))
    log = []
    assert s8._fit('eval', fit, s8.SETTINGS, log.append, formal='evaluation', pinned=dict(STATE)) is None and 'fails its verification' in log[-1]
    stopped = json.loads((s8.root(study) / 'stopped.json').read_text())
    assert stopped['fit'] == fit.key and stopped['problems'] == ['setting keep is 5, not 2000']
    on_disk = s8.read_at(s8.tree_dir(study, 'eval'), fit)                             # kept for audit, with its failure on it
    assert on_disk['s8']['verified'] is False and on_disk['s8']['problems'] == ['setting keep is 5, not 2000']
    assert s8._fit('eval', fit, s8.SETTINGS, log.append, formal='evaluation', pinned=dict(STATE)) is None and len(launched) == 1 and "owner's decision" in log[-1]
    other = s8.fits(study)[2]                                                         # a record of another adapter than the code that launched it
    _engine_stub(monkeypatch, lambda f, env: {**_formal(study, f), 'provenance': {**_formal(study, f)['provenance'], 'adapter_sha256': 'q' * 16}})
    assert s8._fit('eval', other, s8.SETTINGS, log.append, formal='evaluation', pinned=dict(STATE)) is None
    assert 'adapter_sha256 qqqqqqqqqqqqqqqq, the launching code has aaaaaaaaaaaaaaaa' in log[-1]


def test_evaluation_fits_start_on_mains_power_only(study, monkeypatch):
    """The power source is read before every launch; a fit that ends off mains is recorded and its time is not used."""
    fits = s8.fits(study)
    launched = _engine_stub(monkeypatch, lambda f, env: _formal(study, f))
    power = iter(['ac', 'ac', 'ac', 'battery', 'battery'])                           # read once before and once after each fit; then before the third
    monkeypatch.setattr(runner, 'power_source', lambda: next(power))
    log = []
    assert s8._fit('eval', fits[0], s8.SETTINGS, log.append, formal='evaluation', pinned=dict(STATE)) is not None            # mains before and after
    second = s8._fit('eval', fits[1], s8.SETTINGS, log.append, formal='evaluation', pinned=dict(STATE))                      # unplugged while it ran
    assert second is not None and 'its time is not used' in log[-1]
    assert summary.untimed_attempts(study) == {second['run']['attempt_id']}
    assert s8._fit('eval', fits[2], s8.SETTINGS, log.append, formal='evaluation', pinned=dict(STATE)) is None and len(launched) == 2
    assert 'not started: power source battery' in log[-1]


def test_checks_refuse_a_dirty_repository_and_evaluation_refuses_other_code(study, monkeypatch):
    monkeypatch.setattr(runner, 'run_fit', lambda *a, **k: pytest.fail('a fit started'))
    monkeypatch.setattr(s8, 'stored', lambda study, fit: {'run': {'status': 'ok'}, 'provenance': {'observed_sha256': OBSERVED}})
    monkeypatch.setattr(s8, 'code_state', lambda study: {**STATE, 'dirty': True})
    log = []
    assert s8.run_checks(log.append) is None and 'uncommitted changes' in log[-1] and not (s8.root(study) / 'checks.json').exists()
    monkeypatch.setattr(s8, 'code_state', lambda study: dict(STATE))
    assert s8.preflight(study) == ['checks 2 and 3 have not passed (python -m osstudy s8 checks)']
    for record in ({'ok': False, 'state': 'failed', 'code': STATE}, {'ok': False, 'state': 'pending', 'code': STATE},
                   {'ok': True, 'state': 'pending', 'code': STATE}, {'ok': True, 'code': STATE}):
        results.write_json(s8.root(study) / 'checks.json', record)
        assert s8.preflight(study) == ['checks 2 and 3 have not passed (python -m osstudy s8 checks)']
    results.write_json(s8.root(study) / 'checks.json', {'ok': True, 'state': 'passed', 'code': STATE})
    assert s8.preflight(study) == []
    for key in ('adapter_sha256', 'launch_sha256', 'runner_sha256', 'config_sha256'):                  # the checks passed under other code
        results.write_json(s8.root(study) / 'checks.json', {'ok': True, 'state': 'passed', 'code': {**STATE, key: 'x' * 16}})
        assert s8.preflight(study) == ['checks 2 and 3 passed under other code than the current; they are run again first']
    results.write_json(s8.root(study) / 'checks.json', {'ok': True, 'state': 'passed', 'code': {**STATE, 'commit': 'def5678'}})
    assert s8.preflight(study) == []                                                  # a later commit that changes none of the code
    monkeypatch.setattr(runner, 'power_source', lambda: 'battery')
    monkeypatch.setattr(s8, 'stored', lambda study, fit: None)
    blocked = ' | '.join(s8.preflight(study))
    assert 'power source battery, not mains' in blocked and '210 fits have no stored counterpart' in blocked


@pytest.fixture
def repository(tmp_path, monkeypatch):
    """A Git repository with one commit that git answers from wherever the code is (GIT_DIR), so that the
    tests of what S8 reads from git do not depend on the code being a checkout: a copy of the released files
    without their repository runs them too."""
    repo = tmp_path / 'repository'
    repo.mkdir()
    for args in (['init', '-q'], ['-c', 'user.name=test', '-c', 'user.email=test@example.invalid', '-c', 'commit.gpgsign=false',
                                  'commit', '-q', '--allow-empty', '-m', 'a commit']):
        subprocess.run(['git', '-C', str(repo), *args], check=True, capture_output=True)
    monkeypatch.setenv('GIT_DIR', str(repo / '.git'))
    return repo


def test_code_state_reads_the_repository(monkeypatch, repository):
    """The real function (the other tests replace it): git's report and four fingerprints, the adapter's
    as the records carry it. The checks' fingerprint covers the scoring settings in force, the amendments
    to the frozen configuration included; the launching code's does not. The summaries' module is in neither."""
    study = load()
    state = s8.code_state(study)
    assert set(state) == set(STATE) and state['adapter_sha256'] == results.adapter_hash('meridian') and state['git_ok'] and state['commit']
    assert state['launch_sha256'] == results.sha256_files(*(ROOT / 'osstudy' / f for f in s8.LAUNCH_FILES))[:16] != state['runner_sha256']
    assert 's8.py' in s8.LAUNCH_FILES and set(s8.LAUNCH_FILES) < set(s8.CHECK_FILES) and 's8_summary.py' not in s8.CHECK_FILES
    assert set(s8.FINGERPRINTS) < set(s8.PINNED) < set(state) and 'runner_sha256' in s8.PINNED
    in_force = s8.scoring_settings(study)
    assert in_force['amendments'] == study.amendments and in_force['allocation'] == study.scoring_allocation
    assert in_force['allocation']['oracle_units'] == 64000 and study.raw['allocation'].get('oracle_units') != 64000      # an amendment, not the frozen file
    monkeypatch.setattr(s8, 'scoring_settings', lambda study: {'amendments': {}, 'allocation': study.raw['allocation']})   # the amendments removed
    without = s8.code_state(study)
    assert without['runner_sha256'] != state['runner_sha256'] and {k: without[k] for k in s8.FINGERPRINTS} == {k: state[k] for k in s8.FINGERPRINTS}


def test_a_failed_git_query_is_not_a_clean_repository(study, monkeypatch, repository):
    """With git unable to answer, the repository does not count as clean, and no formal command starts."""
    monkeypatch.setenv('GIT_DIR', '/nonexistent/repository')
    assert s8.git_state() == {'commit': None, 'dirty': True, 'git_ok': False}
    monkeypatch.setenv('GIT_DIR', str(repository / '.git'))
    assert s8.git_state()['git_ok'] and s8.git_state()['commit']
    blind = {**STATE, 'commit': None, 'dirty': True, 'git_ok': False}
    monkeypatch.setattr(s8, 'code_state', lambda study: dict(blind))
    monkeypatch.setattr(runner, 'run_fit', lambda *a, **k: pytest.fail('a fit started'))
    assert s8.environment_problems(study) == ['git did not report the commit and the status of the repository: a formal fit needs both']
    log = []
    assert s8.run_checks(log.append) is None and s8.run_eval(log.append) is False and 'git did not report' in log[-1]
    assert 'git no longer reports' in ' | '.join(s8.code_changes(blind, STATE)) and s8.code_changes(dict(STATE), STATE) == []
    # ... and a record whose own provenance has no commit is not one of the launching code
    fit = s8.fits(study)[0]
    record = _formal(study, fit, stamped=False)
    record['provenance']['commit'] = None
    assert 'commit None, the launching code is at abc1234' in s8.new_record_problems(study, fit, record, s8.SETTINGS, False, STATE, 'evaluation')
    assert s8.new_record_problems(study, fit, _formal(study, fit, stamped=False), s8.SETTINGS, False, STATE, 'evaluation') == []


def test_the_code_is_pinned_for_the_whole_command(study, monkeypatch):
    """The code is held against the checks' record once, when the evaluation starts; it is read again
    before every fit, and a fingerprint that has changed stops the run before another fit is launched."""
    launched = _fake_run(study, monkeypatch, {'a': []})
    changed = {**STATE, 'launch_sha256': 'n' * 16}
    monkeypatch.setattr(s8, 'code_state', lambda study: dict(STATE) if len(launched) < 22 else dict(changed))
    log = []
    assert s8.run_eval(log.append) is False and len(launched) == 22                   # the reviewer's case: no 23rd fit under unchecked code
    assert 'the code changed while the command ran' in log[-1] and 'launch_sha256 is now nnnn' in log[-1]
    stamps = {s8.read_at(s8.tree_dir(study, 'eval'), f)['s8']['code']['launch_sha256'] for f in s8.fits(study)[:22]}
    assert stamps == {'l' * 16} and s8.read_at(s8.tree_dir(study, 'eval'), s8.fits(study)[22]) is None
    for other in ({**STATE, 'runner_sha256': 's' * 16}, {**STATE, 'adapter_sha256': 'b' * 16}, {**STATE, 'dirty': True}, {**STATE, 'git_ok': False}):
        assert s8.code_changes(other, STATE) and s8._fit('eval', s8.fits(study)[30], s8.SETTINGS, log.append, formal='evaluation', pinned=other) is None
    assert s8.code_changes({**STATE, 'commit': 'def5678'}, STATE) == []               # a later commit that changes none of the code
    # the code is read again after the wait for a quiet machine, immediately before the launch
    states = iter([dict(STATE), {**STATE, 'adapter_sha256': 'b' * 16}])
    monkeypatch.setattr(s8, 'code_state', lambda study: next(states))
    assert s8._fit('eval', s8.fits(study)[30], s8.SETTINGS, log.append, formal='evaluation', pinned=dict(STATE)) is None
    assert 'adapter_sha256 is now bbbb' in log[-1] and len(launched) == 22
    with pytest.raises(ValueError, match='pinned'):                                   # a formal fit never runs unpinned
        s8._fit('eval', s8.fits(study)[30], s8.SETTINGS, log.append, formal='evaluation')
    assert len(launched) == 22


def test_a_command_pins_the_code_it_held_against_the_checks(study, monkeypatch):
    """One snapshot of the code is taken when a command starts: the preflight holds it against the
    checks' record, and the run is pinned to it. If the code changes during the preflight's scan of
    the 210 stored fits, the first fit meets code that is not the pinned code, and nothing is launched."""
    launched = _engine_stub(monkeypatch, lambda f, env: _formal(study, f))
    monkeypatch.setattr(s8, 'stored', lambda study, fit: {'run': {'status': 'ok'}, 'provenance': {'observed_sha256': OBSERVED}})
    results.write_json(s8.root(study) / 'checks.json', {'ok': True, 'state': 'passed', 'code': STATE})
    unchecked, reads, scanned = {**STATE, 'launch_sha256': 'n' * 16}, [], []

    def code_state(study):
        reads.append(len(scanned))
        return dict(STATE) if not scanned else dict(unchecked)                        # it changes once the scan of the stored fits has begun
    monkeypatch.setattr(s8, 'code_state', code_state)
    monkeypatch.setattr(s8, 'current_observed', lambda study, fit: scanned.append(fit.key) or OBSERVED)
    log = []
    assert s8.run_eval(log.append) is False and launched == []                        # the reviewer's case: no fit under the unchecked code
    assert reads[0] == 0 and len(scanned) == 210 and 'the code changed while the command ran' in log[-1] and 'launch_sha256 is now nnnn' in log[-1]
    assert not list(s8.tree_dir(study, 'eval').rglob('*.json'))
    # the checks take theirs at entry too: a change between that and the first check stops them before any fit
    reads.clear()
    monkeypatch.setattr(s8, 'code_state', lambda study: (reads.append(1), dict(STATE) if len(reads) == 1 else dict(unchecked))[1])
    record = s8.run_checks(log.append)
    assert launched == [] and record['state'] == 'stopped' and record['code'] == STATE and record['ok'] is False
    # each stored counterpart is read once by the preflight
    reads_of_stored = []
    monkeypatch.setattr(s8, 'code_state', lambda study: dict(STATE))
    monkeypatch.setattr(s8, 'stored', lambda study, fit: reads_of_stored.append(fit.key) or {'run': {'status': 'ok'}, 'provenance': {'observed_sha256': OBSERVED}})
    results.write_json(s8.root(study) / 'checks.json', {'ok': True, 'state': 'passed', 'code': STATE})
    assert s8.preflight(study) == [] and len(reads_of_stored) == 210 == len(set(reads_of_stored))
    monkeypatch.setattr(s8, 'stored', lambda study, fit: {'run': {'status': 'ok'}, 'provenance': {}} if fit.dataset.index == 2 else
                        (None if fit.dataset.index == 3 else {'run': {'status': 'ok'}, 'provenance': {'observed_sha256': OBSERVED}}))
    blocked = s8.preflight(study)                                                     # a counterpart with no fingerprint, and a missing one
    assert len(blocked) == 2 and blocked[0].startswith('21 fits have no stored counterpart') and blocked[1].startswith('the observed data of 21 fits')


def test_checks_stop_if_the_code_changes_while_they_run(study, monkeypatch):
    launched = _engine_stub(monkeypatch, lambda f, env: _passing_check(study, f, env))
    monkeypatch.setattr(s8, 'end_to_end_problems', lambda study, fit, res: [])
    monkeypatch.setattr(s8, 'code_state', lambda study: dict(STATE) if len(launched) < 3 else {**STATE, 'adapter_sha256': 'b' * 16})
    record = s8.run_checks(lambda m: None)
    assert len(launched) == 3 and record['ok'] is False and record['state'] == 'stopped' and record['code'] == STATE
    monkeypatch.setattr(s8, 'code_state', lambda study: dict(STATE) if len(launched) < 8 else {**STATE, 'runner_sha256': 's' * 16})
    launched.clear()
    for name in s8.CHECK_TREES:                                                       # start again from nothing; the change comes after the last fit
        for path in s8.tree_dir(study, name).rglob('*.json'):
            path.unlink()
    record = s8.run_checks(lambda m: None)
    assert len(launched) == 8 and record['state'] == 'stopped' and 'the code changed while the checks ran' in record['stopped_at']


def test_a_record_of_another_dataset_is_not_accepted_in_a_fits_place(study, monkeypatch):
    """A stamped record of e02, or one made on other observed data, in the place of the e01 fit:
    refused when stored, refused when new, and the evaluation does not start on data other than the stored fit's."""
    e01, e02 = s8.fits(study)[1], s8.fits(study)[1 + 21]                              # google/reference national on e01 and e02
    assert e01.cell == e02.cell and (e01.dataset.index, e02.dataset.index) == (1, 2)
    wrong = _formal(study, e02)
    wrong['provenance']['observed_sha256'] = 'p' * 16
    found = ' | '.join(s8.stored_record_problems(study, e01, wrong, s8.SETTINGS, False, 'evaluation'))
    assert "the record's dataset is 'google-reference-e02', not 'google-reference-e01'" in found and "the record's fit is" in found
    assert 'observed data pppppppppppppppp, not oooooooooooooooo' in found
    same_name = _formal(study, e01)                                                   # the right name on other data
    same_name['provenance']['observed_sha256'] = 'p' * 16
    assert s8.stored_record_problems(study, e01, same_name, s8.SETTINGS, False, 'evaluation') == ['observed data pppppppppppppppp, not oooooooooooooooo']
    for key, value in (('cell', 'google/geo16/meridian/national'), ('settings_variant', 'repair'), ('stage', 'dev')):
        other = _formal(study, e01)
        other['run'][key] = value
        assert f"the record's {key} is" in s8.stored_record_problems(study, e01, other, s8.SETTINGS, False, 'evaluation')[0]
    results.write_json(results.fit_path(s8.tree('eval'), e01), wrong)                 # stored in e01's place: the run stops on it
    launched = _engine_stub(monkeypatch, lambda f, env: {**_formal(study, e02), 's8': None})
    log = []
    assert s8._fit('eval', e01, s8.SETTINGS, log.append, formal='evaluation', pinned=dict(STATE)) is None and not launched and "owner's decision" in log[-1]
    s8.fit_path_at(s8.tree_dir(study, 'eval'), e01).unlink()
    assert s8._fit('eval', e01, s8.SETTINGS, log.append, formal='evaluation', pinned=dict(STATE)) is None and len(launched) == 1      # ... and on a new one
    assert 'fails its verification' in log[-1] and "the record's dataset is" in log[-1]
    monkeypatch.setattr(s8, 'expected_observed', lambda study, fit, formal: None)     # no stored fingerprint to hold it to
    assert s8.identity_problems(study, e01, _formal(study, e01), 'evaluation') == ['no fingerprint of the observed data to hold the record to']
    monkeypatch.setattr(s8, 'expected_observed', lambda study, fit, formal: OBSERVED)
    monkeypatch.setattr(s8, 'stored', lambda study, fit: {'run': {'status': 'ok'}, 'provenance': {'observed_sha256': OBSERVED}})
    monkeypatch.setattr(s8, 'current_observed', lambda study, fit: 'x' * 16 if fit.dataset.index == 3 else OBSERVED)
    results.write_json(s8.root(study) / 'checks.json', {'ok': True, 'state': 'passed', 'code': STATE})
    assert s8.preflight(study) == [f"the observed data of 21 fits is not what the stored fit ran on, e.g. {[f.key for f in s8.fits(study)[42:45]]}"]


def test_observed_data_on_disk_is_what_the_stored_fits_ran_on():
    """The real functions: for every one of the 210 fits the stored counterpart carries the fingerprint of the data now on disk."""
    study = load()
    if not (REAL / 'freeze.json').exists() or not (location('OSSTUDY_DATA') / 'oss_laptop_v1' / 'pymclabs-reference-e01').exists():
        pytest.skip('the datasets and the stored fits are in the archives')
    pairs = [(s8.expected_observed(study, f, 'evaluation'), s8.current_observed(study, f)) for f in s8.fits(study)]
    assert all(a and a == b for a, b in pairs) and len({a for a, _ in pairs}) > 100
    check = Fit(Cell.parse(s8.ROUTE_CHECKS[0][1]), Dataset.parse(s8.ROUTE_CHECKS[0][2]), 'base')
    assert s8.expected_observed(study, check, 'check') == s8.current_observed(study, check)


# ---------------------------------------------------------------- the checks, and where they stop

def _passing_check(study, fit, env):
    extra = json.loads(env['OSSTUDY_SET'])
    res = _formal(study, fit, extra=extra, quick=True)
    if extra.get('route_check'):
        dev = {'max_abs': 0.0, 'scale': 1.0, 'max_elementwise_rel': 0.0, 'zero_reference': 0, 'zero_reference_differs': 0, 'within': True}
        res['engine'].update(response={'status': 'ok', 'checks': {'joint_expected_outcome_rel_dev': dict(JOINT)}},
                             route_check={'tolerance': 1e-9, 'ok': True, 'products': {
                                 'all': {'response': dev, 'contribution': dev, 'multipliers': 21, 'channels': 8, 'weeks_in_new_data': 34}}})
    return res


def test_checks_run_in_order_and_record_the_code(study, monkeypatch):
    seen = []

    def make(fit, env):
        seen.append(json.loads((s8.root(study) / 'checks.json').read_text()))        # what the record says while a check runs
        return _passing_check(study, fit, env)
    launched = _engine_stub(monkeypatch, make)
    monkeypatch.setattr(s8, 'end_to_end_problems', lambda study, fit, res: [])
    record = s8.run_checks(lambda m: None)
    assert record['ok'] and record['state'] == 'passed' and record['code'] == STATE and 'stopped_at' not in record and len(launched) == 8
    assert all(r['state'] == 'pending' and r['ok'] is False for r in seen)            # pending from the start: no pass is in force meanwhile
    assert list(record['route']) == ['check_route_frozen/national', 'check_route_frozen/geo', 'check_route_suggested/national', 'check_route_suggested/geo']
    assert list(record['end_to_end']) == ['national', 'geo', 'per_product', 'per_product_geo']
    assert all(env['OSSTUDY_QUICK'] == '1' and kind == 'sensitivity' for _, env, kind in launched)
    assert json.loads((s8.root(study) / 'checks.json').read_text())['state'] == 'passed'
    assert s8.run_checks(lambda m: None)['ok'] and len(launched) == 8                 # the stored checks of the same code are reused


def test_a_change_to_the_launching_code_is_not_certified_by_older_fits(study, monkeypatch):
    """Checks that passed under one launching code are run again, fit by fit, under another; a change
    to the scorer alone reuses the fits and judges them again; and the evaluation's stored fits stop
    a resumed run under another launching code."""
    launched = _engine_stub(monkeypatch, lambda f, env: _passing_check(study, f, env))
    judged = []
    monkeypatch.setattr(s8, 'end_to_end_problems', lambda study, fit, res: judged.append(fit.key) or [])
    assert s8.run_checks(lambda m: None)['ok'] and len(launched) == 8 and len(judged) == 4
    scorer = {**STATE, 'runner_sha256': 's' * 16}                                     # scoring.py or allocation.py changed
    monkeypatch.setattr(s8, 'code_state', lambda study: dict(scorer))
    assert s8.preflight(study)[0].startswith('checks 2 and 3 passed under other code')
    record = s8.run_checks(lambda m: None)
    assert record['ok'] and record['code'] == scorer and len(launched) == 8 and len(judged) == 8      # the fits stand; their records are judged again
    newer = {**scorer, 'launch_sha256': 'n' * 16}                                     # s8.py, runner.py, results.py or config.py changed
    monkeypatch.setattr(s8, 'code_state', lambda study: dict(newer))
    assert s8.preflight(study)[0].startswith('checks 2 and 3 passed under other code')
    record = s8.run_checks(lambda m: None)
    assert record['ok'] and record['code'] == newer and len(launched) == 16           # every check was run again under the new code
    assert all(s8.read_at(s8.tree_dir(study, name), Fit(Cell.parse(cell), Dataset.parse(ds), 'base'))['s8']['code']['launch_sha256'] == 'n' * 16
               for name in s8.CHECK_TREES for _, cell, ds in s8.ROUTE_CHECKS)
    fit = s8.fits(study)[0]                                                           # an evaluation fit made under the first code
    results.write_json(results.fit_path(s8.tree('eval'), fit), _formal(study, fit))
    log = []
    assert s8._fit('eval', fit, s8.SETTINGS, log.append, formal='evaluation', pinned=dict(newer)) is None and len(launched) == 16
    assert 'launch_sha256 llllllllllllllll, the current code has nnnnnnnnnnnnnnnn' in log[-1] and "owner's decision" in log[-1]


@pytest.mark.parametrize('failing, expected, launches', [(0, 'route check_route_frozen/national', 1), (3, 'route check_route_suggested/geo', 4),
                                                         (5, 'end_to_end geo', 6)])
def test_the_first_failed_check_stops_the_checks(study, monkeypatch, failing, expected, launches):
    """No fit is launched after a check has failed, and the failure is on record."""
    count = []

    def make(fit, env):
        count.append(fit.key)
        res = _passing_check(study, fit, env)
        if len(count) - 1 == failing:
            if 'route_check' in res['engine']:
                res['engine']['response'] = {'status': 'failed', 'error': 'the joint check'}        # a route check whose allocation step failed
            else:
                res['engine']['broken'] = True
        return res
    launched = _engine_stub(monkeypatch, make)
    monkeypatch.setattr(s8, 'end_to_end_problems', lambda study, fit, res: ['broken'] if res['engine'].get('broken') else [])
    log = []
    record = s8.run_checks(log.append)
    assert record['ok'] is False and record['state'] == 'failed' and record['stopped_at'] == expected and len(launched) == launches
    assert 'no later check was run' in log[-1] and json.loads((s8.root(study) / 'checks.json').read_text())['state'] == 'failed'
    assert s8.preflight(study)[0].startswith('checks 2 and 3 have not passed')


def test_a_recheck_that_stops_leaves_no_earlier_pass_in_force(study, monkeypatch):
    """Checks pass; one stored check is then removed and its replacement fails its verification. The
    run stops, and the record no longer says passed: the evaluation does not start on the old pass."""
    kept = {'keep': 100}
    launched = _engine_stub(monkeypatch, lambda f, env: {**_passing_check(study, f, env), **({} if kept['keep'] == 100 else {
        'engine': {**_passing_check(study, f, env)['engine'], 'settings': {**_passing_check(study, f, env)['engine']['settings'], 'keep': kept['keep']}}})})
    monkeypatch.setattr(s8, 'end_to_end_problems', lambda study, fit, res: [])
    monkeypatch.setattr(s8, 'stored', lambda study, fit: {'run': {'status': 'ok'}, 'provenance': {'observed_sha256': OBSERVED}})
    assert s8.run_checks(lambda m: None)['ok'] and s8.preflight(study) == []
    gone = Fit(Cell.parse(s8.ROUTE_CHECKS[1][1]), Dataset.parse(s8.ROUTE_CHECKS[1][2]), 'base')
    s8.fit_path_at(s8.tree_dir(study, 'check_route_suggested'), gone).unlink()
    kept['keep'] = 5                                                                  # the replacement records 5 kept draws, not 100
    log = []
    record = s8.run_checks(log.append)
    assert len(launched) == 9 and record['ok'] is False and record['state'] == 'stopped' and record['stopped_at'] == 'route check_route_suggested/geo'
    on_disk = json.loads((s8.root(study) / 'checks.json').read_text())
    assert on_disk['ok'] is False and on_disk['state'] == 'stopped' and 'setting keep is 5, not 100' in json.loads(
        (s8.root(study) / 'stopped.json').read_text())['problems']
    assert s8.preflight(study) == ['checks 2 and 3 have not passed (python -m osstudy s8 checks)']
    results.append_jsonl(s8.tree_dir(study, 'dev') / 'ledger.jsonl', {'kind': 'development', 'seconds': 105 * 3600})       # ... and the same at the cap
    kept['keep'] = 100
    assert s8.run_checks(log.append)['state'] == 'stopped' and json.loads((s8.root(study) / 'checks.json').read_text())['ok'] is False


def test_route_outcome_reads_the_adapters_record(study):
    dev = lambda x, zeros=0, differs=0: {'max_abs': x, 'scale': 1.0, 'max_elementwise_rel': x, 'zero_reference': zeros,
                                        'zero_reference_differs': differs, 'within': x <= 1e-9 and not differs}
    res = lambda rc, status='ok', alloc='ok', joint=JOINT: {'run': {'status': status, 'error': None}, 'engine': {
        'route_check': rc, 'response': {'status': alloc, 'checks': {'joint_expected_outcome_rel_dev': dict(joint)} if joint is not None else {}}}}
    rc = lambda response=dev(2e-15), contribution=dev(1e-15, zeros=1), multipliers=21, weeks=34, channels=8, **kw: {
        'tolerance': 1e-9, 'ok': True, 'products': {'all': {'response': response, 'contribution': contribution, 'multipliers': multipliers,
                                                            'channels': channels, 'weeks_in_new_data': weeks}}, **kw}
    outcome = lambda *a, **k: s8._route_outcome(study, res(*a, **k))
    out = outcome(rc())
    assert out['ok'] and out['response_max_elementwise_rel'] == [2e-15] and out['contribution_max_elementwise_rel'] == [1e-15]
    assert out['multipliers'] == [21] == [out['multipliers_specified']] and out['weeks_in_new_data'] == [34] == [out['weeks_specified']]
    assert out['zero_references'] == 1 and out['allocation_status'] == 'ok' and out['covers_the_specified_route'] and out['frozen_check_within']
    assert not outcome(rc(), alloc='failed')['ok']                                    # the fit's allocation step must have completed
    assert not outcome(rc(), alloc=None)['ok'] and not outcome(rc(), status='timeout')['ok']
    assert not outcome(rc(ok=False))['ok'] and not outcome(None)['ok'] and not outcome(rc(tolerance=1e-3))['ok']
    # the runner applies the limit itself, whatever the adapter's own verdict says
    lenient = {**dev(0.5), 'within': True}
    assert not outcome(rc(response=lenient))['ok'] and not outcome(rc(contribution={**dev(0.0, 1, 1), 'within': True}))['ok']
    for not_a_number in (float('nan'), None, float('inf')):                           # ... and a deviation that is not a number is not within it
        assert not outcome(rc(response={**dev(0.0), 'max_elementwise_rel': not_a_number, 'within': True}))['ok']


def test_check_2_must_cover_the_specified_route(study):
    """A comparison over one multiplier, or through 26 weeks, or on a fit whose frozen-route check at
    the grid's ends is missing, incomplete, not a number or outside its own tolerance, does not pass."""
    dev = {'max_abs': 0.0, 'scale': 1.0, 'max_elementwise_rel': 0.0, 'zero_reference': 0, 'zero_reference_differs': 0, 'within': True}

    def outcome(joint=JOINT, **product):
        entry = {'response': dev, 'contribution': dev, 'multipliers': 21, 'channels': 8, 'weeks_in_new_data': 34, **product}
        res = {'run': {'status': 'ok', 'error': None}, 'engine': {'route_check': {'tolerance': 1e-9, 'ok': True, 'products': {'all': entry}},
                                                                  'response': {'status': 'ok', 'checks': {'joint_expected_outcome_rel_dev': joint}}}}
        return s8._route_outcome(study, res)
    assert outcome()['ok'] and s8.FROZEN_CHECK_TOLERANCE == meridian.JOINT_TOLERANCE == 1e-3
    one, short = outcome(multipliers=1), outcome(weeks_in_new_data=26)                # the reviewer's fixture: one multiplier, 26 weeks
    assert not one['ok'] and not one['covers_the_specified_route'] and one['multipliers'] == [1] and one['multipliers_specified'] == 21
    assert not short['ok'] and short['weeks_in_new_data'] == [26] and short['weeks_specified'] == 34
    assert not outcome(channels=0)['ok'] and not outcome(multipliers=None)['ok']
    for joint in ({'all m=0.5': 1e-16, 'all m=1.5': float('nan')}, {'all m=0.5': 1e-16}, {}, None, {'all m=0.5': 1e-16, 'all m=1.5': 2e-3},
                  {'all m=0.5': None, 'all m=1.5': 1e-16}, {'all m=0.5': True, 'all m=1.5': 1e-16}):
        out = outcome(joint=joint)
        assert not out['ok'] and not out['frozen_check_within'] and out['covers_the_specified_route']
    assert outcome(joint={'all m=0.5': 1e-3, 'all m=1.5': 0.0})['ok']                 # at the frozen check's own limit
    # two entries are not enough: they must be the grid's two ends, for this product
    for joint in ({'all m=0.5': 1e-16, 'all m=0.55': 1e-16}, {'all m=0.5': 1e-16, 'p2 m=1.5': 1e-16}, {'all m=1.0': 1e-16, 'all m=1.5': 1e-16},
                  {'all m=0.5': 1e-16, 'all m=1.5': 1e-16, 'all m=1.0': 1e-16}):
        assert not outcome(joint=joint)['frozen_check_within']
    assert s8.endpoint_keys(study, ['all', 'p2']) == {'all m=0.5', 'all m=1.5', 'p2 m=0.5', 'p2 m=1.5'} and s8.endpoint_keys(study, []) == set()


def test_a_deviation_that_is_not_a_number_fails_a_check():
    """`dev > limit` is false for NaN; both of the adapter's per-fit checks and the runner's reading of them require a finite value within the limit."""
    assert meridian.require_within(3e-16, 'x') == 3e-16 and meridian.require_within(np.float64(1e-9), 'x') == 1e-9
    for bad in (float('nan'), np.float64('nan'), float('inf'), 1.1e-9, None, 'small'):
        with pytest.raises(ValueError, match='not a finite value within 1e-09'):
            meridian.require_within(bad, 'the window-plan response')
        assert not s8._within(bad)
    assert s8._within(0.0) and s8._within(1e-9) and meridian.S8_TOLERANCE == s8.TOLERANCE


# ---------------------------------------------------------------- the suggested convergence rule

def _var(rhat=1.002, bulk=900.0, tail=800.0, n=4, finite=True):
    return {'rhat_max': rhat, 'ess_bulk_min': bulk, 'ess_tail_min': tail, 'n_scalars': n, 'n_constant': 0, 'finite': finite}


def test_suggested_convergence_rule(study):
    ds = Dataset('google', 'reference', 'dev', 1)
    _raw(study, ds)
    bundle.write_bundles(ds, study)
    fit = Fit(Cell('google', 'reference', 'meridian/geo'), ds)

    def verdict(divergences=0, finite=True, status='ok', **per):
        variables = {'roi_m': _var(), 'beta_m': _var(), 'contribution_train': _var(), 'knot_values': _var(), 'mu_t': _var(),
                     'sigma': _var(n=1), 'fixed': _var(None, None, None, n=0), **per}
        worst = max(v['rhat_max'] for v in variables.values() if v['n_scalars'])
        model = {'rhat_max': worst, 'ess_bulk_min': 500, 'ess_tail_min': 500, 'divergences': divergences, 'finite': finite, 'per_variable': variables}
        eng = _engine(study, ds, 'geo-brand', rhat_max=worst, models={'all': model})
        return s8.suggested_verdict(study, _result(study, fit, eng if status == 'ok' else None, status=status))

    assert verdict() == ('accepted', None)
    # the time parameters may be above 1.01, with any ESS, while the largest R-hat is below 1.2
    assert verdict(knot_values=_var(1.15, 40, 30), mu_t=_var(1.19, 12, 9))[0] == 'accepted'
    assert results.verdict(study, _result(study, fit, _engine(study, ds, 'geo-brand', rhat_max=1.19)))[0] == 'unconverged'   # the frozen rule refuses it
    v, why = verdict(mu_t=_var(1.2))
    assert v == 'unconverged' and '>= 1.2' in why                                     # ... and not at 1.2 or above
    # every other variable is held to the frozen limits, the scored totals included
    assert 'outside the time parameters' in verdict(roi_m=_var(1.011))[1]
    assert verdict(contribution_train=_var(1.02))[0] == 'unconverged'
    assert 'bulk ESS' in verdict(beta_m=_var(bulk=399))[1] and 'tail ESS' in verdict(sigma=_var(tail=399, n=1))[1]
    assert 'divergent' in verdict(divergences=1)[1]
    assert verdict(roi_m=_var(finite=False))[0] == 'unconverged' and verdict(finite=False)[0] == 'unconverged'
    assert verdict(status='timeout')[0] == 'timeout'
    # a record without per-variable diagnostics is not accepted, whatever its summary says
    bare = _result(study, fit, _engine(study, ds, 'geo-brand', models={'all': {'rhat_max': 1.0, 'ess_bulk_min': 900, 'ess_tail_min': 900,
                                                                               'divergences': 0, 'finite': True}}))
    assert s8.suggested_verdict(study, bare) == ('unconverged', 'all: no per-variable diagnostics')


# ---------------------------------------------------------------- the scorer's exception

def _without_heldout(engine: dict, say_so: bool = True) -> dict:
    eng = copy.deepcopy(engine)
    eng['fitted'] = [r for r in eng['fitted'] if r['window'] == 'train']
    if say_so:
        eng['heldout_prediction'] = {'computed': False, 'why': 'test'}
    return eng


def test_scorer_accepts_a_record_without_heldout_prediction_only_when_it_says_so(study):
    ds = Dataset('google', 'reference', 'dev', 1)
    _raw(study, ds)
    bundle.write_bundles(ds, study)
    fit = Fit(Cell('google', 'reference', 'meridian/geo'), ds)
    full = _engine(study, ds, 'geo-brand')
    whole = scoring.score_fit(study, fit, _result(study, fit, full))
    part = scoring.score_fit(study, fit, _result(study, fit, _without_heldout(full)))
    # the held-out prediction metrics are absent, not zero; everything else is what the full record scores
    assert not {'test_mape', 'test_nrmse', 'test_geo_mape'} & part.keys() and {'test_mape', 'test_nrmse', 'test_geo_mape'} <= whole.keys()
    assert part.keys() == whole.keys() - {'test_mape', 'test_nrmse', 'test_geo_mape'}
    assert all(np.isclose(part[k], whole[k], equal_nan=True) for k in part)
    assert np.isclose(part['train_mape'], 10) and part['test_contrib_err_media'] < 1e-9 and part['test_geo_coverage'] == 100

    def scored(change, say_so=True):
        eng = _without_heldout(full, say_so)
        change(eng)
        return scoring.score_fit(study, fit, _result(study, fit, eng))
    with pytest.raises(ValueError, match='fitted, test'):                                   # any other record lacking them still fails
        scored(lambda e: None, say_so=False)
    with pytest.raises(ValueError, match='fitted, test'):
        scored(lambda e: e.__setitem__('heldout_prediction', {'computed': True}))
    with pytest.raises(ValueError, match='holds 1 fitted values of the test weeks'):        # says not computed, and holds some
        scored(lambda e: e['fitted'].append({**e['fitted'][0], 'window': 'test', 'date': '2099-01-04'}))
    with pytest.raises(ValueError, match='fitted, train.*missing'):                         # the training weeks are required as ever
        scored(lambda e: e.__setitem__('fitted', [r for r in e['fitted'] if r['geography'] != 'geo01']))
    with pytest.raises(ValueError, match='totals, test.*missing'):                          # ... and both windows' contributions
        scored(lambda e: e.__setitem__('totals', [r for r in e['totals'] if not (r['window'] == 'test' and r['channel'] == 'ch01')]))
    with pytest.raises(ValueError, match='cells, test.*missing'):
        scored(lambda e: e.__setitem__('cells', [r for r in e['cells'] if not (r['window'] == 'test' and r['geography'] == 'geo01')]))


# ---------------------------------------------------------------- the checks of a record

def _s8_engine(study, ds, view='geo-brand', knots=(0, 20, 60)):
    eng = _without_heldout(_engine(study, ds, view))
    model = {'rhat_max': 1.005, 'ess_bulk_min': 900, 'ess_tail_min': 800, 'divergences': 0, 'finite': True, 'n_times': 104, 'knots': list(knots),
             'kpi_scaling': {'training_mean': 2.5, 'training_sd': 0.5, 'achieved_mean': 2.5, 'achieved_sd': 0.5},
             's8': {'kpi_type': 'revenue', 'media_prior_type': 'contribution', 'fit_window': 'training', 'checks': {'train_removal_rel_dev': 3e-16}}}
    eng['diagnostics'] = {**eng['diagnostics'], 'models': {'all': model}}
    eng['settings'] = dict(s8.SETTINGS)
    eng['precision'] = {'jax_enable_x64': True, 'float_dtype': 'float64', 'MERIDIAN_ENABLE_JAX_X64': None}
    eng['response'] = {'status': 'ok', 'route': 'new_data (decisions.md D50)',
                       'curves': [{'product': 'all', 'channel': ch, 'values': [0.0] * 21} for ch in ('ch01', 'ch02')],
                       'checks': {'rewritten_media_removal_rel_dev': {'all m=0.5': 1e-15, 'all m=1.5': 2e-15}}}
    return eng


def test_checks_of_a_record(study, monkeypatch):
    monkeypatch.setattr(allocation, 'score', lambda *a, **k: {'alloc_products': 1, 'alloc_regret_pct': 3.0})
    ds = Dataset('google', 'reference', 'dev', 1)
    _raw(study, ds)
    bundle.write_bundles(ds, study)
    fit = Fit(Cell('google', 'reference', 'meridian/geo'), ds)
    good = _s8_engine(study, ds)
    assert s8.end_to_end_problems(study, fit, _result(study, fit, good)) == []

    def problems(change):
        eng = copy.deepcopy(good)
        change(eng)
        return ' | '.join(s8.end_to_end_problems(study, fit, _result(study, fit, eng)))
    model = lambda e: e['diagnostics']['models']['all']
    assert 'setting fit_window' in problems(lambda e: e['settings'].pop('fit_window'))
    assert 'precision' in problems(lambda e: e['precision'].update(float_dtype='float32'))
    assert 'precision' in problems(lambda e: e['precision'].update(MERIDIAN_ENABLE_JAX_X64='true'))
    assert 'does not say' in problems(lambda e: e.pop('heldout_prediction'))
    assert 'built as' in problems(lambda e: model(e)['s8'].update(media_prior_type="roi (Meridian's default)"))
    assert '130 weeks in the model' in problems(lambda e: model(e).update(n_times=130))
    assert 'KPI scaling' in problems(lambda e: model(e)['kpi_scaling'].update(achieved_sd=0.49))
    assert 'per-fit check' in problems(lambda e: model(e)['s8']['checks'].update(train_removal_rel_dev=1e-6))
    assert 'per-fit check' in problems(lambda e: model(e)['s8'].update(checks={}))
    assert 'per-fit check nan' in problems(lambda e: model(e)['s8']['checks'].update(train_removal_rel_dev=float('nan')))      # not a number: not within
    assert 'allocation step failed' in problems(lambda e: e.__setitem__('response', {'status': 'failed', 'error': 'x'}))     # scored all the same
    assert 'response check' in problems(lambda e: e['response']['checks']['rewritten_media_removal_rel_dev'].update({'all m=1.5': 1e-6}))
    assert 'response check' in problems(lambda e: e['response']['checks']['rewritten_media_removal_rel_dev'].update({'all m=1.5': float('nan')}))
    assert 'response check' in problems(lambda e: e['response'].pop('route'))
    assert 'response check' in problems(lambda e: e['response']['checks']['rewritten_media_removal_rel_dev'].pop('all m=0.5'))      # one end only
    relabel = lambda e: e['response']['checks'].update(rewritten_media_removal_rel_dev={'all m=0.5': 1e-15, 'all m=0.55': 2e-15})
    assert 'response check' in problems(relabel)                                      # two entries, the upper one not the grid's end
    assert 'response check' in problems(lambda e: e['response']['checks'].update(rewritten_media_removal_rel_dev={'p9 m=0.5': 0.0, 'p9 m=1.5': 0.0}))
    assert 'do not hold the 21 multipliers' in problems(lambda e: e['response']['curves'][0].update(values=[0.0] * 20))
    assert 'do not hold the 21 multipliers' in problems(lambda e: e['response'].update(curves=[]))
    assert 'the scorer rejects the record' in problems(lambda e: e.__setitem__('totals', e['totals'][1:]))
    monkeypatch.setattr(allocation, 'score', lambda *a, **k: {'alloc_products': 0})
    assert 'allocation metrics are not filled' in ' | '.join(s8.end_to_end_problems(study, fit, _result(study, fit, good)))
    assert s8.end_to_end_problems(study, fit, _result(study, fit, None, status='timeout')) == ['status timeout: timeout']


def test_knots_are_compared_with_the_stored_fit(study, monkeypatch):
    ds = Dataset('google', 'reference', 'eval', 1)
    _raw(study, ds)
    bundle.write_bundles(ds, study)
    fit = Fit(Cell('google', 'reference', 'meridian/national'), ds)
    old = _result(study, fit, {'diagnostics': {'models': {'all': {'knots': [0, 20, 60]}}}})
    monkeypatch.setattr(s8, 'stored', lambda study, f: old)
    assert s8.knot_problems(study, fit, _result(study, fit, _s8_engine(study, ds, 'national-brand'))) == []
    moved = s8.knot_problems(study, fit, _result(study, fit, _s8_engine(study, ds, 'national-brand', knots=(0, 21, 60))))
    assert len(moved) == 1 and 'differ' in moved[0]
    monkeypatch.setattr(s8, 'stored', lambda study, f: None)
    assert 'no completed stored fit' in s8.knot_problems(study, fit, _result(study, fit, _s8_engine(study, ds, 'national-brand')))[0]


# ---------------------------------------------------------------- the run

def _fake_run(study, monkeypatch, first_pass):
    """The evaluation with the engine replaced: every fit completes at its settings, and the first pass's check returns `first_pass`."""
    launched = _engine_stub(monkeypatch, lambda f, env: _formal(study, f))
    monkeypatch.setattr(s8, 'preflight', lambda study, state=None: [])
    monkeypatch.setattr(s8, 'first_pass_problems', lambda study: first_pass)
    return launched


def test_run_stops_when_the_first_pass_fails_its_check(study, monkeypatch):
    launched = _fake_run(study, monkeypatch, {'a': [], 'b': ['precision float32']})
    log = []
    assert s8.run_eval(log.append) is False
    assert [k for k, _, _ in launched] == [f.key for f in s8.fits(study)[:21]]        # the 22nd fit never started
    record = json.loads((s8.root(study) / 'first_pass.json').read_text())
    assert record['ok'] is False and record['fits']['b'] == ['precision float32'] and record['code'] == STATE and 'FAILED' in log[-1]
    assert s8.run_eval(log.append) is False and len(launched) == 21                   # nor on a second call


def test_run_continues_in_order_after_a_clean_first_pass(study, monkeypatch):
    launched = _fake_run(study, monkeypatch, {'a': []})
    assert s8.run_eval(lambda m: None, first_pass_only=True) is True and len(launched) == 21
    assert s8.run_eval(lambda m: None) is True
    assert [k for k, _, _ in launched] == [f.key for f in s8.fits(study)] and len(launched) == 210      # resumed: no fit ran twice
    assert all(env['OSSTUDY_QUICK'] == '0' and json.loads(env['OSSTUDY_SET']) == s8.SETTINGS and kind == 'sensitivity' for _, env, kind in launched)
    assert json.loads((s8.root(study) / 'first_pass.json').read_text())['ok'] is True


def test_first_pass_check_verifies_code_and_settings_too(study, monkeypatch):
    monkeypatch.setattr(s8, 'end_to_end_problems', lambda study, fit, res: [])
    monkeypatch.setattr(s8, 'knot_problems', lambda study, fit, res: [])
    fits = s8.fits(study, passes=1)
    for i, fit in enumerate(fits[:4]):
        rec = _formal(study, fit, **({'keep': 100} if i == 1 else {}))
        if i == 2:
            rec['provenance']['dirty'] = True
        if i == 3:
            rec['s8']['code']['launch_sha256'] = 'm' * 16
        results.write_json(results.fit_path(s8.tree('eval'), fit), rec)
    out = s8.first_pass_problems(study)
    assert out[fits[0].key] == [] and any('setting keep is 100' in p for p in out[fits[1].key])
    assert out[fits[2].key] == ['made with uncommitted changes in the code or the configuration'] and 'launch_sha256' in out[fits[3].key][0]
    assert out[fits[4].key] == ['not run']


# ---------------------------------------------------------------- the adapter

def test_deviation_holds_every_element_to_the_limit():
    old = np.array([[100.0, 1e-6], [200.0, 0.0]])
    same = meridian.deviation(old, old)
    assert same == {'max_abs': 0.0, 'scale': 200.0, 'max_elementwise_rel': 0.0, 'zero_reference': 1, 'zero_reference_differs': 0, 'within': True}
    near = meridian.deviation(old * (1 + 5e-10), old)
    assert near['within'] and np.isclose(near['max_elementwise_rel'], 5e-10)
    # a small channel beside a large one is held to the limit on its own: 50% off on the small one is not within
    lopsided = meridian.deviation([1e9, 1.5], [1e9, 1.0])
    assert not lopsided['within'] and lopsided['max_elementwise_rel'] == 0.5
    assert not meridian.deviation(old + np.array([[0.0, 2e-15], [0.0, 0.0]]), old)['within']      # 2e-9 of its own reference
    # a zero reference must be met by a zero
    zero = meridian.deviation(old + np.array([[0.0, 0.0], [0.0, 1e-30]]), old)
    assert not zero['within'] and zero['zero_reference_differs'] == 1 and zero['max_elementwise_rel'] == 0.0
    assert meridian.deviation(np.zeros(3), np.zeros(3))['within']
    for bad in (meridian.deviation(old[:1], old), meridian.deviation(np.full_like(old, np.nan), old), meridian.deviation([], [])):
        assert not bad['within']


def test_adapter_settings_of_s8(monkeypatch):
    monkeypatch.delenv('OSSTUDY_SET', raising=False)
    monkeypatch.delenv('OSSTUDY_QUICK', raising=False)
    default = meridian.settings_for('meridian/national')
    assert not meridian._s8(default) and default['kpi_type'] == 'non_revenue' and 'holdout_id' in default['holdout']      # off by default

    def settings(**s):
        monkeypatch.setenv('OSSTUDY_SET', json.dumps(s))
        return meridian.settings_for('meridian/national')
    on = settings(**s8.SETTINGS)
    assert meridian._s8(on) and on['holdout'] == s8.NO_HOLDOUT and on['fit_window'] == 'training' and 'quick' not in on
    assert meridian._s8(settings(route_check=True)) and meridian._s8(settings(kpi_type='revenue'))
    for bad in ({'kpi_type': 'sales'}, {'media_prior_type': 'roi'}, {'fit_window': 'all'},
                {'fit_window': 'training', 'route_check': True}, {'fit_window': 'training', 'kpi_scaling': 'training'}):
        with pytest.raises(ValueError):
            settings(**bad)
    # what the runner passes for an evaluation fit: quick mode off in so many words, the two switches empty
    for name, value in (('OSSTUDY_QUICK', '0'), ('OSSTUDY_MERIDIAN_KPI_SCALING', ''), ('OSSTUDY_MERIDIAN_MEDIA_HISTORY', '')):
        monkeypatch.setenv(name, value)
    explicit = settings(**s8.SETTINGS, keep=2000)
    assert explicit['chains'] == 4 and explicit['keep'] == 2000 and not {'quick', 'kpi_scaling', 'media_history'} & explicit.keys()
    monkeypatch.setenv('OSSTUDY_QUICK', '1')                                          # ... and what quick mode would have made of it
    assert settings(**s8.SETTINGS, keep=2000)['keep'] == 100


@pytest.mark.slow
@pytest.mark.parametrize('configuration, dataset, stored', [
    ('meridian/national', 'google-reference-d01', 'fits/dev/google/reference/meridian__national/google-reference-d01.json'),
    ('meridian/geo', 'pymclabs-reference-d01', 'fits/dev/pymclabs/reference/meridian__geo/pymclabs-reference-d01.json')])
def test_what_the_adapter_builds_without_sampling(configuration, dataset, stored):
    """D50, check 1, in the Meridian environment and with no sampling: with the new settings off the
    adapter hands the sampler the model the frozen adapter hands it; with them on, the model D50
    specifies; and the 34-week call builds its inputs."""
    if not (location('OSSTUDY_DATA') / 'oss_laptop_v1' / dataset).exists() or not (REAL / stored).exists():
        pytest.skip('the datasets and the stored fits are in the archives')
    proc = subprocess.run([str(ENVS['meridian']), str(ROOT / 'tests' / 'oss' / 's8_model_checks.py'), configuration, dataset],
                          cwd=ROOT, env=child_env(), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-1500:]
    r = json.loads(proc.stdout.strip().splitlines()[-1])
    assert all(r['default_equals_frozen'].values()), r['default_equals_frozen']
    assert r['sampler_arguments_equal'] and r['default'] == {'kpi_type': 'non_revenue', 'weeks': 130, 'holdout_weeks': 26,
                                                             'media_prior_type': None, 'settings_s8': False}
    n = r['s8']
    assert n['kpi_type'] == 'revenue' and n['media_prior_type'] == 'contribution'
    assert n['contribution_m'] == {'distribution': 'Beta', 'concentration1': [1.0], 'concentration0': [99.0]}
    assert n['weeks'] == 104 and n['media_weeks'] == 130 and n['holdout_id_is_none'] and n['max_lag'] == 8
    for key in ('time_is_the_training_weeks', 'media_is_the_frozen_media_without_the_test_weeks', 'kpi_is_the_frozen_training_kpi',
                'spend_is_the_frozen_training_spend', 'controls_are_the_frozen_training_controls', 'revenue_per_kpi_is_ones',
                'knots_equal_frozen', 'sampler_arguments_equal_frozen', 'settings_s8'):
        assert n[key] is True, key
    assert np.isclose(n['kpi_mean'], n['training_mean'], rtol=1e-12) and np.isclose(n['kpi_sd'], n['training_sd'], rtol=1e-12)
    assert n['precision'] == {'jax_enable_x64': True, 'float_dtype': 'float64', 'MERIDIAN_ENABLE_JAX_X64': None}
    record = json.loads((REAL / stored).read_text())['engine']['diagnostics']['models']
    assert n['knots'] == next(iter(record.values()))['knots']                         # the stored record's knots for the same dataset
    w = r['window_inputs']['s8']
    assert w['weeks'] == 34 and w['test_weeks'] == 26 and w['revenue_per_kpi_passed']
    assert w['response'] == {'built': True, 'media_shape': w['media_shape'], 'selected_media_weeks': 26}
    assert w['response_baseline']['built'] and w['contribution'] == {'built': True, 'media_shape': w['media_shape'], 'selected_media_weeks': 34}
    assert not w['without_revenue_per_kpi']['built'] and 'revenue_per_kpi' in w['without_revenue_per_kpi']['error']
    f = r['window_inputs']['frozen_settings']
    assert f['response']['built'] and f['contribution']['built'] and not f['revenue_per_kpi_passed']


# ---------------------------------------------------------------- the summaries

def _frame(passes=3, missing=None):
    """A fits table of every cell on `passes` datasets: the rerun halves every stored figure; verdicts by dataset number."""
    rows = []
    for k in range(1, passes + 1):
        for i, (cell, variant, where) in enumerate(s8.CELLS):
            c = Cell.parse(cell)
            row = {'cell': cell, 'family': c.family, 'profile': c.profile, 'configuration': c.configuration, 'settings_variant': variant,
                   'dataset': f'{c.family}-{c.profile}-e{k:02d}', 'seed_index': k, 'stored_in': where, 'knots_equal': True}
            for side, scale in (('s8', 0.5), ('stored', 1.0)):
                row.update({f'{side}_status': 'ok', f'{side}_runtime_min': 2.0 * scale * k, f'{side}_runtime_timed_min': 2.0 * scale * k,
                            f'{side}_alloc_status': 'ok', f'{side}_verdict_frozen': 'accepted' if k == 1 else 'unconverged',
                            f'{side}_verdict_harmonized': 'accepted' if k <= 2 else 'unconverged',
                            f'{side}_verdict_suggested': 'accepted' if k <= 2 else 'unconverged', f'{side}_verdict_practitioner': 'accepted',
                            f'{side}_diagnostics_from_same_verdict': True, **{f'{side}_{m}': scale * (100.0 + 10 * k + i) for m in summary.METRICS}})
            if missing == (k, i):
                row.update({'s8_status': 'not run', 's8_alloc_status': None, 'knots_equal': None, 's8_runtime_timed_min': np.nan,
                            **{f's8_verdict_{r}': None for r in summary.RULES}, **{f's8_{m}': np.nan for m in summary.METRICS}})
            rows.append(row)
    return pd.DataFrame(rows)


def test_summaries_use_complete_passes_only():
    assert summary.complete_passes(_frame(3)) == 3
    assert summary.complete_passes(_frame(3, missing=(3, 20))) == 2 and summary.complete_passes(_frame(3, missing=(2, 0))) == 1      # a stop inside a pass
    assert summary.complete_passes(_frame(3, missing=(1, 5))) == 0
    assert summary.complete_passes(_frame(3).iloc[:-1]) == 2                                                                         # a pass with a cell absent
    for status in ('rejected', 'void_sleep'):                                         # a record that does not count ends the passes like a missing one
        df = _frame(3)
        df.loc[(df['seed_index'] == 2) & (df['cell'] == s8.CELLS[4][0]), 's8_status'] = status
        assert summary.complete_passes(df) == 1
    timed_out = _frame(3)                                                             # a fit that ran and failed is an outcome: its pass is complete
    timed_out.loc[(timed_out['seed_index'] == 2) & (timed_out['cell'] == s8.CELLS[4][0]), 's8_status'] = 'timeout'
    assert summary.complete_passes(timed_out) == 3


def test_a_rejected_evaluation_record_is_marked_and_not_summarised(study, monkeypatch):
    """Records in the evaluation tree that failed their verification, were launched by other code than
    the run's, carry no stamp, or fail the settings' verification now: each is in the fits table as
    rejected, with the reason and no metric, and its pass is not complete."""
    monkeypatch.setattr(scoring, 'score_fit', lambda study, fit, res: {m: 50.0 for m in summary.METRICS})
    monkeypatch.setattr(summary, 'media_shares', lambda study, fit, res: {'media_share_est': 9.0, 'media_share_true': 8.0})
    monkeypatch.setattr(s8, 'knot_problems', lambda study, fit, res: [])
    monkeypatch.setattr(s8, 'stored', lambda study, fit: _formal(study, fit, extra={}, tree='stored'))
    fits, ev = s8.fits(study, passes=2), s8.tree('eval')
    for fit in fits:
        results.write_json(results.fit_path(ev, fit), _formal(study, fit))

    def table(i, change):
        good = _formal(study, fits[i])
        bad = copy.deepcopy(good)
        change(bad)
        results.write_json(results.fit_path(ev, fits[i]), bad)
        df = summary.fits_table(study, passes=2)
        results.write_json(results.fit_path(ev, fits[i]), good)
        return df, df.iloc[i]
    df = summary.fits_table(study, passes=2)
    assert (df['s8_status'] == 'ok').all() and df['s8_verification'].isna().all() and summary.complete_passes(df) == 2
    assert summary.run_code(study) == {k: STATE[k] for k in ('commit', 'config_sha256', 'adapter_sha256', 'launch_sha256')}
    assert s8.stored(study, fits[0])['run']['status'] == 'ok'
    # the reviewer's case: the 21st fit recorded 5 kept draws; the runner stopped on it and stamped the failure
    df, row = table(20, lambda r: (r['engine']['settings'].update(keep=5), r['s8'].update(verified=False, problems=['setting keep is 5, not 1000'])))
    assert row['s8_status'] == 'rejected' and row['s8_recorded_status'] == 'ok' and 'failed its verification when it was made' in row['s8_verification']
    assert row['s8_attempt_id'] and np.isnan(row['s8_train_contrib_err_media']) and pd.isna(row['s8_verdict_frozen']) and pd.isna(row['knots_equal'])
    assert pd.isna(row['s8_alloc_status']) and np.isnan(row['s8_runtime_timed_min']) and row['s8_runtime_min'] == 1.0
    assert summary.complete_passes(df) == 0 and len(summary.paired(df[df['seed_index'] <= 0])) == 0      # nothing of that pass is aggregated
    assert (df['s8_status'] == 'ok').sum() == 41 and df.iloc[20]['stored_status'] == 'ok'
    for change, reason in ((lambda r: r['s8']['code'].update(launch_sha256='m' * 16), 'launch_sha256 mmmmmmmmmmmmmmmm, the current code has llll'),
                           (lambda r: r.pop('s8'), 'no verification stamp'),
                           (lambda r: r['engine']['settings'].update(keep=5), 'setting keep is 5, not 1000'),
                           (lambda r: r['provenance'].update(dirty=True), 'uncommitted changes'),
                           (lambda r: r['run'].update(dataset='google-geo16-e01'), "the record's dataset is 'google-geo16-e01'"),
                           (lambda r: r['provenance'].update(observed_sha256='p' * 16), 'observed data pppppppppppppppp, not oooo')):
        df, row = table(41, change)                                                   # the last fit of the second pass
        assert row['s8_status'] == 'rejected' and reason in row['s8_verification'] and summary.complete_passes(df) == 1
        done = df[df['seed_index'] <= 1]
        assert len(done) == 21 and (summary.paired(done).set_index(['cell', 'subset']).xs('completed in both', level='subset')['n'] == 1).all()
    df, row = table(41, lambda r: r['run'].update(status='void_sleep'))               # a fit voided by sleep is not a measurement
    assert row['s8_status'] == 'void_sleep' and summary.complete_passes(df) == 1


def test_paired_summary():
    t = summary.paired(_frame(3)).set_index(['cell', 'subset'])
    cell = s8.CELLS[0][0]                                                             # stored figures 110, 120, 130; the rerun's half of them
    done, both = t.loc[(cell, 'completed in both')], t.loc[(cell, 'accepted in both, frozen rule')]
    assert done['n'] == 3 and done['train_contrib_err_media_stored'] == 120 and done['train_contrib_err_media_s8'] == 60
    assert done['train_contrib_err_media_diff'] == -60 and done['train_contrib_err_media_n'] == 3
    assert both['n'] == 1 and both['train_contrib_err_media_diff'] == -55
    assert done['s8_accepted_frozen'] == 1 and done['stored_accepted_suggested'] == 2 and done['s8_accepted_practitioner'] == 3
    assert done['s8_alloc_ok'] == 3 and done['knots_equal'] == 3
    assert done['runtime_timed_min_s8'] == 2.0 and done['runtime_timed_min_stored'] == 4.0 and done['runtime_timed_min_n'] == 3
    assert t.loc[(cell, 'accepted in both, suggested rule'), 'n'] == 2 and len(t) == 21 * 5
    failed = _frame(3)
    failed.loc[(failed['cell'] == cell) & (failed['seed_index'] == 2), ['s8_status', 's8_alloc_status']] = ['timeout', None]
    assert summary.paired(failed).set_index(['cell', 'subset']).loc[(cell, 'completed in both'), 'n'] == 2                 # a fit that did not complete has no pair


def test_paired_figures_of_a_metric_are_over_the_same_datasets():
    """An allocation step that failed on one side, or a time that is not a measurement, takes the
    whole pair out of that metric, so the three figures and their count describe the same datasets."""
    df, cell = _frame(3), s8.CELLS[0][0]
    mine = df['cell'] == cell
    df.loc[mine & (df['seed_index'] == 1), ['s8_alloc_regret_pct', 's8_alloc_status']] = [np.nan, 'failed']        # the rerun's allocation, dataset 1
    df.loc[mine & (df['seed_index'] == 3), 'stored_runtime_timed_min'] = np.nan                                    # a stored time flagged under D13
    row = summary.paired(df).set_index(['cell', 'subset']).loc[(cell, 'completed in both')]
    assert row['n'] == 3 and row['alloc_regret_pct_n'] == 2 and row['s8_alloc_ok'] == 2
    assert row['alloc_regret_pct_stored'] == 125 and row['alloc_regret_pct_s8'] == 62.5 and row['alloc_regret_pct_diff'] == -62.5      # datasets 2 and 3
    assert row['runtime_timed_min_n'] == 2 and row['runtime_timed_min_stored'] == 3.0 and row['runtime_timed_min_s8'] == 1.5           # datasets 1 and 2
    assert row['runtime_timed_min_diff'] == -1.5 and row['train_contrib_err_media_n'] == 3                                             # untouched metrics keep all three


def test_suggested_rule_summary():
    t = summary.suggested_rule(_frame(3)).set_index('cell')
    roster, further = s8.CELLS[0][0], s8.CELLS[10][0]
    assert t.loc[roster, 'own_rule'] == 'frozen' and t.loc[further, 'own_rule'] == 'practitioner'
    assert t.loc[roster, 'accepted_suggested'] == 2 and t.loc[roster, 'accepted_frozen'] == 1 and t.loc[roster, 'accepted_practitioner'] == 3
    assert t.loc[roster, 'train_contrib_err_media_suggested'] == 115 and t.loc[roster, 'train_contrib_err_media_suggested_n'] == 2      # datasets 1 and 2
    assert t.loc[roster, 'train_contrib_err_media_own'] == 110 and t.loc[roster, 'train_contrib_err_media_own_n'] == 1                  # dataset 1
    assert t.loc[further, 'train_contrib_err_media_own'] == 130 and t.loc[further, 'train_contrib_err_media_own_n'] == 3                # cell 10: 120, 130, 140


def test_abstract_statistics_and_too_few_fits():
    df = _frame(5)
    others = pd.DataFrame([{'family': f, 'profile': p, 'configuration': c, 'seed_index': k, 'practitioner': True, 'strict': k <= 4,
                            'error': 70.0 if c == 'pymc/national' else 200.0}
                           for f, p in summary.NATIONAL_PROFILES for c in summary.NATIONAL[1:] for k in range(1, 6)])
    df.loc[df['seed_index'] <= 4, ['s8_verdict_frozen', 'stored_verdict_frozen']] = 'accepted'
    a = summary.abstract(df, others).set_index(['statement', 'run', 'cell', 'rule'])
    i = [c for c, _, _ in s8.CELLS].index('meta/reference/meridian/national')
    meta = a.loc[('A', 'stored', 'meta/reference/meridian/national', 'practitioner')]
    assert meta['n'] == 5 and meta['media_bias_median'] == 130 + i and np.isclose(meta['times_truth'], 1 + (130 + i) / 100)
    assert a.loc[('A', 's8', 'meta/reference/meridian/national', 'practitioner'), 'media_bias_median'] == (130 + i) / 2
    j = [c for c, _, _ in s8.CELLS].index('google/reference/meridian/national')
    b = a.loc[('B', 'stored', 'google/reference', 'practitioner')]                    # Meridian 130 + j against 70 and 200
    assert b['n'] == 5 and b['lowest'] == 'pymc' and b['meridian_lower_than_pymc'] == 0 and b['meridian_lower_than_robyn'] == 5
    new = a.loc[('B', 's8', 'google/reference', 'practitioner')]                      # halved: 55.5 to 75.5, median 65.5, below 70 on three datasets
    assert j == 1 and new['lowest'] == 'meridian' and new['meridian_lower_than_pymc'] == 3
    assert np.isclose(new['meridian_minus_pymc_median'], (130 + j) / 2 - 70) and new['meridian_lower_than_robyn'] == 5
    assert a.loc[('B', 'stored', 'google/reference', 'strict'), 'n'] == 4             # the datasets all three accepted under the strict rule
    df.loc[(df['cell'] == 'meta/geo16/meridian/national') & (df['seed_index'] > 3), 's8_verdict_practitioner'] = 'unconverged'
    others.loc[(others['family'] == 'google') & (others['profile'] == 'geo16') & (others['seed_index'] > 3), 'strict'] = False
    few = summary.abstract(df, others).set_index(['statement', 'run', 'cell', 'rule'])
    for key in (('A', 's8', 'meta/geo16/meridian/national', 'practitioner'), ('B', 'stored', 'google/geo16', 'strict')):
        assert few.loc[key, 'n'] == 3 and few.loc[key, 'too_few'] and np.isnan(few.loc[key, ['media_bias_median', 'meridian_median']].astype(float)).all()
    assert not few.loc[('A', 'stored', 'meta/geo16/meridian/national', 'practitioner'), 'too_few']


def test_stored_fits_give_the_figures_d50_records():
    """The stored side of the abstract's statistics, computed by the summary code from the stored
    records, against the figures D50 wrote down before any fit; the paper's paired differences; and
    the stored fits whose time is not a measurement (D13)."""
    if not (REAL / 'sensitivity' / 'practitioner_fits.csv').exists():
        pytest.skip('the stored fits are in the results archive')
    study = load()
    df = summary.fits_table(study, allocation=False, rerun=False)
    assert len(df) == 210 and (df['stored_status'] == 'ok').all() and (df['s8_status'] == 'not run').all() and summary.complete_passes(df) == 0
    assert df['stored_diagnostics_from_same_verdict'].all()                          # S1's refits carry the frozen verdicts (D16)
    # the scorer and the truth in use give the study's own figures for the stored fits: the five training metrics, by name, on all 210
    # (the allocation metrics take half an hour; they are part of the independent recomputation D50 schedules)
    held = pd.read_csv(REAL / 'sensitivity' / 'practitioner_fits.csv')
    held = df.merge(held[(held['stage'] == 'eval') & (held['platform'] == 'meridian')], on=['cell', 'dataset'], validate='one_to_one')
    for metric in ('train_contrib_err_media', 'train_contrib_err_kpi', 'train_media_err_rel', 'train_media_err', 'train_misallocation'):
        difference = (held[f'stored_{metric}'].astype(float) - held[metric].astype(float)).abs()
        assert len(held) == 210 and difference.notna().all() and difference.max() < 1e-9, (metric, held.loc[difference.idxmax(), ['cell', 'dataset']].tolist())
    a = summary.abstract(df, summary._other_platforms(study))
    a = a[a['run'] == 'stored'].set_index(['statement', 'cell', 'rule'])
    meta = [(c, int(a.loc[('A', c, 'practitioner'), 'n']), round(float(a.loc[('A', c, 'practitioner'), 'media_bias_median']))) for c in summary.META_CELLS]
    assert [m[1:] for m in meta] == [(10, 242), (10, 266), (10, 234), (10, 165), (9, 170)]
    national = {f'{f}/{p}': [round(float(a.loc[('B', f'{f}/{p}', 'practitioner'), f'{x}_median']), 1) for x in ('meridian', 'pymc', 'robyn')]
                for f, p in summary.NATIONAL_PROFILES}
    assert national == {'google/reference': [59.1, 104.1, 58.6], 'google/media16': [56.6, 218.1, 79.0], 'google/geo16': [63.1, 98.9, 75.5],
                        'pymclabs/reference': [43.1, 23.3, 67.6], 'pymclabs/media16': [53.7, 32.6, 60.4], 'pymclabs/geo16': [51.4, 24.7, 66.3]}
    assert [a.loc[('B', f'{f}/{p}', 'practitioner'), 'lowest'] for f, p in summary.NATIONAL_PROFILES] == ['robyn', 'meridian', 'meridian', 'pymc', 'pymc', 'pymc']
    assert (a.xs('practitioner', level='rule').loc['B', 'n'] == 10).all()
    strict = a.loc[('B', 'google/media16', 'strict')]                                # the paper's Table of paired differences
    assert strict['n'] == 4 and strict['meridian_lower_than_pymc'] == 4 and strict['meridian_lower_than_robyn'] == 4
    assert round(float(strict['meridian_minus_pymc_median']), 1) == -149.4 and round(float(strict['meridian_minus_robyn_median']), 1) == -30.4
    assert [bool(a.loc[('B', f'{f}/{p}', 'strict'), 'too_few']) for f, p in summary.NATIONAL_PROFILES] == [True, False, True, True, False, False]
    roster = df[df['stored_in'] == 'frozen']
    assert int((roster['stored_verdict_frozen'] == 'accepted').sum()) == 64          # the frozen roster's count
    assert int((roster['stored_verdict_harmonized'] == 'accepted').sum()) == 68      # S1's outcome (D16)
    # ten of the frozen roster's 100 fits, and one of the others, have a time that is not a measurement: left out of every summary of fit time
    assert int(roster['stored_runtime_timed_min'].isna().sum()) == 10 and int(df['stored_runtime_timed_min'].isna().sum()) == 11
    assert df['stored_runtime_min'].notna().all()
    scorecard = pd.read_csv(REAL / 'scorecard.csv')
    scorecard = scorecard[(scorecard['stage'] == 'eval') & (scorecard['platform'] == 'meridian')].drop_duplicates(['cell', 'dataset'])
    flagged = set(map(tuple, scorecard[scorecard['runtime_flagged']][['cell', 'dataset']].to_numpy()))
    assert set(map(tuple, roster[roster['stored_runtime_timed_min'].isna()][['cell', 'dataset']].to_numpy())) == flagged       # the study's own flags


def test_a_formal_command_needs_the_code_at_the_top_of_its_own_repository(tmp_path, monkeypatch):
    """A copy of the code inside another repository, ignored there, gets that repository's commit from git and
    no change reported (s8.git_state asks git from the code's folder). The command line stops a formal command
    there; it lets one through at the top of a repository that tracks the code and the configurations."""
    from osstudy import __main__ as cli
    monkeypatch.delenv('GIT_DIR', raising=False)

    def git(folder, *args):
        subprocess.run(['git', '-C', str(folder), '-c', 'user.name=test', '-c', 'user.email=test@example.invalid',
                        '-c', 'commit.gpgsign=false', *args], check=True, capture_output=True)
    outer, code = tmp_path / 'outer', tmp_path / 'outer' / 'release' / 'code'
    (code / 'osstudy').mkdir(parents=True)
    (code / 'configs').mkdir()
    for f in s8.CHECK_FILES:
        (code / 'osstudy' / f).write_text('')
    (code / 'configs' / 'study.yaml').write_text('')
    (outer / '.gitignore').write_text('release/\n')
    git(outer, 'init', '-q')
    git(outer, 'add', '-A')
    git(outer, 'commit', '-q', '-m', 'the enclosing repository')
    assert subprocess.run(['git', '-C', str(code), 'status', '--porcelain', '--', 'osstudy', 'configs'], capture_output=True, text=True).stdout == ''
    assert 'inside the Git repository' in cli.s8_repository_problem(code)                 # git would have called it clean
    git(code, 'init', '-q')
    assert cli.s8_repository_problem(code).startswith('git tracks nothing in osstudy/ or configs/')
    git(code, 'add', '-A')
    git(code, 'commit', '-q', '-m', 'the code')
    assert cli.s8_repository_problem(code) is None
    (code / '.gitignore').write_text('configs/local.yaml\n__pycache__/\n')
    (code / 'configs' / 'local.yaml').write_text('')                                      # ignored: git status reports no change
    (code / 'osstudy' / '__pycache__').mkdir()
    (code / 'osstudy' / '__pycache__' / 's8.pyc').write_text('')
    assert subprocess.run(['git', '-C', str(code), 'status', '--porcelain', '--', 'osstudy', 'configs'], capture_output=True, text=True).stdout == ''
    assert "git does not track 1 files in osstudy/ or configs/, e.g. ['configs/local.yaml']" in cli.s8_repository_problem(code)
    (code / 'configs' / 'local.yaml').unlink()
    assert cli.s8_repository_problem(code) is None
    assert cli.s8_repository_problem(tmp_path / 'outer' / 'nowhere') is None             # git does not answer: S8's own check stops the command
    monkeypatch.setattr(cli, 's8_repository_problem', lambda: 'the problem')
    monkeypatch.setattr(s8, 'run_checks', lambda log: pytest.fail('the checks started'))
    with pytest.raises(SystemExit, match='s8 checks did not start: the problem'):
        cli.cmd_s8(SimpleNamespace(analysis='checks'))
