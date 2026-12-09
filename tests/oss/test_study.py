"""Fast tests of the oss_laptop_v1 study package: run with `.venv-oss/bin/python -m pytest tests/oss`.
Tests that run a generator or an engine in its own environment are marked slow."""
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from osstudy import allocation, audit, bundle, results, scoring, screen
from osstudy.config import ENVS, ROOT, Cell, Dataset, Fit, child_env, load
from osstudy.engines import _diag


@pytest.fixture()
def study(tmp_path, monkeypatch):
    for k, d in (('OSSTUDY_DATA', 'data'), ('OSSTUDY_TRUTH', 'truth'), ('OSSTUDY_RESULTS', 'results')):
        monkeypatch.setenv(k, str(tmp_path / d))
    return load()


def test_matrix_matches_the_protocol(study):
    cells = study.cells()
    assert len(cells) == 57 and len({c.key for c in cells}) == 57                 # section 5: 15 + 15 + 15 + 12
    by_profile = pd.Series([c.profile for c in cells]).value_counts().to_dict()
    assert by_profile == {'reference': 15, 'geo16': 15, 'media16': 15, 'product': 12}
    assert len(study.fits('dev')) == 114 and len(study.fits('eval')) == 570
    assert study.n_weeks == 156 and study.window_of_week().count('train') == 104 and study.window_of_week().count('test') == 26


def test_screen_order_is_balanced(study):
    cells = study.cells()
    first_family = {}
    for c in cells:
        first_family.setdefault(c.profile, c.family)
    assert list(first_family) == ['reference', 'media16', 'product', 'geo16']      # geographic scale last
    assert len(set(first_family.values())) == 3                                     # no family always first


def test_dataset_seeds_are_distinct(study):
    seeds = [study.dataset_seed(ds) for stage in ('dev', 'eval') for ds in study.datasets(stage)]
    assert len(seeds) == 144 and len(set(seeds)) == 144
    assert Dataset.parse('google-geo16-e07') == Dataset('google', 'geo16', 'eval', 7)


def _raw(study, ds, n_geos=2, channels=('ch01', 'ch02'), products=('all',)):
    weeks = study.weeks()
    rng = np.random.default_rng(0)
    rows, contribs = [], []
    for p in products:
        for g in [f'geo{i:02d}' for i in range(1, n_geos + 1)]:
            f = pd.DataFrame({'product': p, 'geography': g, 'date': weeks, 'kpi': rng.uniform(100, 200, len(weeks)),
                              'population': 1000.0})
            for ch in channels:
                f[f'm_{ch}'] = rng.uniform(0, 10, len(weeks))
                f[f's_{ch}'] = f[f'm_{ch}'] * 2
                contribs.append(pd.DataFrame({'product': p, 'geography': g, 'date': weeks, 'channel': ch,
                                              'contribution': f[f'm_{ch}'] * 3}))
            f['c_ctl01'] = rng.normal(size=len(weeks))
            rows.append(f)
    d = bundle.raw_dir(study, ds)
    d.mkdir(parents=True)
    pd.concat(rows).to_csv(d / 'panel.csv', index=False)
    pd.concat(contribs).to_csv(d / 'contributions.csv', index=False)
    params = {'seed': 1, 'products': list(products), 'channels': {p: {ch: {'media_unit': 'impressions'} for ch in channels} for p in products}}
    (d / 'params.json').write_text(json.dumps(params))


def test_bundles_withhold_kpi_and_reconcile(study):
    ds = Dataset('google', 'reference', 'dev', 1)
    _raw(study, ds)
    summary = bundle.write_bundles(ds, study)
    geo, nat = bundle.load_observed(ds.key, 'geo-brand', study), bundle.load_observed(ds.key, 'national-brand', study)
    for obs in (geo, nat):
        assert obs.frame.loc[obs.frame['window'] != 'train', 'kpi'].isna().all()       # no init or test KPI reaches an engine
        assert obs.frame.loc[obs.frame['window'] == 'train', 'kpi'].notna().all()
        assert len(obs.dates('init')) == 26 and len(obs.dates('train')) == 104 and len(obs.dates('test')) == 26
    assert np.isclose(geo.frame['m_ch01'].sum(), nat.frame['m_ch01'].sum())
    assert np.isclose(geo.window('train')['kpi'].sum(), nat.window('train')['kpi'].sum())
    tg = pd.read_csv(study.truth_dir / ds.key / 'geo-brand' / 'truth.csv')
    tn = pd.read_csv(study.truth_dir / ds.key / 'national-brand' / 'truth.csv')
    assert np.isclose(tg['contribution'].sum(), tn['contribution'].sum()) and set(tn['window']) == {'train', 'test'}
    ch = summary['total']['train']['channels']['ch01']
    assert np.isclose(ch['roi'], 1.5)                                                # contribution 3 x media, spend 2 x media


def _result(study, fit, engine, status='ok', runtime_s=60.0):
    return {'run': {'fit': fit.key, 'cell': fit.cell.key, 'dataset': fit.dataset.key, 'stage': fit.dataset.stage, 'status': status,
                    'error': None if status == 'ok' else status, 'runtime_s': runtime_s, 'peak_rss_gib': 1.0, 'cpu_cores_used': 2.0,
                    'attempt_id': 'a' * 32}, 'engine': engine}


def _engine(study, ds, view, scale=1.0, bayes=True, **diag):
    truth = pd.read_csv(study.truth_dir / ds.key / view / 'truth.csv')
    actual = pd.read_csv(study.truth_dir / ds.key / view / 'actual.csv')
    cells = [{'product': r['product'], 'geography': r['geography'], 'channel': r['channel'], 'window': r['window'],
              'contribution': r['contribution'] * scale, 'lo': r['contribution'] * scale * 0.9, 'hi': r['contribution'] * scale * 1.1}
             for r in truth.to_dict('records')]
    tot = truth.groupby(['product', 'channel', 'window'])['contribution'].sum().reset_index()
    totals = [{'product': r['product'], 'channel': r['channel'], 'window': r['window'], 'contribution': r['contribution'] * scale,
               'lo': r['contribution'] * scale * 0.9, 'hi': r['contribution'] * scale * 1.1} for r in tot.to_dict('records')]
    fitted = [{'product': r['product'], 'geography': r['geography'], 'window': r['window'], 'date': r['date'], 'fitted': r['kpi'] * 1.1}
              for r in actual[actual['window'] != 'init'].to_dict('records')]
    d = {'bayesian': bayes, 'rhat_max': 1.005, 'ess_bulk_min': 900, 'ess_tail_min': 800, 'divergences': 0, 'finite': True}
    d.update(diag)
    return {'status': 'ok', 'cells': cells, 'totals': totals, 'fitted': fitted, 'diagnostics': d}


def test_scoring_recovers_a_perfect_and_a_scaled_estimate(study):
    ds = Dataset('google', 'reference', 'dev', 1)
    _raw(study, ds)
    bundle.write_bundles(ds, study)
    fit = Fit(Cell('google', 'reference', 'meridian/geo'), ds)
    perfect = scoring.score_fit(study, fit, _result(study, fit, _engine(study, ds, 'geo-brand')))
    assert perfect['train_contrib_err_media'] < 1e-9 and perfect['train_roi_mdape'] < 1e-9 and perfect['train_misallocation'] < 1e-9
    assert perfect['train_geo_contrib_err_media'] < 1e-9 and perfect['train_coverage'] == 100 and perfect['test_geo_coverage'] == 100
    assert np.isclose(perfect['test_mape'], 10) and np.isclose(perfect['train_geo_mape'], 10)
    double = scoring.score_fit(study, fit, _result(study, fit, _engine(study, ds, 'geo-brand', scale=2.0)))
    assert np.isclose(double['train_contrib_err_media'], 100) and np.isclose(double['train_roi_mdape'], 100)
    assert double['train_misallocation'] < 1e-9 and double['train_coverage'] == 0        # shares right, level and intervals wrong
    assert double['train_media_err'] > 0


def test_acceptance_checks_cell_contributions(study, tmp_path):
    """A non-finite per-cell contribution (what the geographic metrics read) fails the fit, like a
    non-finite total; and provenance records the configuration the supplied study was loaded from."""
    from osstudy.config import Study
    ds = Dataset('google', 'reference', 'dev', 1)
    _raw(study, ds)
    bundle.write_bundles(ds, study)
    fit = Fit(Cell('google', 'reference', 'meridian/geo'), ds)
    good = _engine(study, ds, 'geo-brand')
    assert results.verdict(study, _result(study, fit, good))[0] == 'accepted'
    for bad in (float('nan'), float('inf'), -float('inf'), None):
        eng = json.loads(json.dumps(good))
        eng['cells'][3]['contribution'] = bad
        v, why = results.verdict(study, _result(study, fit, eng))
        assert v == 'failed_checks' and 'non-finite' in why, bad
    eng = json.loads(json.dumps(good))
    eng['cells'] = []
    assert results.verdict(study, _result(study, fit, eng))[0] == 'failed_checks'
    for table, field in (('cells', 'contribution'), ('totals', 'contribution'), ('fitted', 'fitted')):
        eng = json.loads(json.dumps(good))
        del eng[table][0][field]                                                           # absent field: fails, never raises
        v, why = results.verdict(study, _result(study, fit, eng))
        assert v == 'failed_checks' and 'non-finite' in why, (table, field)
    other = tmp_path / 'other.yaml'
    other.write_text(study.path.read_text() + '\n# a different file\n')
    prov = results.provenance(Study(study.raw, other), fit)
    assert prov['config_sha256'] == results.sha256_files(other)[:16] != results.sha256_files(study.path)[:16]
    assert results.provenance(study, fit)['config_sha256'] == results.sha256_files(study.path)[:16]


def _fit_runner(study, monkeypatch, child_code: str, timeout_min: float):
    """run_fit on a toy dataset with the engine replaced by a Python child running `child_code`
    (the output path is the command's last argument, as for a real adapter); returns (fit, the
    study with that deadline, the Popen objects started, a setter for the next child's code)."""
    import sys
    from osstudy import runner
    from osstudy.config import Study
    ds = Dataset('google', 'reference', 'dev', 1)
    _raw(study, ds)
    bundle.write_bundles(ds, study)
    raw = json.loads(json.dumps(study.raw))
    raw['execution']['timeout_min'] = timeout_min
    s = Study(raw, study.path)
    started, state = [], {'code': child_code}
    real_popen = runner.subprocess.Popen

    def popen(cmd, **kw):
        if not (len(cmd) > 2 and cmd[1] == '-m' and str(cmd[2]).startswith('osstudy.engines.')):
            return real_popen(cmd, **kw)                                                  # the machine probes (uname ...) run as they are
        proc = real_popen([sys.executable, '-c', state['code'], cmd[-1]], **kw)
        started.append(proc)
        return proc
    monkeypatch.setattr(runner.subprocess, 'Popen', popen)
    monkeypatch.setattr(runner, 'wait_for_quiet', lambda *a, **k: 0.0)
    return Fit(Cell('google', 'reference', 'pymc/national'), ds), s, started, lambda code: state.__setitem__('code', code)


def test_runner_kills_the_engine_and_records_the_attempt_when_interrupted(study, monkeypatch):
    """Ctrl-C in the runner must not leave the engine running in its own session; the attempt and
    its machine time are recorded, the result is not stored as the fit's, the interrupt propagates."""
    from osstudy import runner
    fit, s, started, _ = _fit_runner(study, monkeypatch, 'import time; time.sleep(60)', timeout_min=5)
    calls = []

    def interrupt(ps):
        calls.append(1)
        raise KeyboardInterrupt
    monkeypatch.setattr(runner, '_tree_rss', interrupt)
    with pytest.raises(KeyboardInterrupt):
        runner.run_fit(fit, s)
    assert calls and started[0].poll() is not None and started[0].returncode < 0        # killed, reaped
    lines = results.read_jsonl(s.results_dir / 'attempts.jsonl')
    assert len(lines) == 1 and lines[0]['status'] == 'interrupted' and lines[0]['verdict'] == 'interrupted'
    assert results.ledger_hours(s)['development'] > 0
    assert not results.fit_path(s, fit).exists()                                        # not a measurement
    rec = json.loads((results.attempt_dir(s, lines[0]['attempt_id']) / 'result.json').read_text())
    assert rec['run']['status'] == 'interrupted' and rec['engine'] is None and 'KeyboardInterrupt' in rec['run']['error']


def test_runner_enforces_the_deadline_on_a_child_that_exits_during_the_final_wait(study, monkeypatch):
    """A child that would exit after the deadline but within the sampling interval is a timeout,
    not an accepted fit: the wait is bounded by the remaining deadline."""
    from osstudy import runner
    fit, s, started, _ = _fit_runner(study, monkeypatch, 'import time; time.sleep(0.25)', timeout_min=0.001)  # 0.06 s deadline
    res = runner.run_fit(fit, s)
    assert res['run']['status'] == 'timeout' and ('deadline' in res['run']['error'] or 'no result after' in res['run']['error'])
    assert res['run']['runtime_monotonic_s'] < 0.25                                       # killed at the deadline, not after the sleep
    assert started[0].poll() is not None
    assert results.verdict(s, res)[0] == 'timeout'


def _worker_pid(output_path: str) -> int:
    return int(Path(output_path + '.pid').read_text())


def _gone(pid: int) -> bool:
    import psutil
    return not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE


def test_runner_kills_workers_that_outlive_the_adapter(study, monkeypatch):
    """A worker of the adapter's process group survives the adapter: killed when the adapter exits
    (normal path), and killed by the interruption handler whether or not the adapter is still alive."""
    from osstudy import runner
    spawn = ('import subprocess, sys, pathlib; w = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]); '
             'pathlib.Path(sys.argv[-1] + ".pid").write_text(str(w.pid))')
    fit, s, started, set_code = _fit_runner(study, monkeypatch, spawn, timeout_min=5)   # exits at once, no output
    res = runner.run_fit(fit, s)
    assert res['run']['status'] == 'adapter_error' and _gone(_worker_pid(started[0].args[-1]))
    set_code(spawn + '; import time; time.sleep(60)')                                   # adapter alive with its worker
    monkeypatch.setattr(runner, '_tree_rss', lambda ps: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        runner.run_fit(fit, s)
    assert started[1].poll() is not None and _gone(_worker_pid(started[1].args[-1]))


def test_runner_records_failed_attempts_of_every_kind(study, monkeypatch):
    """Memory kill, missing output, failed adapter status and a non-object output each end as a
    recorded attempt with the right status; none raises."""
    from osstudy import runner
    fit, s, started, set_code = _fit_runner(study, monkeypatch, 'import time; time.sleep(30)', timeout_min=5)
    s.raw['execution']['memory_stop_gib'] = 1e-9
    assert runner.run_fit(fit, s)['run']['status'] == 'memory'
    s.raw['execution']['memory_stop_gib'] = 24
    for code, expected in (('pass', 'adapter_error'),                                                             # no output written
                           ('import sys; open(sys.argv[-1], "w").write(\'{"status": "error", "error": "boom"}\')', 'adapter_error'),
                           ('import sys; open(sys.argv[-1], "w").write("[]")', 'adapter_error')):                  # a JSON list
        set_code(code)
        res = runner.run_fit(fit, s)
        assert res['run']['status'] == expected, (code, res['run']['error'])
    assert all(p.poll() is not None for p in started)
    lines = results.read_jsonl(s.results_dir / 'attempts.jsonl')
    assert [l['status'] for l in lines] == ['memory', 'adapter_error', 'adapter_error', 'adapter_error']
    assert 'JSON list' in lines[-1]['why'] and 'boom' in lines[-2]['why'] and 'without writing' in lines[-3]['why']
    assert results.ledger_hours(s)['development'] > 0


def test_runner_stops_a_fit_that_straddles_a_sleep(study, monkeypatch):
    """A wall-versus-monotonic gap seen while the fit runs kills it at once as void_sleep."""
    from osstudy import runner
    fit, s, started, _ = _fit_runner(study, monkeypatch, 'import time; time.sleep(60)', timeout_min=5)
    real_time = runner.time.time
    jump = {'by': 0.0}
    monkeypatch.setattr(runner.time, 'time', lambda: real_time() + jump['by'])
    monkeypatch.setattr(runner, '_tree_rss', lambda ps: jump.__setitem__('by', 30.0) or 0)        # the first sample: the clock jumped
    res = runner.run_fit(fit, s)
    assert res['run']['status'] == 'void_sleep' and res['run']['slept_s'] >= 29 and res['run']['runtime_monotonic_s'] < 10
    assert started[0].poll() is not None


def test_scoring_requires_complete_predictions_and_matching_channels(study):
    """A missing geography, a duplicate fitted row, an unexpected cell and an extra channel each
    fail the scoring instead of scoring the remainder; the complete input keeps its metrics."""
    ds = Dataset('google', 'reference', 'dev', 1)
    _raw(study, ds)
    bundle.write_bundles(ds, study)
    fit = Fit(Cell('google', 'reference', 'meridian/geo'), ds)
    good = _engine(study, ds, 'geo-brand')
    perfect = scoring.score_fit(study, fit, _result(study, fit, good))
    assert np.isclose(perfect['train_geo_mape'], 10) and perfect['train_contrib_err_media'] < 1e-9

    def scored(change):
        eng = json.loads(json.dumps(good))
        change(eng)
        return scoring.score_fit(study, fit, _result(study, fit, eng))
    with pytest.raises(ValueError, match='1[0-9]+ missing'):                               # one geography's weeks gone
        scored(lambda e: e.__setitem__('fitted', [r for r in e['fitted'] if r['geography'] != 'geo01']))
    with pytest.raises(ValueError, match='fitted.*1 duplicate rows'):
        scored(lambda e: e['fitted'].append(dict(e['fitted'][0])))
    with pytest.raises(ValueError, match='1 unexpected'):
        scored(lambda e: e['fitted'].append({**e['fitted'][0], 'geography': 'geo99'}))
    with pytest.raises(ValueError, match='1 unexpected'):                                 # an extra channel in the totals
        scored(lambda e: e['totals'].append({**e['totals'][0], 'channel': 'ch99', 'contribution': 1e6}))
    with pytest.raises(ValueError, match='1 unexpected'):                                 # ... or in the cells
        scored(lambda e: e['cells'].append({**e['cells'][0], 'channel': 'ch99', 'contribution': 1e6}))
    with pytest.raises(ValueError, match='missing'):
        scored(lambda e: e.__setitem__('totals', [r for r in e['totals'] if r['channel'] != 'ch01']))
    with pytest.raises(Exception, match='one-to-one|uplicate'):                            # a duplicated channel row
        scored(lambda e: e['totals'].append(dict(e['totals'][0])))
    for table in ('fitted', 'totals', 'cells'):                                             # a product the truth does not have
        with pytest.raises(ValueError, match=f'{table}.*unexpected'):
            scored(lambda e, t=table: e[t].append({**e[t][0], 'product': 'ghost'}))
    again = scoring.score_fit(study, fit, _result(study, fit, good))
    assert again.keys() == perfect.keys() and all(np.isclose(again[k], perfect[k], equal_nan=True) for k in perfect)   # unchanged


def test_coverage_counts_the_rosters_variant_only(study):
    results.write_json(screen.roster_path(study), {'cells': ['google/reference/meridian/national', 'google/reference/pymc/national'],
                                                   'variants': {'google/reference/meridian/national': 'repair'}})
    rows = []
    for cell, variant, n in (('google/reference/meridian/national', 'repair', 10), ('google/reference/meridian/national', 'base', 10),
                             ('google/reference/pymc/national', 'base', 7), ('google/reference/pymc/national', 'repair', 2)):
        rows += [{'cell': cell, 'stage': 'eval', 'settings_variant': variant, 'verdict': 'accepted', 'dataset': f'd{k}'} for k in range(n)]
    cov = scoring.coverage(study, pd.DataFrame(rows)).set_index('cell')
    m, p = cov.loc['google/reference/meridian/national'], cov.loc['google/reference/pymc/national']
    assert m['eval_variant'] == 'repair' and m['eval_accepted'] == 10 and m['eval_unattempted'] == 0 and m['eval_other_variant_fits'] == 10
    assert p['eval_variant'] == 'base' and p['eval_accepted'] == 7 and p['eval_unattempted'] == 3 and p['eval_other_variant_fits'] == 2
    assert (cov['eval_unattempted'] >= 0).all() and (cov['eval_accepted'] <= cov['eval_planned']).all()


def test_acceptance_is_strict(study):
    ds = Dataset('google', 'reference', 'dev', 1)
    _raw(study, ds)
    bundle.write_bundles(ds, study)
    fit = Fit(Cell('google', 'reference', 'meridian/geo'), ds)
    ok = lambda **d: results.verdict(study, _result(study, fit, _engine(study, ds, 'geo-brand', **d)))[0]
    assert ok() == 'accepted'
    assert ok(divergences=1) == 'unconverged'                 # a single divergent transition fails the fit
    assert ok(rhat_max=1.011) == 'unconverged' and ok(ess_bulk_min=399) == 'unconverged' and ok(ess_tail_min=399) == 'unconverged'
    assert ok(rhat_max=None) == 'unconverged' and ok(finite=False) == 'unconverged'      # missing diagnostics fail
    assert ok(models={'p1': {'rhat_max': 1.0, 'ess_bulk_min': 500, 'ess_tail_min': 500, 'divergences': 0, 'finite': True},
                      'p2': {'rhat_max': 1.2, 'ess_bulk_min': 500, 'ess_tail_min': 500, 'divergences': 0, 'finite': True}}) == 'unconverged'
    robyn = _engine(study, ds, 'geo-brand', bayes=False, reconstruction_max_dev=1e-9)
    assert results.verdict(study, _result(study, fit, robyn))[0] == 'accepted'
    robyn['diagnostics']['reconstruction_max_dev'] = 1e-3
    assert results.verdict(study, _result(study, fit, robyn))[0] == 'failed_checks'
    assert results.verdict(study, _result(study, fit, None, status='timeout'))[0] == 'timeout'


def test_practitioner_policy(study):
    from osstudy import sensitivity
    ds = Dataset('google', 'reference', 'dev', 1)
    _raw(study, ds)
    bundle.write_bundles(ds, study)
    fit = Fit(Cell('google', 'reference', 'meridian/geo'), ds)
    v = lambda policy, bayes=True, **d: sensitivity.verdict(study, _result(study, fit, _engine(study, ds, 'geo-brand', bayes=bayes, **d)), policy)[0]
    assert v('practitioner', rhat_max=1.15, ess_bulk_min=50, divergences=7) == 'accepted'      # R-hat < 1.2; ESS, divergences not used
    assert v('frozen', rhat_max=1.15, ess_bulk_min=50, divergences=7) == 'unconverged'
    assert v('practitioner', rhat_max=1.2) == 'unconverged' and v('practitioner', finite=False) == 'unconverged'
    assert v('practitioner', models={'p1': {'rhat_max': 1.1, 'finite': True}, 'p2': {'rhat_max': 1.3, 'finite': True}}) == 'unconverged'
    assert v('practitioner', bayes=False, reconstruction_max_dev=1e-3) == 'failed_checks'           # Robyn: unchanged


def test_sensitivity_sleep_voided_fits_stop_without_a_decision(study, monkeypatch):
    """Three attempts voided by sleep: the fit helper returns None (as for the budget), the
    harmonized re-screen stops without persisting a decision, and a later run fits again."""
    from osstudy import runner, sensitivity
    ds = Dataset('google', 'reference', 'dev', 1)
    _raw(study, ds)
    bundle.write_bundles(ds, study)
    cell = Cell('google', 'reference', 'meridian/geo')
    fit = Fit(cell, ds)
    calls = {'n': 0}

    def fake_run_fit(f, s, **kw):
        calls['n'] += 1
        return _result(s, f, None, status='void_sleep') if calls['n'] <= 3 else _result(s, f, _engine(s, ds, 'geo-brand'))
    monkeypatch.setattr(runner, 'run_fit', fake_run_fit)
    monkeypatch.setattr(runner, 'wait_for_quiet', lambda *a, **k: 0.0)
    monkeypatch.setattr(sensitivity, '_budget_allows', lambda s: (True, None))
    assert sensitivity._fit(study, fit, None, lambda *a: None) is None and calls['n'] == 3
    assert sensitivity._fit(study, fit, None, lambda *a: None)['run']['status'] == 'ok'     # the next run measures
    # the harmonized re-screen: one Meridian cell the frozen screen rejected, in the s1 tree of this study
    calls['n'] = 0
    frozen = study.results_dir                                                           # the test study's tree plays the frozen one
    monkeypatch.setattr(sensitivity, 'FROZEN_RESULTS', frozen.parent)
    monkeypatch.setattr(sensitivity, 'load', lambda: study)
    results.write_json(frozen / 'screen.json', {c.key: {'decision': 'rejected' if c.key == cell.key else 'admitted'} for c in study.cells()})
    results.write_json(frozen / 'freeze.json', {'roster': {'cells': [], 'variants': {}}})
    decisions = sensitivity.run_screen(log=lambda *a: None)
    harmonized = frozen / 'sensitivity' / 's1' / study.version / 'screen_harmonized.json'
    assert cell.key not in decisions and not harmonized.exists()                        # stopped: nothing persisted for the cell
    assert calls['n'] == 3
    decisions = sensitivity.run_screen(log=lambda *a: None)                              # resumed: measured, decided
    record = decisions[cell.key]
    assert calls['n'] > 3 and harmonized.exists() and record['decision'] in ('admitted', 'costly', 'rejected')
    pilots = [p for t in record['tried'] for p in t['pilots']]
    assert pilots and all(p['verdict'] != 'void_sleep' and '_minutes' not in p for p in pilots)   # measured pilots only, rounded field only


def test_sensitivity_reports_survive_empty_s1_and_all_zero_s5_groups():
    from osstudy import sensitivity
    key = ['cell', 'dataset', 'settings_variant']
    fev = pd.DataFrame([{'cell': 'c', 'dataset': 'd1', 'settings_variant': 'base', 'verdict': 'accepted',
                         'train_contrib_err_media': 10.0, 'rhat_max': 1.0}])
    only_timeouts = pd.DataFrame([{'cell': 'c', 'dataset': 'd1', 'settings_variant': 'base', 'stage': 'eval', 'status': 'timeout',
                                   'verdict_frozen_policy': 'timeout'}])                  # no contribution-error column at all
    refit, same, dev = sensitivity._s1_against_frozen(only_timeouts, fev, key)
    assert len(refit) == 1 and same == 0 and len(dev) == 0
    scored = only_timeouts.assign(train_contrib_err_media=12.5, verdict_frozen_policy='accepted')
    refit, same, dev = sensitivity._s1_against_frozen(scored, fev, key)
    assert same == 1 and list(dev) == [2.5]
    cv = pd.DataFrame([{'family': 'google', 'configuration': 'a', 'zero': False, 'bend': 0.6, 'truth_bend': 0.5},
                       {'family': 'google', 'configuration': 'a', 'zero': True, 'bend': np.nan, 'truth_bend': 0.5},
                       {'family': 'meta', 'configuration': 'b', 'zero': True, 'bend': np.nan, 'truth_bend': 0.9},
                       {'family': 'meta', 'configuration': 'b', 'zero': True, 'bend': np.nan, 'truth_bend': 0.9}])
    shape = sensitivity._s5_shape(cv).set_index(['family', 'configuration'])
    assert list(shape.index) == [('google', 'a'), ('meta', 'b')]                           # the all-zero group keeps its row
    assert shape.loc[('google', 'a'), 'curves'] == 2 and shape.loc[('google', 'a'), 'zero'] == 1 and shape.loc[('google', 'a'), 'bend_median'] == 0.6
    assert shape.loc[('meta', 'b'), 'curves'] == 2 and shape.loc[('meta', 'b'), 'zero'] == 2 and np.isnan(shape.loc[('meta', 'b'), 'bend_median'])


def test_screen_decisions(study):
    ds = Dataset('google', 'reference', 'dev', 1)
    _raw(study, ds)
    bundle.write_bundles(ds, study)
    cell = Cell('google', 'reference', 'meridian/geo')
    fit = Fit(cell, ds)
    good = lambda minutes: _result(study, fit, _engine(study, ds, 'geo-brand'), runtime_s=60 * minutes)
    assert screen.decide(study, cell, [good(3), good(5)])['decision'] == 'admitted'
    costly = screen.decide(study, cell, [good(8), good(14)])
    assert costly['decision'] == 'costly' and costly['slower_runtime_min'] == 14         # mean 11 min: usable, not expanded
    assert screen.decide(study, cell, [good(3), _result(study, fit, None, status='timeout', runtime_s=1800)])['category'] == 'timeout'
    bad = _result(study, fit, _engine(study, ds, 'geo-brand', divergences=3))
    assert screen.decide(study, cell, [bad])['category'] == 'unconverged'              # early rejection after one pilot
    assert screen.decide(study, cell, [good(3), None])['decision'] == 'budget_limited'
    boundary = screen.decide(study, cell, [good(600.02 / 60), good(600.02 / 60)])       # 10.0003 min: over the 10 min boundary
    assert boundary['decision'] == 'costly' and boundary['mean_runtime_min'] == 10.0     # compared unrounded, reported rounded
    assert screen.decide(study, cell, [good(599.98 / 60), good(600.0 / 60)])['decision'] == 'admitted'
    voided = _result(study, fit, None, status='void_sleep')
    pending = screen.decide(study, cell, [good(3), voided])
    assert pending['decision'] == 'pending' and 'voided by sleep' in pending['reason'] and len(pending['evidence']) == 1
    assert screen.decide(study, cell, [voided])['decision'] == 'pending'                 # never a rejection


def test_sleep_voided_pilots_leave_the_cell_pending_and_resumable(study, monkeypatch):
    """Three attempts voided by sleep: the cell's decision is pending, persisted as such, and the
    next run of the screen fits it again; the freeze refuses a pending cell."""
    from osstudy import freeze, runner
    ds = Dataset('google', 'reference', 'dev', 1)
    _raw(study, ds)
    bundle.write_bundles(ds, study)
    cell = Cell('google', 'reference', 'meridian/geo')
    fit = Fit(cell, ds)
    calls = {'n': 0}

    def fake_run_fit(f, s, **kw):
        calls['n'] += 1
        res = _result(s, f, None, status='void_sleep') if calls['n'] <= 3 else _result(s, f, _engine(s, ds, 'geo-brand'))
        results.write_json(results.fit_path(s, f), res)
        return res
    monkeypatch.setattr(runner, 'run_fit', fake_run_fit)
    monkeypatch.setattr(screen, 'dataset_admitted', lambda s, d: (True, None))
    monkeypatch.setattr(results, 'budget_allows', lambda s, stage: (True, None))
    d = screen.run_screen(study, only=[cell.key], log=lambda *a: None)[cell.key]
    assert calls['n'] == 3 and d['decision'] == 'pending'
    assert screen.read_screen(study)[cell.key]['decision'] == 'pending'
    d = screen.run_screen(study, only=[cell.key], log=lambda *a: None)[cell.key]         # resumed: fits again
    assert calls['n'] > 3 and d['decision'] in ('admitted', 'costly', 'budget_limited')


def test_pending_decisions_block_the_repair_and_the_freeze(study, monkeypatch):
    """With every other cell decided, one pending screen decision stops the repair (it would spend
    the shared development allowance) and the freeze; a pending repair decision stops the freeze."""
    from osstudy import freeze
    cells = study.cells()
    done = {c.key: {'cell': c.key, 'decision': 'rejected', 'category': 'unconverged', 'reason': 'x', 'evidence': [],
                    'settings_variant': 'base'} for c in cells}
    eligible = next(c.key for c in cells if c.platform in study.repair_settings)
    other = next(c.key for c in cells if c.key != eligible)
    repairs = {k: {**v, 'settings_variant': screen.REPAIR} for k, v in done.items() if screen.repair_eligible(study, v)}
    results.write_json(screen.screen_path(study), done)
    results.write_json(screen.repair_path(study), repairs)
    monkeypatch.setattr(freeze, 'write_locks', lambda s: [])                           # no environments in the test
    monkeypatch.setattr(freeze, 'adapter_settings', lambda s: {})
    assert freeze.write_freeze(study)['version'] == study.version                        # every cell decided: the freeze proceeds
    freeze.freeze_path(study).unlink()
    results.write_json(screen.screen_path(study), {**done, other: {**done[other], 'decision': 'pending', 'category': 'pending'}})
    with pytest.raises(SystemExit, match='no screening decision'):
        screen.run_repair(study, only=[eligible], log=lambda *a: None)                  # even though `eligible` is decided
    with pytest.raises(SystemExit, match='no screening decision'):
        freeze.write_freeze(study)
    results.write_json(screen.screen_path(study), done)
    results.write_json(screen.repair_path(study), {**repairs, eligible: {**repairs[eligible], 'decision': 'pending', 'category': 'pending'}})
    with pytest.raises(SystemExit, match='no repair decision'):
        freeze.write_freeze(study)


def test_repaired_configuration(study):
    cell = Cell('google', 'reference', 'meridian/geo')
    ds = Dataset('google', 'reference', 'dev', 1)
    base, rep = Fit(cell, ds), Fit(cell, ds, 'repair')
    assert results.fit_path(study, base) != results.fit_path(study, rep) and base.key != rep.key   # never overwrites the pilot
    assert study.variant_settings('meridian', 'base') == {} and study.variant_settings('meridian', 'repair') == {'keep': 2000}
    assert study.variant_settings('pymc', 'repair') == {'draws': 2000} and study.variant_settings('robyn', 'repair') == {}
    unconverged = {'cell': cell.key, 'decision': 'rejected', 'category': 'unconverged', 'reason': 'R-hat', 'evidence': []}
    timeout = {**unconverged, 'cell': 'google/reference/pymc/geo', 'category': 'timeout'}
    robyn = {**unconverged, 'cell': 'google/reference/robyn/national', 'category': 'failed_checks'}
    assert screen.repair_eligible(study, unconverged)
    assert not screen.repair_eligible(study, timeout) and not screen.repair_eligible(study, robyn)   # more draws cannot help
    results.write_json(screen.screen_path(study), {cell.key: unconverged, timeout['cell']: timeout})
    assert screen.effective_decisions(study)[cell.key]['settings_variant'] == 'base'
    results.write_json(screen.repair_path(study), {cell.key: {**unconverged, 'decision': 'budget_limited', 'reason': 'budget'}})
    eff = screen.effective_decisions(study)[cell.key]
    assert eff['decision'] == 'rejected' and eff['settings_variant'] == 'base' and eff['repair_decision'] == 'budget_limited'
    results.write_json(screen.repair_path(study), {cell.key: {**unconverged, 'decision': 'admitted', 'category': 'admitted',
                                                              'reason': 'both pilots accepted', 'slower_runtime_min': 4.0}})
    eff = screen.effective_decisions(study)[cell.key]
    assert eff['decision'] == 'admitted' and eff['settings_variant'] == 'repair' and eff['screen_decision'] == 'rejected'
    assert screen.read_screen(study)[cell.key]['decision'] == 'rejected'                       # the screen's record is kept
    from osstudy.config import Study
    raw = json.loads(json.dumps(study.raw))
    raw['allocation']['forecast_overhead_min'] = {'meridian/geo': 0.5}
    roster = screen.forecast_roster(Study(raw, study.path))
    assert roster['cells'] == [cell.key] and roster['variants'] == {cell.key: 'repair'}
    assert roster['allocation_overhead_min'] == {cell.key: 1.0}                          # doubled kept draws, doubled passes


def test_repair_settings_must_name_engine_settings(study):
    from osstudy import config
    raw = json.loads(json.dumps(study.raw))
    raw['repair']['settings']['meridian'] = {'n_keep': 2000}
    with pytest.raises(ValueError, match='repair'):
        config._validate(raw)


def _pymclabs_toy(study, ds, n_geos=2):
    """A draw in the PyMC Labs layout whose contributions follow the family's response exactly."""
    weeks = study.weeks()
    rng = np.random.default_rng(5)
    chans = {'ch01': (0.6, 4, 0.4, 1.0, 3.0), 'ch02': (0.2, 4, 0.8, 2.0, 1.0), 'ch03': (0.4, 4, 0.3, 1.2, 2.0)}
    params = {'channels': {'all': {ch: {'adstock': {'alpha': a, 'l_max': l}, 'saturation': {'kappa': k, 'slope': s},
                                        'base_effectiveness': b, 'scale': 100.0} for ch, (a, l, k, s, b) in chans.items()}}}
    params['channels']['all']['_run'] = {}
    rows, contribs = [], []
    for g in [f'geo{i:02d}' for i in range(1, n_geos + 1)]:
        f = pd.DataFrame({'product': 'all', 'geography': g, 'date': weeks, 'kpi': 0.0, 'population': np.nan})
        for ch, (a, l, k, s, b) in chans.items():
            x = rng.uniform(0, 10, len(weeks)) * rng.uniform(0.5, 2)
            f[f'm_{ch}'] = f[f's_{ch}'] = x
            c = b * 100.0 * audit._hill(audit._geometric_adstock_unnormalised(x / x.max(), a, l), k, s)
            f['kpi'] += c
            contribs.append(pd.DataFrame({'product': 'all', 'geography': g, 'date': weeks, 'channel': ch, 'contribution': c}))
        f['kpi'] += 1000.0
        rows.append(f)
    d = bundle.raw_dir(study, ds)
    d.mkdir(parents=True)
    pd.concat(rows).to_csv(d / 'panel.csv', index=False, float_format='%.10g')
    pd.concat(contribs).to_csv(d / 'contributions.csv', index=False, float_format='%.10g')
    (d / 'params.json').write_text(json.dumps(params))


def test_allocation_optimizer_is_exact_and_spends_the_budget():
    import itertools
    rng = np.random.default_rng(3)
    g = allocation.grid([0.5, 1.5, 0.05])
    for _ in range(40):
        spend = rng.uniform(0.2, 3, 3)
        curves = np.array([rng.uniform(1, 5) * g ** rng.uniform(1, 3) / (g ** rng.uniform(1, 3) + rng.uniform(0.3, 2)) for _ in range(3)])
        m = allocation.optimize(g, curves, spend, (0.5, 1.5), 40)
        assert np.isclose((m * spend).sum(), spend.sum()) and m.min() >= 0.5 - 1e-12 and m.max() <= 1.5 + 1e-12
        u = spend.sum() / 40
        val = lambda mm: sum(np.interp(mm[c], g, curves[c]) for c in range(3))
        ranges = [range(int(np.ceil(0.5 * s / u - 1e-9)), int(np.floor(1.5 * s / u + 1e-9)) + 1) for s in spend]
        best = max(val(np.array(k) * u / spend) for k in itertools.product(*ranges) if sum(k) == 40)
        assert val(m) >= best - 1e-12                                                   # the exact optimum of the units


def test_allocation_tie_breaking_prefers_the_existing_plan_only_among_ties():
    """Two channels with identically zero curves tie on every split of the budget between them: the
    frozen convention keeps the first plan found, 'nearest' the tied plan that moves the least
    spend; where nothing ties the two conventions agree (decisions.md D20)."""
    import itertools
    g = allocation.grid([0.5, 1.5, 0.05])
    spend = np.array([1.0, 1.0, 1.0, 1.0])
    # channel 0 wants its upper bound, channel 1 peaks at 1.0, so 1.5 units of budget are left for the two
    # zero channels and every split of it between them is a tie
    curves = np.array([3 * g / (g + 0.5), 1 - (g - 1) ** 2, np.zeros_like(g), np.zeros_like(g)])
    first = allocation.optimize(g, curves, spend, (0.5, 1.5), 40, 'first')
    near = allocation.optimize(g, curves, spend, (0.5, 1.5), 40, 'nearest')
    val = lambda m: sum(np.interp(m[c], g, curves[c]) for c in range(4))
    assert np.isclose(val(first), val(near))                                          # the same value
    assert np.isclose((near * spend).sum(), spend.sum()) and (first[:2] == near[:2]).all()   # the real choice is unchanged
    assert ((near - 1) ** 2).sum() < ((first - 1) ** 2).sum()                        # the tied part stays closer to the existing plan
    assert first[2] > first[3]                                                       # frozen: the channel scanned first absorbs the remainder
    assert abs(near[2] - near[3]) <= 0.1 + 1e-12 and np.isclose(near[2] + near[3], 1.5)   # equal spends, so equal changes: split as evenly as the 0.1 units allow
    rng = np.random.default_rng(5)
    for _ in range(20):                                                              # without ties: identical plans
        sp = rng.uniform(0.2, 3, 3)
        cv = np.array([rng.uniform(1, 5) * g ** rng.uniform(1, 3) / (g ** rng.uniform(1, 3) + rng.uniform(0.3, 2)) for _ in range(3)])
        assert np.array_equal(allocation.optimize(g, cv, sp, (0.5, 1.5), 40, 'first'), allocation.optimize(g, cv, sp, (0.5, 1.5), 40, 'nearest'))
    with pytest.raises(ValueError):
        allocation.optimize(g, curves, spend, (0.5, 1.5), 40, 'random')


def test_allocation_scores_a_perfect_and_a_wrong_model(study):
    ds = Dataset('pymclabs', 'reference', 'dev', 1)
    _pymclabs_toy(study, ds)
    assert allocation.validate(study, ds) < 1e-8                                      # m = 1 reproduces the contributions
    tr = allocation.responses(study, ds)['all']
    mg = allocation.grid(study.raw['allocation']['model_grid'])
    true_curves = tr.value(np.repeat(mg[:, None], 3, axis=1)).T
    assert (np.diff(true_curves, axis=1) > 0).all()                                     # more window media, more window KPI
    plan = np.array([1.5, 0.5, 1.0])
    assert np.isclose(tr.value(plan[None]).sum(), sum(np.interp(plan[c], mg, true_curves[c]) for c in range(3)))   # additive
    orc = allocation.oracles(study, ds)['all']
    assert orc['r'] >= orc['r1'] and orc['refine_pct'] >= -1e-9                        # the oracle never loses to the status quo
    curves = lambda cur: {'status': 'ok', 'grid': list(mg), 'curves': [{'product': 'all', 'channel': ch, 'values': list(cur[i])}
                                                                       for i, ch in enumerate(tr.channels)]}
    perfect = allocation.score(study, ds, curves(true_curves))
    assert -1e-9 <= perfect['alloc_regret_pct'] < 0.05 and perfect['alloc_gain_true_pct'] >= 0
    assert abs(perfect['alloc_gain_predicted_pct'] - perfect['alloc_gain_realized_pct']) < 0.05 and abs(perfect['alloc_level_ratio'] - 1) < 1e-6
    doubled = allocation.score(study, ds, curves(2 * true_curves))                     # same plan, twice the level
    assert np.isclose(doubled['alloc_regret_pct'], perfect['alloc_regret_pct'])
    assert np.isclose(doubled['alloc_gain_predicted_pct'], 2 * perfect['alloc_gain_predicted_pct'])   # one denominator: the true R(1)
    assert np.isclose(doubled['alloc_level_ratio'], 2) and np.isclose(doubled['alloc_gain_predicted_abs'], 2 * perfect['alloc_gain_predicted_abs'])
    inverted = allocation.score(study, ds, curves(true_curves[::-1]))                  # every channel's curve swapped
    assert inverted['alloc_regret_pct'] >= -1e-9 and inverted['alloc_regret_pct'] > perfect['alloc_regret_pct']
    assert perfect['alloc_products'] == 1 and perfect['alloc_products_flagged'] == 0
    assert perfect['alloc_capture_products'] == (1 if np.isfinite(perfect['alloc_capture_pct']) else 0)
    with pytest.raises(ValueError, match='grid|curve'):
        allocation.score(study, ds, {'grid': [1.0], 'curves': []})


def test_amendments_touch_scoring_only(study, tmp_path):
    from osstudy.config import Study
    assert study.scoring_allocation['oracle_units'] == 64000 and study.raw['allocation'].get('oracle_units') is None
    cfg = tmp_path / 'c.yaml'
    cfg.write_text(study.path.read_text())
    (tmp_path / 'c.amendments.yaml').write_text('engines:\n  meridian: {keep: 5}\n')
    with pytest.raises(ValueError, match='may not be amended'):
        Study(study.raw, cfg).amendments


def test_expected_response_equals_realized_without_response_noise(study):
    ds = Dataset('pymclabs', 'reference', 'dev', 1)
    _pymclabs_toy(study, ds)
    tr = allocation.responses(study, ds)['all']
    mg = allocation.grid(study.raw['allocation']['model_grid'])
    curves = tr.value(np.repeat(mg[:, None], 3, axis=1)).T
    sc = allocation.score(study, ds, {'grid': list(mg), 'curves': [{'product': 'all', 'channel': ch, 'values': list(curves[i])}
                                                                  for i, ch in enumerate(tr.channels)]})
    for k in ('regret_pct', 'gain_true_pct', 'gain_realized_pct'):
        assert np.isclose(sc[f'alloc_exp_{k}'], sc[f'alloc_{k}'])                    # PyMC Labs' response has no random factor
    assert 0 < sc['alloc_media_share_window_pct'] < 100


def test_allocation_oracle_includes_the_status_quo():
    """A flat response: no plan beats the status quo, which is not a plan in whole units here."""
    spend = np.array([1.0, np.pi])
    tr = allocation.ProductResponse('all', ['a', 'b'], spend, np.ones(3, bool), {})
    tr.channel_value = lambda ci, m: np.full(len(np.atleast_1d(m)), 5.0) - 1e-9 * np.abs(np.atleast_1d(m) - 1.0)
    m, r = allocation.oracle(tr, (0.5, 1.5), 7)
    assert np.allclose(m, 1.0) and np.isclose(r, 10.0)


def test_allocation_helpers_honor_the_supplied_study(study):
    """responses and oracles compute from the study they are given, not the default configuration."""
    from osstudy.config import Study
    ds = Dataset('pymclabs', 'reference', 'dev', 1)
    _pymclabs_toy(study, ds)
    default = allocation.responses(study, ds)['all']
    raw = json.loads(json.dumps(study.raw))
    raw['allocation']['window'] = 'train'
    train = allocation.responses(Study(raw, study.path), ds)['all']
    assert default.test.sum() == study.calendar['test_weeks'] and train.test.sum() == study.calendar['train_weeks']
    assert not np.array_equal(train.test, default.test) and not np.allclose(train.spend, default.spend)
    raw = json.loads(json.dumps(study.raw))
    raw['allocation']['bounds'] = [0.9, 1.1]
    narrow = allocation.oracles(Study(raw, study.path), ds)['all']
    wide = allocation.oracles(study, ds)['all']
    assert (np.abs(narrow['m'] - 1) <= 0.1 + 1e-9).all() and (np.abs(wide['m'] - 1) > 0.1).any() and narrow['r'] < wide['r']
    assert allocation.responses(study, ds)['all'] is default                           # the default is still cached


def test_grid_floor_counts_the_grid_regret_the_status_quo_would_hide(study, tmp_path, monkeypatch):
    """Increasing concave responses with the status quo off the grid: the best grid plan loses to the
    status quo, so the oracle falls back to it, but a model's plan cannot. The floor is that loss."""
    from osstudy.config import Study
    spend = np.array([1.0, np.e])
    tr = allocation.ProductResponse('all', ['a', 'b'], spend, np.ones(3, bool), {})
    tr.channel_value = lambda ci, m: spend[ci] * np.sqrt(np.atleast_1d(m))          # concave in the multiplier
    m_grid, r_grid = allocation.grid_optimum(tr, (0.5, 1.5), 7)
    m_orc, r_orc = allocation.oracle(tr, (0.5, 1.5), 7)
    r1 = float(tr.value(np.ones((1, 2))).sum())
    assert not np.allclose(m_grid, 1.0) and r_grid < r1                                # no grid plan beats the status quo
    assert np.allclose(m_orc, 1.0) and np.isclose(r_orc, r1)                           # so the oracle is the status quo
    assert 100 * (r_orc - r_grid) / r_orc > 1e-3                                       # and a perfect model still loses this
    raw = json.loads(json.dumps(study.raw))                                            # the exported metric, on a 7-unit grid
    raw['allocation']['budget_units'] = 7                                              # (a path without amendments: oracle_units = budget_units)
    monkeypatch.setattr(allocation, 'responses', lambda *a, **k: {'all': tr})
    orc = allocation.oracles(Study(raw, tmp_path / 'c.yaml'), Dataset('pymclabs', 'reference', 'dev', 1))['all']
    assert np.allclose(orc['m'], 1.0) and np.isclose(orc['grid_floor_pct'], 100 * (r_orc - r_grid) / r_orc)


def test_audit_reconciles_every_row_of_the_written_bundles(study):
    """Bundles as written pass; a swapped training KPI, a changed national test control, a
    changed truth contribution and a changed window label are each caught, in either view."""
    ds = Dataset('google', 'reference', 'dev', 1)
    _raw(study, ds)
    bundle.write_bundles(ds, study)
    worst, at, leak = audit.reconcile_views(study, ds)
    assert worst < 1e-8 and not leak, at
    obs_n = study.data_dir / ds.key / 'national-brand' / 'observed.csv'
    obs_g = study.data_dir / ds.key / 'geo-brand' / 'observed.csv'
    truth_n = study.truth_dir / ds.key / 'national-brand' / 'truth.csv'
    actual_g = study.truth_dir / ds.key / 'geo-brand' / 'actual.csv'

    def corrupt(path, change):
        good = path.read_text()
        frame = pd.read_csv(path, parse_dates=['date']) if 'date' in good.splitlines()[0].split(',') else pd.read_csv(path)
        change(frame)
        path.write_text(bundle._csv(frame))
        worst, at, leak = audit.reconcile_views(study, ds)
        path.write_text(good)
        return worst, at, leak

    def swap_train_kpi(f):                                                                 # totals unchanged
        i = f.index[f['window'] == 'train'][:2]
        f.loc[i, 'kpi'] = f.loc[i, 'kpi'].to_numpy()[::-1]
    worst, at, _ = corrupt(obs_n, swap_train_kpi)
    assert worst > 1e-8 and at == 'national-brand/observed.csv kpi'
    worst, at, _ = corrupt(obs_g, swap_train_kpi)
    assert worst > 1e-8 and at == 'geo-brand/observed.csv kpi'
    def test_control(f):
        f.loc[f['window'] == 'test', 'c_ctl01'] = 999999.0
    worst, at, _ = corrupt(obs_n, test_control)
    assert worst > 1e-8 and at == 'national-brand/observed.csv c_ctl01'
    def scale_contribution(f):
        f['contribution'] = f['contribution'] * 1.001
    worst, at, _ = corrupt(truth_n, scale_contribution)
    assert worst > 1e-8 and at == 'national-brand/truth.csv contribution'
    def relabel_week(f):
        f.loc[f.index[f['window'] == 'test'][:1], 'window'] = 'train'
    worst, at, _ = corrupt(actual_g, relabel_week)
    assert worst == 1.0 and at == 'geo-brand/actual.csv window'
    def leak_kpi(f):
        f['kpi'] = f['kpi'].fillna(1.0)
    _, _, leak = corrupt(obs_g, leak_kpi)
    assert leak
    assert audit.reconcile_views(study, ds)[0] < 1e-8                                   # every file restored


def test_audit_catches_a_defect_in_the_writers_transform(study, monkeypatch):
    """The reconciliation computes the expected views on its own, so a wrong aggregation or a
    misplaced row in bundle.to_view is caught when the bundles it wrote are audited."""
    ds = Dataset('google', 'reference', 'dev', 1)
    _raw(study, ds)
    good = bundle.to_view

    def sums_controls(panel, contributions, view):                                     # national controls summed, not averaged
        vp, vc = good(panel, contributions, view)
        if view.startswith('national'):
            n = panel['geography'].nunique()
            for c in [k for k in vp.columns if k.startswith('c_')]:
                vp[c] = vp[c] * n
        return vp, vc
    monkeypatch.setattr(bundle, 'to_view', sums_controls)
    bundle.write_bundles(ds, study)
    worst, at, _ = audit.reconcile_views(study, ds)
    assert worst > 1e-8 and at == 'national-brand/observed.csv c_ctl01'

    def shifts_a_week(panel, contributions, view):                                      # geographic KPI moved by one week
        vp, vc = good(panel, contributions, view)
        if view.startswith('geo'):
            vp = vp.sort_values(bundle.KEY).reset_index(drop=True)
            vp['kpi'] = np.roll(vp['kpi'].to_numpy(), 1)
        return vp, vc
    monkeypatch.setattr(bundle, 'to_view', shifts_a_week)
    bundle.write_bundles(ds, study)
    worst, at, _ = audit.reconcile_views(study, ds)
    assert worst > 1e-8 and at.startswith('geo-brand/')
    monkeypatch.setattr(bundle, 'to_view', good)
    bundle.write_bundles(ds, study)
    assert audit.reconcile_views(study, ds)[0] < 1e-8


def test_regeneration_runs_under_the_supplied_study(study, tmp_path, monkeypatch):
    from osstudy.config import Study
    seen = {}

    def fake_run(cmd, cwd, env, capture_output, text):
        seen.update(cmd=cmd, env=env)
        return subprocess.CompletedProcess(cmd, 0, '', '')
    monkeypatch.setattr(audit.subprocess, 'run', fake_run)
    other = tmp_path / 'other.yaml'
    other.write_text(study.path.read_text())
    ds = Dataset('google', 'reference', 'dev', 1)
    audit.generate_raw(ds, Study(study.raw, other), tmp_path / 'truth')
    assert seen['env']['OSSTUDY_CONFIG'] == str(other) and seen['env']['OSSTUDY_TRUTH'] == str(tmp_path / 'truth')
    assert ds.key in seen['cmd']
    audit.generate_raw(ds, study)
    assert seen['env']['OSSTUDY_CONFIG'] == str(study.path)


def test_locations_are_absolute_in_parent_and_child(study, tmp_path, monkeypatch):
    """A relative OSSTUDY_* override means the same directory to this process and to a child
    process, which runs from the repository root."""
    from osstudy import config
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('OSSTUDY_DATA', 'rel/data')
    assert study.data_dir == tmp_path.resolve() / 'rel' / 'data' / study.version
    env = child_env()
    assert env['OSSTUDY_DATA'] == str(tmp_path.resolve() / 'rel' / 'data') and Path(env['OSSTUDY_TRUTH']).is_absolute()
    assert env['OSSTUDY_RESULTS'] == str(study.results_dir.parent)
    monkeypatch.delenv('OSSTUDY_DATA')
    assert config.location('OSSTUDY_DATA') == ROOT / 'data' and child_env()['OSSTUDY_DATA'] == str(ROOT / 'data')
    env = child_env(OSSTUDY_TRUTH=Path('relative-truth'))                                # an explicit override, as generate_raw passes
    assert env['OSSTUDY_TRUTH'] == str(tmp_path.resolve() / 'relative-truth')
    seen = {}
    monkeypatch.setattr(audit.subprocess, 'run', lambda cmd, cwd, env, capture_output, text: seen.update(env=env) or subprocess.CompletedProcess(cmd, 0, '', ''))
    audit.generate_raw(Dataset('google', 'reference', 'dev', 1), study, Path('relative-truth'))
    assert seen['env']['OSSTUDY_TRUTH'] == str(tmp_path.resolve() / 'relative-truth')


def test_screen_order_rejects_a_repeated_entry(study):
    from osstudy import config
    for key in ('profiles', 'families'):
        raw = json.loads(json.dumps(study.raw))
        raw['screen_order'][key].append(raw['screen_order'][key][0])
        with pytest.raises(ValueError, match='exactly once'):
            config._validate(raw)


def test_short_windows_are_rejected_only_with_a_robyn_configuration(study):
    from osstudy import config
    for window in ('train_weeks', 'test_weeks'):
        raw = json.loads(json.dumps(study.raw))
        raw['calendar'][window] = 1
        assert any(c.startswith('robyn/') for c in raw['configurations'])
        with pytest.raises(ValueError, match='at least two weeks'):
            config._validate(raw)
        raw['configurations'] = {c: s for c, s in raw['configurations'].items() if not c.startswith('robyn/')}
        config._validate(raw)                       # the other platforms ingest a one-week window
        raw['calendar'][window] = 0
        with pytest.raises(ValueError, match='must be positive'):
            config._validate(raw)


def _frozen_like(study):
    return {'configurations': {'robyn/national': {'settings': {'trials': 5, 'configuration': 'robyn/national'},
                                                 'engine_version': 'Robyn 3.12.1', 'adapter_sha256': 'c' * 64},
                               'meridian/national': {'settings': {'keep': 1000, 'chains': 4, 'configuration': 'meridian/national'},
                                                      'repair': {'keep': 2000, 'chains': 4, 'configuration': 'meridian/national'},
                                                      'engine_version': 'google-meridian 2.1.0', 'adapter_sha256': 'a' * 64}},
            'roster': {'cells': ['google/reference/meridian/national', 'google/reference/robyn/national'],
                       'variants': {'google/reference/robyn/national': 'repair'}}}


def test_evaluation_refuses_settings_that_drifted_from_the_freeze(study, monkeypatch):
    """The configuration hash alone cannot see an environment flag (OSSTUDY_QUICK) or a code change;
    the adapters' effective settings and versions are compared with the freeze before any fit."""
    from osstudy import freeze
    frozen = _frozen_like(study)
    same = json.loads(json.dumps(frozen['configurations']))
    assert freeze.settings_drift(study, frozen, same) == []
    same['meridian/national']['settings']['development_overrides'] = {}                 # descriptive fields do not count
    assert freeze.settings_drift(study, frozen, same) == []
    quick = json.loads(json.dumps(frozen['configurations']))
    quick['meridian/national']['settings'].update(keep=100, chains=2, quick=True)
    drift = freeze.settings_drift(study, frozen, quick)
    assert len(drift) == 1 and 'keep' in drift[0] and 'chains' in drift[0] and '1000' in drift[0] and '100' in drift[0]
    other = json.loads(json.dumps(frozen['configurations']))
    other['meridian/national']['engine_version'] = 'google-meridian 2.2.0'
    other['meridian/national']['adapter_sha256'] = 'b' * 64
    assert len(freeze.settings_drift(study, frozen, other)) == 2
    assert sorted(freeze.settings_drift(study, frozen, {})) == ['meridian/national: no adapter settings', 'robyn/national: no adapter settings']
    # run_evaluation: the hash passes, the drift refuses, before any dataset is touched
    frozen['config_sha256'] = results.sha256_files(study.path)
    results.write_json(freeze.freeze_path(study), frozen)
    monkeypatch.setattr(freeze, 'adapter_settings', lambda s: quick)
    with pytest.raises(SystemExit, match='unfrozen settings'):
        freeze.run_evaluation(study, log=lambda *a: None)


def test_lock_commands_must_succeed(study, tmp_path, monkeypatch):
    from osstudy import freeze
    monkeypatch.setattr(freeze, 'ROOT', tmp_path)                                       # never the real envs/<version>
    monkeypatch.setattr(freeze.subprocess, 'run',
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, '', 'no such environment'))
    with pytest.raises(RuntimeError, match='lock command failed'):
        freeze.write_locks(study)
    assert not list((tmp_path / 'envs' / study.version).glob('*'))


def test_fit_records_are_verified_against_the_freeze(study, monkeypatch):
    from osstudy import freeze
    frozen = _frozen_like(study)
    results.write_json(freeze.freeze_path(study), frozen)
    cell = 'google/reference/meridian/national'

    def record(name, settings, version='google-meridian 2.1.0', adapter='a' * 16, variant='base', cell=cell):
        p = study.results_dir / 'fits' / 'eval' / 'google' / 'reference' / 'meridian__national' / f'{name}.json'
        engine = {'settings': settings, 'engine_version': version} if settings is not None else {'status': 'timeout'}
        results.write_json(p, {'run': {'fit': name, 'cell': cell, 'settings_variant': variant, 'status': 'ok' if settings else 'timeout'},
                               'provenance': {'adapter_sha256': adapter}, 'engine': engine})
    record('ok', {'keep': 1000, 'chains': 4, 'configuration': 'meridian/national', 'development_overrides': {}})
    assert freeze.verify_fits(study) == {'stage': 'eval', 'fits': 1, 'without_settings': 0, 'mismatches': []}
    record('quick', {'keep': 100, 'chains': 2, 'configuration': 'meridian/national', 'quick': True})
    record('version', {'keep': 1000, 'chains': 4, 'configuration': 'meridian/national'}, version='google-meridian 2.2.0')
    record('code', {'keep': 1000, 'chains': 4, 'configuration': 'meridian/national'}, adapter='b' * 16)
    record('variant', {'keep': 2000, 'chains': 4, 'configuration': 'meridian/national'}, variant='repair')
    record('timeout', None, adapter='b' * 16, variant='repair')                          # no settings: still counted and checked
    record('offroster', {'keep': 1000, 'chains': 4, 'configuration': 'meridian/national'}, cell='google/geo16/meridian/national')
    record('norepair', {'trials': 5, 'configuration': 'robyn/national'}, version='Robyn 3.12.1', adapter='c' * 16,
           variant='repair', cell='google/reference/robyn/national')                     # a variant the freeze has no settings for
    record('zlast', {'keep': 1000, 'chains': 4, 'configuration': 'meridian/national'})  # checked after the record above
    v = freeze.verify_fits(study)
    assert v['fits'] == 9 and v['without_settings'] == 1
    assert sorted(m.split(':')[0] for m in v['mismatches']) == ['code', 'norepair', 'offroster', 'quick', 'quick', 'timeout', 'timeout', 'timeout', 'variant', 'version']
    assert sum('no adapter settings' in m for m in v['mismatches']) == 1 and sum('not on the roster' in m for m in v['mismatches']) == 1
    assert sum("no 'repair' settings" in m for m in v['mismatches']) == 1


def test_the_frozen_evaluation_ran_at_the_frozen_settings():
    """The study's own records (not the temporary study of the other tests): every evaluation fit
    record carries the frozen settings, engine version, adapter code and roster variant."""
    from osstudy import freeze
    real = load()
    if not freeze.freeze_path(real).exists():
        pytest.skip('no frozen study at OSSTUDY_RESULTS')
    v = freeze.verify_fits(real)
    assert v['fits'] > 0 and v['mismatches'] == [], v['mismatches'][:5]


def test_allocation_overhead_enters_the_forecast(study):
    from osstudy.config import Study
    cell = Cell('google', 'reference', 'meridian/geo')
    raw = json.loads(json.dumps(study.raw))
    raw['allocation']['forecast_overhead_min'] = {'meridian/geo': 0.5}
    s = Study(raw, study.path)
    assert screen.allocation_overhead_min(s, cell, 'base') == 0.5 and screen.allocation_overhead_min(s, cell, 'repair') == 1.0
    raw['allocation']['forecast_overhead_min'] = {}
    with pytest.raises(SystemExit, match='forecast_overhead_min'):
        screen.allocation_overhead_min(Study(raw, study.path), cell, 'base')


def test_runtime_summaries_leave_out_fits_off_ac_power(study):
    from osstudy import report
    results.write_json(study.results_dir / 'battery_window_test.json', {'fits': [{'attempt_id': 'b' * 32}]})
    assert scoring.off_ac_attempts(study) == {'b' * 32}
    base = {'cell': 'google/reference/robyn/national', 'family': 'google', 'profile': 'reference', 'configuration': 'robyn/national',
            'status': 'ok', 'verdict': 'accepted', 'censored': False, 'peak_rss_gib': 1.0, 'cpu_cores_used': 4.0}
    ev = pd.DataFrame([{**base, 'runtime_min': 3.0, 'runtime_ex_alloc_min': 3.0, 'runtime_flagged': False},
                       {**base, 'runtime_min': 4.0, 'runtime_ex_alloc_min': 4.0, 'runtime_flagged': False},
                       {**base, 'runtime_min': 9.0, 'runtime_ex_alloc_min': 9.0, 'runtime_flagged': True}])   # ran on battery
    row = report.runtime_table(ev, study).iloc[0]
    assert row['completed'] == 3 and row['runtime_flagged'] == 1 and row['runtime_min_median'] == 3.5 and row['runtime_min_max'] == 4.0


def test_figures_skip_a_configuration_with_every_value_excluded(study, tmp_path):
    from osstudy import report
    base = {'cell': 'google/reference/robyn/national', 'family': 'google', 'profile': 'reference', 'configuration': 'robyn/national',
            'verdict': 'accepted', 'test_mape': 5.0, 'train_contrib_err_media': 20.0}
    ev = pd.DataFrame([{**base, 'runtime_timed_min': np.nan}])                          # its only timing flagged
    paths = report.figures(ev, tmp_path)
    assert [p.name for p in paths] == ['fig_train_contrib_err_media.png', 'fig_test_mape.png', 'fig_runtime_timed_min.png']


def test_workflow_table_reports_both_denominators(study):
    """Own-fit medians and common-subset medians, labelled; a platform without a selected workflow
    keeps its row; allocation metrics count the common seeds with a value."""
    from osstudy import report
    results.write_json(screen.roster_path(study), {'cells': ['google/reference/meridian/national', 'google/reference/pymc/national']})
    rows = []
    for conf, seeds, mape in (('meridian/national', [1, 2], [10.0, 20.0]), ('pymc/national', [1, 2, 3, 4], [1.0, 2.0, 3.0, 4.0])):
        for k, m in zip(seeds, mape):
            rows.append({'cell': f'google/reference/{conf}', 'family': 'google', 'profile': 'reference', 'configuration': conf,
                         'verdict': 'accepted', 'seed_index': k, 'test_mape': m, 'runtime_timed_min': 1.0,
                         'alloc_regret_pct': np.nan if (conf == 'pymc/national' and k == 1) else float(k)})
    rows.append({'cell': 'google/reference/pymc/national', 'family': 'google', 'profile': 'reference', 'configuration': 'pymc/national',
                 'verdict': 'rejected', 'seed_index': 5, 'test_mape': 99.0, 'runtime_timed_min': 1.0, 'alloc_regret_pct': 99.0})
    ev = pd.DataFrame(rows)
    t = report.workflow_table(ev, study)
    t = t[(t['family'] == 'google') & (t['profile'] == 'reference')].set_index('platform')
    assert list(t.index) == ['meridian', 'pymc', 'robyn'] and t.loc['robyn', 'workflow'] is None or pd.isna(t.loc['robyn', 'workflow'])
    assert 'no admitted configuration' in t.loc['robyn', 'note']
    assert (t['common_members'] == 'meridian/national,pymc/national').all() and (t['common_seeds'] == 2).all()
    assert t.loc['pymc', 'attempted'] == 5 and t.loc['pymc', 'accepted'] == 4
    assert t.loc['pymc', 'test_mape_median'] == 2.5 and t.loc['pymc', 'test_mape_common_median'] == 1.5    # own fits: 1..4; common seeds 1, 2
    assert t.loc['meridian', 'test_mape_median'] == 15.0 and t.loc['meridian', 'test_mape_common_median'] == 15.0
    assert t.loc['pymc', 'alloc_regret_pct_common_n'] == 1 and t.loc['meridian', 'alloc_regret_pct_common_n'] == 1   # seed 1 has no pymc value
    assert t.loc['meridian', 'alloc_regret_pct_common_median'] == 2.0 and t.loc['meridian', 'alloc_regret_pct_median'] == 1.5
    assert t.loc['pymc', 'medians_over'] != t.loc['pymc', 'common_over']


def test_budget_reserves_a_full_deadline(study):
    assert results.budget_allows(study, 'dev')[0]
    results.ledger_add(study, 'fit', 17.6 * 3600, stage='dev')
    ok, why = results.budget_allows(study, 'dev')                                        # 17.6 + 0.5 > 18
    assert not ok and 'development allowance' in why
    assert results.budget_allows(study, 'eval')[0]
    results.ledger_add(study, 'fit', 48.0 * 3600, stage='eval')                          # 65.6 + 0.5 > 72 - 6
    assert not results.budget_allows(study, 'eval')[0]
    h = results.ledger_hours(study)
    assert np.isclose(h['development'], 17.6) and np.isclose(h['evaluation'], 48.0)


def test_diagnostics_flag_a_stuck_chain():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4, 1000))
    assert abs(_diag.rhat(x) - 1) < 0.01 and _diag.ess_bulk(x) > 3000 and _diag.ess_tail(x) > 3000
    x[0] += 2.0
    assert _diag.rhat(x) > 1.2
    s = _diag.summarize({'a': rng.normal(size=(4, 500, 3)), 'const': np.ones((4, 500))})
    assert s['n_scalars'] == 3 and s['n_constant'] == 1 and s['finite'] and s['rhat_max'] < 1.02


@pytest.mark.slow
def test_diagnostics_match_arviz():
    code = ("import numpy as np, arviz as az; from osstudy.engines import _diag; rng = np.random.default_rng(0); x = np.cumsum(rng.normal(size=(4, 600)), axis=1) * 0.05 + rng.normal(size=(4, 600));"
            "r = [az.rhat(x, method='rank').item(), az.ess(x, method='bulk').item(), az.ess(x, method='tail').item()];"
            "m = [_diag.rhat(x), _diag.ess_bulk(x), _diag.ess_tail(x)]; assert max(abs(a - b) / abs(a) for a, b in zip(r, m)) < 1e-9, (r, m)")
    proc = subprocess.run([str(ENVS['meridian']), '-c', code], cwd=ROOT, env=child_env(), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-800:]


def test_pymclabs_control_effects_are_read_per_geography(monkeypatch):
    from osstudy.generators import pymclabs as g
    dates = pd.date_range('2023-01-01', periods=4, freq='W')
    idx = pd.MultiIndex.from_product([dates, ['geo_1', 'geo_2']], names=['date', 'geo'])
    c1 = np.array([1.0, 2.0, 0.0, 3.0, 1.0, 0.0, 2.0, 5.0])                       # some zero weeks
    c2 = np.array([1.0, 0.0, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0])                       # zero throughout geo_2
    coef1 = np.where(idx.get_level_values('geo') == 'geo_1', 0.548076, 0.5)
    data = pd.DataFrame({'c1': c1, 'c1_effect': c1 * coef1, 'c2': c2, 'c2_effect': c2 * 0.2}, index=idx)
    out = g.control_effects(data, ['c1', 'c2'], {'geo_1': 'geo01', 'geo_2': 'geo02'})
    assert out['c1'] == {'effect_per_unit_by_geography': {'geo01': pytest.approx(0.548076), 'geo02': pytest.approx(0.5)}}
    assert out['c2']['effect_per_unit_by_geography'] == {'geo01': pytest.approx(0.2), 'geo02': None}
    assert out['c2']['effect_per_unit_unavailable'] == {'geo02': 'the control is zero throughout the geography'}
    data['c1_effect'] = c1 * np.where(dates.repeat(2) == dates[0], 0.7, 0.5)       # not proportional
    with pytest.raises(RuntimeError, match='not proportional'):
        g.control_effects(data, ['c1'], {'geo_1': 'geo01', 'geo_2': 'geo02'})
    # an effect in a week the control is zero is not proportional either, in a geography with nonzero
    # weeks (the ratio over the nonzero weeks alone would pass) and in one where the control is zero throughout
    data['c1_effect'] = c1 * coef1
    data.loc[(dates[1], 'geo_1'), 'c1_effect'] = 10.0                                  # c1 is zero there
    with pytest.raises(RuntimeError, match='nonzero effect in a week the control is zero'):
        g.control_effects(data, ['c1'], {'geo_1': 'geo01', 'geo_2': 'geo02'})
    data.loc[(dates[1], 'geo_2'), 'c2_effect'] = 0.3
    with pytest.raises(RuntimeError, match='nonzero effect in a week the control is zero'):
        g.control_effects(data, ['c2'], {'geo_1': 'geo01', 'geo_2': 'geo02'})


@pytest.mark.slow
def test_pymclabs_recomposition_reproduces_upstream():
    code = ("import numpy as np; from osstudy.generators import pymclabs as g; cfg = g.build_config(8, 8, 123); res = g._run(cfg);"
            "b = g.baseline_parts(res, cfg); y = g.recompose(res, cfg, b['variation'], b['noise']);"
            "up = res['data'].set_index(['date', 'geo'])['y']; assert np.allclose(y.to_numpy(), up.to_numpy(), rtol=1e-9), float(np.abs(y - up).max());"
            "d = res['data'].set_index(['date', 'geo']); r = g.control_effects(d, ['c1'], {n: n for n in cfg.regions.region_names});"
            "assert abs(r['c1']['effect_per_unit_by_geography']['geo_1'] - 0.548076) < 1e-6 and cfg.control_variables[0].base_effectiveness == 0.5, r")
    proc = subprocess.run([str(ENVS['gen-pymc']), '-c', code], cwd=ROOT, env=child_env(), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-800:]


@pytest.mark.slow
def test_simmmulator_patches_leave_equal_saturation_output_unchanged(tmp_path):
    """With one alpha and one gamma for every channel upstream's recycling has no effect, so the
    patched package (0001 + 0002) must reproduce the unpatched pin exactly."""
    from osstudy.generators import meta
    channels = meta.world(8)
    for c in channels:
        c['alpha'], c['gamma'] = 2.0, 0.2
    params = meta.run_params(channels, '2023-01-01', 1.0, [1.0] * 8, 50000.0, 100000.0)
    params['years'] = 1
    out = {}
    for lib in ('upstream', 'patched'):
        out[lib] = tmp_path / f'{lib}.csv'
        meta.simulate([{'seed': 11, 'params': params, 'out': str(out[lib])}], library=lib)
    a, b = pd.read_csv(out['upstream']), pd.read_csv(out['patched'])
    pd.testing.assert_frame_equal(a, b)


def _meta_redraw(monkeypatch, invalid_checks: dict):
    """Run _redraw_invalid over three markets with a mocked simulator: market g is reported invalid
    for its first invalid_checks[g] validity checks. Returns (meta, runs, simulate calls)."""
    from osstudy.generators import meta as gen
    geos, seed = ['g1', 'g2', 'g3'], 11
    runs = [{'out': f'/x/{g}.csv', 'seed': 100 + i, 'params': {}} for i, g in enumerate(geos)]
    meta = {('brand', g): {'out': r['out'], 'seed': r['seed'], 'params': {}, 'error_std': 1.0} for g, r in zip(geos, runs)}
    checks, calls = {g: 0 for g in geos}, []
    def invalid(path, chans):
        g = path.split('/')[-1][:-4]
        checks[g] += 1
        return checks[g] <= invalid_checks.get(g, 0)
    monkeypatch.setattr(gen, '_invalid', invalid)
    monkeypatch.setattr(gen, 'simulate', lambda again, library='patched': calls.append([r['out'].split('/')[-1][:-4] for r in again]))
    gen._redraw_invalid(runs, meta, ['brand'], geos, ['ch1'], seed)
    return meta, runs, calls, seed


def test_meta_redraws_keep_valid_markets_and_check_the_last_redraw(monkeypatch):
    from osstudy.generators import meta as gen
    from osstudy.generators import _raw
    # no market invalid: nothing simulated, seeds and counts untouched
    meta, runs, calls, _ = _meta_redraw(monkeypatch, {})
    assert calls == [] and [m['seed'] for m in meta.values()] == [100, 101, 102] and all(m['redraws'] == 0 for m in meta.values())
    # a mixed group: g1 valid throughout, g3 valid after two redraws, g2 only after the last allowed redraw
    meta, runs, calls, seed = _meta_redraw(monkeypatch, {'g2': gen.MAX_REDRAWS, 'g3': 2})
    assert len(calls) == gen.MAX_REDRAWS and calls[:2] == [['g2', 'g3'], ['g2', 'g3']] and all(c == ['g2'] for c in calls[2:])
    m1, m2, m3 = (meta[('brand', g)] for g in ('g1', 'g2', 'g3'))
    assert m1['seed'] == 100 and m1['redraws'] == 0                                              # never touched
    assert m3['redraws'] == 2 and m3['seed'] == _raw.substream(seed, gen.S_RUN, 1, 2, 2) & 0x7FFFFFFF
    assert m2['redraws'] == gen.MAX_REDRAWS and m2['seed'] == _raw.substream(seed, gen.S_RUN, 1, 1, gen.MAX_REDRAWS) & 0x7FFFFFFF
    assert [r['seed'] for r in runs] == [m1['seed'], m2['seed'], m3['seed']]                     # the run specs carry the seeds
    # still invalid after the last allowed redraw: the error names the count
    with pytest.raises(RuntimeError, match=f'after {gen.MAX_REDRAWS} redraws'):
        _meta_redraw(monkeypatch, {'g2': gen.MAX_REDRAWS + 1})


@pytest.mark.slow
def test_meta_recomposition_reproduces_the_package():
    from osstudy.generators import meta
    import tempfile, pathlib
    params = meta.run_params(meta.world(8), '2023-01-01', 1.0, [1.0] * 8, 50000.0, 100000.0)
    params['years'] = 1
    with tempfile.TemporaryDirectory() as tmp:
        out = pathlib.Path(tmp) / 'd.csv'
        meta.simulate([{'seed': 5, 'params': params, 'out': str(out)}])
        daily = pd.read_csv(out)
    assert np.allclose(meta.recompose(daily, daily['error']), daily['total_revenue'], rtol=1e-12)


# ---------------------------------------------------------------- S6: the geographic PyMC-Marketing totals (D30)

def _s6():
    import importlib.util
    spec = importlib.util.spec_from_file_location('pymc_geo_totals_check', ROOT / 'scripts' / 'pymc_geo_totals_check.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _s6_engine(totals, cells, rhat=1.004, version='v1', n_scalars=4, settings=None):
    return {'engine_version': version, 'settings': settings or {'draws': 1000, 'media_params': 'shared_shape'}, 'totals': totals, 'cells': cells,
            'diagnostics': {'rhat_max': rhat, 'free_parameters': ['a'], 'n_scalars': n_scalars, 'dims': ['geo'], 'dropped_channels': []}}


_S6_RULES = {'rhat_max': 1.01, 'ess_bulk_min': 400, 'ess_tail_min': 400, 'divergences_max': 0}


def test_s6_reproduction_separates_bitwise_monte_carlo_and_disagreement():
    s6 = _s6()
    tot = [{'product': 'all', 'channel': 'ch01', 'window': 'train', 'contribution': 100.0, 'lo': 80.0, 'hi': 120.0}]
    cel = [{'product': 'all', 'geography': 'g1', 'channel': 'ch01', 'window': 'train', 'contribution': 50.0, 'lo': 40.0, 'hi': 60.0}]
    frozen = _s6_engine(tot, cel)
    same = s6.reproduction(frozen, _s6_engine(tot, cel))
    assert same['reproduced'] and same['max_dev_in_half_widths'] == 0 and same['reproduction_max_rel_dev'] == 0
    assert same['same_versions'] and same['same_settings'] and same['same_keys'] and same['finite_outputs']
    near = s6.reproduction(frozen, _s6_engine([{**tot[0], 'contribution': 101.0}], [{**cel[0], 'contribution': 50.5}]))
    assert near['agrees'] and near['reproduced']
    assert near['reproduction_max_rel_dev'] == pytest.approx(0.01) and near['max_dev_in_half_widths'] == pytest.approx(0.05)
    far = s6.reproduction(frozen, _s6_engine([{**tot[0], 'contribution': 110.0}], cel))   # half a half-width off
    assert not far['agrees'] and not far['reproduced']
    for refit, field in ((_s6_engine(tot, cel, version='v2'), 'same_versions'),
                         (_s6_engine(tot, cel, n_scalars=5), 'same_model'),
                         (_s6_engine(tot, cel, settings={'draws': 1000, 'media_params': 'other'}), 'same_settings'),
                         (_s6_engine(tot, [], ), 'same_keys'),                                                # every cell missing
                         (_s6_engine(tot, cel + [dict(cel[0])]), 'same_keys'),                                # a duplicate key
                         (_s6_engine(tot, [{**cel[0], 'geography': 'g2'}]), 'same_keys'),                     # another key
                         (_s6_engine([{**tot[0], 'contribution': float('nan')}], cel), 'finite_outputs'),
                         (_s6_engine(tot, [{**cel[0], 'hi': None}]), 'finite_outputs')):
        r = s6.reproduction(frozen, refit)
        assert not r[field] and not r['reproduced'], field
    assert not s6.reproduction(_s6_engine(tot, []), _s6_engine(tot, []))['same_keys']                       # nothing to compare
    for empty in ([], [{**tot[0], 'channel': 'ch02'}]):                                                   # no total in common: no crash
        r = s6.reproduction(frozen, _s6_engine(empty, cel))
        assert not r['same_keys'] and not r['reproduced'] and r['reproduction_max_rel_dev'] is None


def test_s6_totals_can_fail_while_every_geography_passes():
    s6 = _s6()
    rng = np.random.default_rng(0)
    z = rng.standard_normal((4, 1000))
    # each geography's contribution is standard normal in every chain, but the two geographies
    # are equal in chains 0 and 1 and opposite in chains 2 and 3: the totals differ by chain
    geo1 = np.where(np.arange(4)[:, None] < 2, z, -z)
    arrays = {w: np.stack([z, geo1], axis=2)[:, :, :, None] for w in ('contribution_train', 'contribution_test')}
    assert all(_diag.rhat(arrays['contribution_train'][:, :, g, 0]) < 1.01 for g in range(2))
    rows, out = s6.totals_check('f', arrays, ['ch01'], _S6_RULES)
    assert out['totals'] == 2 and out['totals_constant'] == 0 and not out['totals_pass']
    assert out['totals_rhat_max'] > 1.1 and [r['window'] for r in rows] == ['train', 'test']
    # the same draws in every chain, with a second channel dropped to zero: judged on the mixed one
    mixed = {w: np.stack([z, rng.standard_normal((4, 1000))], axis=2)[:, :, :, None] for w in ('contribution_train', 'contribution_test')}
    mixed = {w: np.concatenate([a, np.zeros_like(a)], axis=3) for w, a in mixed.items()}
    rows, out = s6.totals_check('f', mixed, ['ch01', 'ch02'], _S6_RULES)
    assert out['totals'] == 4 and out['totals_constant'] == 2 and out['totals_pass']
    assert out['totals_rhat_max'] < 1.01 and out['totals_ess_bulk_min'] >= 400 and out['totals_ess_tail_min'] >= 400
    assert [r['constant'] for r in rows] == [False, True, False, True] and rows[1]['rhat'] is None
    # nothing to judge is not a pass
    assert not s6.totals_check('f', {w: np.zeros((4, 1000, 2, 1)) for w in ('contribution_train', 'contribution_test')}, ['ch01'], _S6_RULES)[1]['totals_pass']
    # a total that barely varies is judged, not exempted as constant: chains at 1 + 1e-9 * chain fail R-hat
    tiny = 1.0 + 1e-9 * np.arange(4)[:, None] + 1e-11 * rng.standard_normal((4, 1000))   # np.allclose would call this constant
    rows, out = s6.totals_check('f', {w: tiny[:, :, None, None] for w in ('contribution_train', 'contribution_test')}, ['ch01'], _S6_RULES)
    assert out['totals_constant'] == 0 and not out['totals_pass'] and out['totals_rhat_max'] > 1.5
    # a non-finite draw fails the total and the fit
    bad = np.stack([z, rng.standard_normal((4, 1000))], axis=2)[:, :, :, None].copy()
    bad[0, 0, 0, 0] = np.nan
    rows, out = s6.totals_check('f', {'contribution_train': bad, 'contribution_test': mixed['contribution_test'][:, :, :, :1]}, ['ch01'], _S6_RULES)
    assert not rows[0]['finite'] and rows[0]['rhat'] is None and not out['totals_finite'] and not out['totals_pass'] and rows[1]['finite']


def test_s6_refit_verdict_uses_the_freeze_records_rules(tmp_path):
    s6 = _s6()
    engine = {'fitted': [{'fitted': 1.0}], 'totals': [{'contribution': 1.0}], 'cells': [{'contribution': 1.0}],
              'diagnostics': {'bayesian': True, 'rhat_max': 1.015, 'ess_bulk_min': 900, 'ess_tail_min': 252, 'divergences': 0, 'finite': True}}
    strict = {'bayesian': {'rhat_max': 1.01, 'ess_bulk_min': 400, 'ess_tail_min': 400, 'divergences_max': 0}}
    loose = {'bayesian': {'rhat_max': 1.2, 'ess_bulk_min': 100, 'ess_tail_min': 100, 'divergences_max': 0}}
    assert s6.refit_verdict(strict, engine) == {'refit_verdict': 'unconverged', 'refit_verdict_detail': 'model: R-hat 1.015 > 1.01; model: tail ESS 252 < 400'}
    assert s6.refit_verdict(loose, engine)['refit_verdict'] == 'accepted'
    (tmp_path / 'freeze.json').write_text(json.dumps({'acceptance': strict}))
    from types import SimpleNamespace
    assert s6.frozen_acceptance(SimpleNamespace(results_dir=tmp_path, acceptance=strict)) == strict
    with pytest.raises(RuntimeError, match='differ from the freeze record'):     # a changed configuration must not relabel a refit
        s6.frozen_acceptance(SimpleNamespace(results_dir=tmp_path, acceptance=loose))


def test_s6_saturation_prefers_the_samplers_own_statistic():
    s6 = _s6()
    assert s6.saturation({'maxdepth_reached': np.array([[0, 1], [1, 0]]), 'tree_depth': np.array([[10, 10], [10, 10]])}) == ('maxdepth_reached', 2)
    assert s6.saturation({'tree_depth': np.array([[10, 9], [10, 3]])}) == ('tree_depth', 2)
    assert s6.saturation({'depth': np.array([[10, 9]])}) == ('depth', 1)
    assert s6.saturation({'diverging': np.array([[0, 0]])}) == (None, None)


# ---------------------------------------------------------------- revision (decisions.md D37 to D39)

def _revision(study, monkeypatch):
    from osstudy import revision
    monkeypatch.setattr(revision, 'FROZEN_RESULTS', study.results_dir.parent)      # the test study's tree plays the frozen one
    monkeypatch.setattr(revision, 'load', lambda: study)
    return revision


def test_revision_cap_counts_revision_trees_only_and_reserves_a_full_deadline(study, monkeypatch):
    """D37: the revision's 10 hours count every revision tree and nothing else, and no fit starts
    unless its full 30-minute deadline still fits."""
    revision = _revision(study, monkeypatch)
    frozen = study.results_dir
    results.append_jsonl(frozen / 'ledger.jsonl', {'kind': 'fit', 'seconds': 60 * 3600})
    results.append_jsonl(frozen / 'sensitivity' / 's1' / study.version / 'ledger.jsonl', {'kind': 'sensitivity', 'seconds': 5 * 3600})
    assert revision.budget_allows(study)[0] and revision.hours(study) == {}
    results.append_jsonl(revision.tree_dir(study, 'seed2') / 'ledger.jsonl', {'kind': 'revision', 'seconds': 5.0 * 3600})
    results.append_jsonl(revision.tree_dir(study, 'dev') / 'ledger.jsonl', {'kind': 'development', 'seconds': 4.5 * 3600})
    assert revision.budget_allows(study)[0]                                          # 9.5 + 0.5 <= 10
    results.append_jsonl(revision.tree_dir(study, 'prior_m40_s20') / 'ledger.jsonl', {'kind': 'revision', 'seconds': 360})
    ok, why = revision.budget_allows(study)                                          # 9.6 + 0.5 > 10
    assert not ok and '9.60 h' in why and np.isclose(sum(revision.hours(study).values()), 9.6)
    from osstudy import sensitivity
    monkeypatch.setattr(sensitivity, 'FROZEN_RESULTS', frozen.parent)
    assert np.isclose(sensitivity._all_hours(study), 65.0)                           # the D16 check does not see the revision trees


def _toy_engine(scale=1.0, **diag):
    d = {'bayesian': True, 'rhat_max': 1.005, 'ess_bulk_min': 900, 'ess_tail_min': 800, 'divergences': 0, 'finite': True, **diag}
    rows = [{'product': 'all', 'channel': ch, 'window': w, 'contribution': v * scale, 'lo': 0.0, 'hi': 2 * v}
            for w in ('train', 'test') for ch, v in (('ch01', 10.0), ('ch02', 1000.0))]
    return {'status': 'ok', 'totals': rows, 'cells': [{**r, 'geography': 'national'} for r in rows],
            'fitted': [{'product': 'all', 'geography': 'national', 'window': 'train', 'date': '2024-01-01', 'fitted': 1.0}], 'diagnostics': d}


def test_revision_runs_in_the_recorded_order_and_holds_the_variants_until_verified(study, monkeypatch):
    """D38 and D39: the prior check, the baseline (datasets outside, cells inside), the prior-predictive
    runs, the fitting seeds, then the variants; each fit carries its variant and its settings; the
    variants do not run while a baseline fit fails to reproduce its frozen fit."""
    import os
    from osstudy import runner
    revision = _revision(study, monkeypatch)
    frozen, calls = study.results_dir, []
    for cell_key, variant in revision.PRIOR_CELLS:
        for k in range(1, 11):
            fit = revision._prior_fit(cell_key, variant, k)
            results.write_json(results.fit_path(study, fit), _result(study, fit, _toy_engine()))
    state = {'baseline_scale': 1.0 + 1e-4}

    def fake_run_fit(fit, s, kind='fit', extra_env=None, store=True, **kw):
        name = Path(os.environ['OSSTUDY_RESULTS']).name
        settings = json.loads((extra_env or {}).get('OSSTUDY_SET', '{}'))
        calls.append((name, fit.key, settings))
        if 'prior_predictive' in settings:
            p = {'distribution': 'LogNormal', 'loc': [-0.26], 'scale': [1.0]}
            engine = {'status': 'ok', 'prior_predictive': {'all': {'roi_m': p, 'roi_m_default': dict(p)}}, 'diagnostics': {'bayesian': True, 'prior_only': True}}
        else:
            engine = _toy_engine(scale=state['baseline_scale'] if name == 'prior_m40_s20' else 1.0)
        res = _result(s, fit, engine)
        results.ledger_add(s, kind, 1.0)
        if store:
            results.write_json(results.fit_path(s, fit), res)
        return res
    monkeypatch.setattr(runner, 'run_fit', fake_run_fit)
    monkeypatch.setattr(runner, 'wait_for_quiet', lambda *a, **k: 0.0)
    log = []
    revision.run_all(log.append)
    names = [c[0] for c in calls]
    assert names[:3] == ['prior_check'] * 3 and names[3:33] == ['prior_m40_s20'] * 30
    assert [c[1] for c in calls[3:6]] == ['meridian/national+repair@pymclabs-media16-e01', 'meridian/national+repair@google-media16-e01',
                                          'meridian/national@meta-reference-e01']
    assert calls[3][2] == {'media_prior': {'mean': 0.4, 'sd': 0.2}, 'mcse_totals': True}
    assert names[33:69] == ['prior_predictive'] * 36 and all(c[2] == {'prior_predictive': 2000} for c in calls[33:69])
    assert len({c[1] for c in calls[33:69]}) == 36 and all('-e01' in c[1] for c in calls[33:69])
    seeds = calls[69:]
    assert len(seeds) == 111 and [c[0] for c in seeds[:3]] == ['seed1'] * 3 and all('pymc/national@meta-reference' in c[1] for c in seeds[:3])
    assert [c[0] for c in seeds[3:]] == [f'seed{s}' for s in (2, 3, 4, 5) for _ in range(27)]
    assert seeds[3][1] == 'meridian/national@pymclabs-reference-e01' and seeds[3][2] == {'seed': 2, 'mcse_totals': True}
    robyn = [c for c in seeds if c[1].startswith('robyn/')]
    assert len(robyn) == 36 and all(set(c[2]) == {'seed'} for c in robyn)
    assert sum('pymc/national+repair@google-reference' in c[1] for c in seeds) == 12       # the repaired cell runs as repaired
    assert any('variants will not run' in m for m in log) and any('STOPPED' in m and 'prior_baseline_verification' in m for m in log)
    check = json.loads((revision.root(study) / 'prior_baseline_verification.json').read_text())
    assert not check['passed'] and np.isclose(check['largest_rel_dev'], 1e-4) and len(check['fits']) == 30
    # the baseline reproduces the frozen fits: the variants run, datasets outside, settings next, cells inside
    for p in (revision.tree_dir(study, 'prior_m40_s20') / 'fits').glob('**/*.json'):
        p.unlink()
    state['baseline_scale'], n = 1.0 + 1e-9, len(calls)
    revision.run_all(log.append)
    new = calls[n:]
    assert [c[0] for c in new[:30]] == ['prior_m40_s20'] * 30 and len(new) == 30 + 120      # nothing stored is run again
    variants = new[30:]
    assert [c[0] for c in variants[:12]] == [f'prior_{s}' for s in ('m20_s20', 'm60_s20', 'm40_s10', 'm40_s40') for _ in range(3)]
    assert all('-e01' in c[1] for c in variants[:12]) and all('-e10' in c[1] for c in variants[-12:])
    assert variants[3][2] == {'media_prior': {'mean': 0.6, 'sd': 0.2}, 'mcse_totals': True}
    assert json.loads((revision.root(study) / 'prior_baseline_verification.json').read_text())['passed']
    assert not (frozen / 'attempts.jsonl').exists() and not (frozen / 'ledger.jsonl').exists()


def test_revision_stops_at_the_cap(study, monkeypatch):
    from osstudy import runner
    revision = _revision(study, monkeypatch)
    monkeypatch.setattr(runner, 'wait_for_quiet', lambda *a, **k: 0.0)
    monkeypatch.setattr(runner, 'run_fit', lambda *a, **k: pytest.fail('a fit started beyond the cap'))
    results.append_jsonl(revision.tree_dir(study, 'seed2') / 'ledger.jsonl', {'kind': 'revision', 'seconds': 9.6 * 3600})
    log = []
    assert revision.run_seeds(log.append) is False and 'budget-limited' in log[-1]


def test_runner_merges_a_callers_overrides_over_the_variants(study, monkeypatch):
    """D39: a fitting seed passed through OSSTUDY_SET reaches the adapter together with the repaired
    configuration's settings; without a variant or a caller, nothing is set."""
    from dataclasses import replace
    from osstudy import runner
    code = 'import json, os, sys; json.dump({"status": "ok", "set": json.loads(os.environ.get("OSSTUDY_SET", "null"))}, open(sys.argv[-1], "w"))'
    fit, s, _, _ = _fit_runner(study, monkeypatch, code, timeout_min=5)
    repair = s.repair_settings['pymc']
    assert repair and 'seed' not in repair
    res = runner.run_fit(replace(fit, variant='repair'), s, extra_env={'OSSTUDY_SET': json.dumps({'seed': 3})})
    assert res['engine']['set'] == {**repair, 'seed': 3}
    assert runner.run_fit(replace(fit, variant='repair'), s)['engine']['set'] == repair
    assert runner.run_fit(fit, s, extra_env={'OSSTUDY_SET': json.dumps({'iterations': 10000})})['engine']['set'] == {'iterations': 10000}
    assert runner.run_fit(fit, s)['engine']['set'] is None


def test_mcse_of_the_scored_totals():
    """D38: sd / sqrt(ESS of the mean) per channel and for the sum; independent draws give about
    sd / sqrt(n), autocorrelated draws more, a constant none; both adapters carry the same function."""
    from osstudy.engines import meridian, pymc
    rng = np.random.default_rng(3)
    x = rng.normal(loc=[5.0, 50.0], scale=[1.0, 4.0], size=(4, 1000, 2))
    m = meridian._mcse_totals(x, ['a', 'b'])
    assert m == pymc._mcse_totals(x, ['a', 'b'])
    for ch, sd in (('a', 1.0), ('b', 4.0)):
        assert abs(m['channels'][ch]['mcse'] / (sd / np.sqrt(4000)) - 1) < 0.15 and abs(m['channels'][ch]['sd'] / sd - 1) < 0.05
    assert np.isclose(m['sum']['mean'], m['channels']['a']['mean'] + m['channels']['b']['mean'])
    walk = np.cumsum(rng.normal(size=(4, 1000, 1)), axis=1) * 0.2 + rng.normal(size=(4, 1000, 1))
    slow = meridian._mcse_totals(walk, ['a'])['channels']['a']
    assert slow['ess_mean'] < 400 and slow['mcse'] > 3 * slow['sd'] / np.sqrt(4000)
    const = meridian._mcse_totals(np.ones((4, 100, 1)), ['a'])['channels']['a']
    assert const['mcse'] is None and const['ess_mean'] is None and const['mean'] == 1.0


@pytest.mark.slow
def test_mcse_matches_arviz():
    code = ("import numpy as np, arviz as az; from osstudy.engines import meridian; rng = np.random.default_rng(0);"
            "x = np.cumsum(rng.normal(size=(4, 600, 1)), axis=1) * 0.05 + rng.normal(size=(4, 600, 1));"
            "a = az.mcse(x[:, :, 0], method='mean').item(); m = meridian._mcse_totals(x, ['c'])['channels']['c']['mcse'];"
            "assert abs(a - m) / a < 1e-9, (a, m)")
    proc = subprocess.run([str(ENVS['meridian']), '-c', code], cwd=ROOT, env=child_env(), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-800:]


# ---------------------------------------------------------------- the check of the geographic draws (D66)

def _draws_check():
    import importlib.util
    spec = importlib.util.spec_from_file_location('pymc_geo_draws_check', ROOT / 'scripts' / 'pymc_geo_draws_check.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _draws_output(shift=0.0):
    total = {'product': 'all', 'channel': 'ch01', 'window': 'train', 'contribution': 100.0 + shift, 'lo': 80.0, 'hi': 120.0}
    cell = {'product': 'all', 'geography': 'geo01', 'channel': 'ch01', 'window': 'train', 'contribution': 40.0 + shift, 'lo': 30.0, 'hi': 50.0}
    return {'totals': [total], 'cells': [cell]}


def test_draws_check_calls_two_outputs_identical_only_when_every_value_is_equal():
    c = _draws_check()
    same = c.compare(_draws_output(), _draws_output())
    assert same['identical'] and same['values'] == 6 and same['max_rel_dev'] == 0.0 and same['max_dev_in_half_widths'] == 0.0
    off = c.compare(_draws_output(), _draws_output(shift=1e-9))
    assert not off['identical'] and 0 < off['max_rel_dev'] < 1e-10
    moved = c.compare(_draws_output(), _draws_output(shift=2.0))
    assert moved['max_rel_dev'] == pytest.approx(0.02) and moved['max_dev_in_half_widths'] == pytest.approx(0.2)      # 2 of the cell's half-width of 10


def test_draws_check_does_not_compare_outputs_keyed_differently():
    c = _draws_check()
    other = _draws_output()
    other['cells'][0]['geography'] = 'geo02'
    assert c.compare(_draws_output(), other) == {'identical': False, 'same_keys': False, 'values': 0, 'max_rel_dev': None, 'max_dev_in_half_widths': None}


def test_draws_check_puts_the_frozen_adapter_files_in_a_copy_of_the_package(tmp_path):
    """The copy carries the fingerprint of the freeze record; the released files do not."""
    c = _draws_check()
    package = c.frozen_package(tmp_path)
    assert results.adapter_hash('pymc', package / 'osstudy') == '1e9aa04061cd3034' != results.adapter_hash('pymc')
    assert not (package / 'osstudy' / 'viewer_static').exists()


def test_draws_check_runs_differ_in_what_they_name_only():
    c = _draws_check()
    assert all(len(r) == 5 and r[4] in ('shared', 'new', 'again', 'off', 'asof') for r in c.RUNS.values())
    names = list(c.RUNS)
    assert names.index('geo_cache_new') + 1 == names.index('geo_cache_again')       # the run that fills the cache comes first
    assert {r[:2] for r in c.RUNS.values()} == {('pymc/geo', 'base'), ('pymc/national', 'repair')}


# ---------------------------------------------------------------- D72: the per-capita test of PyMC-Marketing's geographic model

def _per_capita_check():
    import importlib.util
    spec = importlib.util.spec_from_file_location('pymc_geo_per_capita_check', ROOT / 'scripts' / 'pymc_geo_per_capita_check.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_per_capita_check_reads_the_bends_by_the_rule_fixed_before_the_fits():
    read = _per_capita_check().reading
    calm = [1.01] * 10
    assert read([0.94] * 8 + [1.0, 1.0], calm) == 'supported'
    assert read([0.94] * 7 + [1.0] * 3, calm) == 'unresolved'                 # seven are not eight, and three straight are not eight
    assert read([1.0] * 5 + [0.98, 1.02, 0.985] + [0.5, 0.5], calm) == 'not supported'
    assert read([0.97] * 10, calm) == 'unresolved'                             # neither below 0.95 nor within 0.02 of 1
    assert read([0.5] * 8, calm[:8]) == 'supported'                            # counted out of the ten planned
    assert read([0.5] * 7, calm[:7]) == 'unresolved'
    assert read([0.5] * 10, [1.01] * 7 + [1.2, 1.5, float('nan')]) == 'unresolved: chains disagree'
    assert read([0.5] * 10, [1.01] * 8 + [1.2, 1.5]) == 'supported'            # two fits whose chains disagree are not three
    with pytest.raises(ValueError):
        read([0.5] * 11, calm)


def test_per_capita_check_runs_no_step_twice_and_no_verification_out_of_place():
    pc = _per_capita_check()
    ledger = [{'kind': 'development', 'seconds': 61.0, 'fit': 'verification, per_capita off: google-reference-e02'},
              {'kind': 'exploration', 'seconds': 70.0, 'fit': 'pymc/geo@google-reference-e01'}]
    assert not pc.dev_recorded(ledger, 'pymc/geo@google-reference-e01') and not pc.dev_recorded([], 'pymc/geo@google-reference-e01')
    assert pc.dev_recorded(ledger + [{'kind': 'development', 'seconds': 20.0, 'fit': 'pymc/geo@google-reference-e01'}], 'pymc/geo@google-reference-e01')
    step = pc.verification_step
    assert step('before', False, 0) == 'run' and step('after', False, 10) == 'run'
    assert step('before', True, 10) == 'recorded' and step('after', True, 10) == 'recorded'      # a record is never written twice
    for when, stored in (('before', 1), ('before', 10), ('after', 0), ('after', 9)):               # not before once a fit is stored, not after until all are
        with pytest.raises(SystemExit):
            step(when, False, stored)
    with pytest.raises(ValueError):
        step('later', False, 10)


def test_per_capita_frame_divides_media_and_kpi_by_each_rows_population(monkeypatch):
    import os
    for name in ('JAX_PLATFORMS', 'PYTENSOR_FLAGS', 'XLA_FLAGS'):              # the adapter sets them on import; put them back afterwards
        monkeypatch.setenv(name, os.environ[name]) if name in os.environ else monkeypatch.delenv(name, raising=False)
    from osstudy.engines import pymc as eng
    df = pd.DataFrame({'geography': ['g1', 'g2', 'g1', 'g2'], 'population': [10.0, 40.0, 10.0, 40.0], 'kpi': [100.0, 800.0, 50.0, 400.0]})
    X = pd.DataFrame({'date': [1, 1, 2, 2], 'geo': ['g1', 'g2', 'g1', 'g2'], 'a': [10.0, 80.0, 20.0, 40.0], 'b': [0.0, 4.0, 5.0, 8.0], 't': [0.0, 0.0, 1.0, 1.0]})
    before = X.copy()
    Xp, y, pop = eng._per_capita(X, df, ['a', 'b'])
    assert Xp['a'].tolist() == [1.0, 2.0, 2.0, 1.0] and Xp['b'].tolist() == [0.0, 0.1, 0.5, 0.2]
    assert y.tolist() == [10.0, 20.0, 5.0, 10.0] and pop.to_dict() == {'g1': 10.0, 'g2': 40.0}
    assert Xp[['date', 'geo', 't']].equals(before[['date', 'geo', 't']]) and X.equals(before)       # nothing else moves; the input is not changed
    inf, nan = float('inf'), float('nan')
    for bad in ([10.0, 40.0, 11.0, 40.0], [10.0, 0.0, 10.0, 0.0], [-1.0, 40.0, -1.0, 40.0],       # a population that varies, or is not positive,
                [10.0, 40.0, nan, 40.0], [inf] * 4, [10.0, inf, 10.0, inf]):                       # or is missing in one week, or infinite (D74)
        with pytest.raises(ValueError):
            eng._per_capita(X, df.assign(population=bad), ['a', 'b'])
