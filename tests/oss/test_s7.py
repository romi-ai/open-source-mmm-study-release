"""Tests of S7, the spread across Robyn's cluster representatives (docs/oss_laptop_v1/decisions.md D49):
the three rebuild checks, the identification of the representatives, the reproduction check, the
chance baseline and the per-fit and per-generator summaries, each with a pass and a failure; the cap;
the order; and the companion's copy of the frozen adapter."""
import importlib.util
import json
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from osstudy import results
from osstudy.config import ROOT, load

spec = importlib.util.spec_from_file_location('robyn_representatives_check', ROOT / 'scripts' / 'robyn_representatives_check.py')
s7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s7)

RSCRIPT = shutil.which('Rscript') or '/opt/homebrew/bin/Rscript'
LIB = ROOT / 'scripts' / 'robyn_representatives_lib.R'


@pytest.fixture()
def study(tmp_path, monkeypatch):
    for k, d in (('OSSTUDY_DATA', 'data'), ('OSSTUDY_TRUTH', 'truth'), ('OSSTUDY_RESULTS', 'results')):
        monkeypatch.setenv(k, str(tmp_path / d))
    return load()


def r_json(code: str):
    """Evaluate R code after sourcing the S7 library; the code's last value is returned through JSON."""
    prog = f'suppressPackageStartupMessages(library(jsonlite)); source("{LIB}"); .v <- local({{ {code} }}); cat(toJSON(.v, auto_unbox = TRUE, digits = NA, null = "null"))'
    out = subprocess.run([RSCRIPT, '-e', prog], capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(out.stderr)
    return json.loads(out.stdout)


# ---------------------------------------------------------------- the R companion

def test_companion_copies_the_frozen_adapters_run_verbatim():
    adapter = (ROOT / 'osstudy' / 'engines' / 'robyn.R').read_text().splitlines()
    companion = (ROOT / 'scripts' / 'robyn_representatives.R').read_text().splitlines()
    block = adapter[37:135]                      # lines 38 to 135: arguments, data, Robyn's run and clustering
    assert block[0].startswith('suppressPackageStartupMessages') and block[-1] == 't_outputs <- Sys.time()'
    starts = [i for i in range(len(companion)) if companion[i:i + len(block)] == block]
    assert len(starts) == 1


def test_frozen_adapter_files_are_unchanged():
    for f in ('robyn.R', 'robyn.py', '_common.py'):
        assert (ROOT / 'osstudy' / 'engines' / f).read_bytes() == (ROOT / 'frozen_adapters' / 'engines' / f).read_bytes()


def test_media_and_prophet_checks_pass_and_fail():
    r = r_json('x <- c(1, 2, 3, 4); list(ok = check_series(x * (1 + 1e-10), x, 1e-8), bad = check_series(x * (1 + 1e-6), x, 1e-8),'
               ' prophet_ok = check_series(x + 1e-5, x, 1e-4), prophet_bad = check_series(x + 1e-2, x, 1e-4))')
    assert r['ok']['pass'] and r['ok']['dev'] < 1e-8
    assert not r['bad']['pass'] and r['bad']['dev'] > 1e-8
    assert r['prophet_ok']['pass'] and not r['prophet_bad']['pass']


def test_reconstruction_check_passes_and_fails():
    r = r_json('''
      xdv <- data.frame(depVarHat = c(10, 12, 14), a = c(1, 2, 3), b = c(4, 5, 6))
      terms <- list(a = c(1, 2, 3), b = c(4, 5, 6))
      list(ok = check_reconstruction(c(10, 12, 14), terms, xdv, 12, 1e-6),
           off_term = check_reconstruction(c(10, 12, 14), list(a = c(1, 2, 3), b = c(4, 5, 6.01)), xdv, 12, 1e-6),
           off_fit = check_reconstruction(c(10, 12, 14.5), terms, xdv, 12, 1e-6),
           missing = check_reconstruction(c(10, 12, 14), list(a = c(1, 2, 3), z = c(0, 0, 0)), xdv, 12, 1e-6))''')
    assert r['ok']['pass'] and r['ok']['fit_dev'] == 0 and r['ok']['worst_dev'] == 0
    assert not r['off_term']['pass'] and r['off_term']['worst_term'] == 'b'
    assert abs(r['off_term']['worst_dev'] - 0.01 / 12) < 1e-12
    assert not r['off_fit']['pass'] and abs(r['off_fit']['fit_dev'] - 0.5 / 12) < 1e-12
    assert not r['missing']['pass'] and 'z' in r['missing']['error']


def test_identification_copies_both_branches_of_the_frozen_rule():
    r = r_json('''
      rhp <- data.frame(solID = c("1_1_1", "2_5_3", "3_9_2", "4_2_8"), top_sol = c(TRUE, FALSE, TRUE, TRUE),
                        nrmse = c(0.30, 0.01, 0.20, 0.25), nrmse_val = c(0.5, 0.5, 0.9, 0.1))
      list(lowest = identify_representatives(rhp, NULL, FALSE), empty_id = identify_representatives(rhp, "", FALSE),
           validation = identify_representatives(rhp, NULL, TRUE), robyn = identify_representatives(rhp, "1_1_1", FALSE),
           outside = identify_representatives(rhp, "2_5_3", FALSE))''')
    lo = r['lowest']
    assert lo['representatives'] == ['1_1_1', '3_9_2', '4_2_8']          # 2_5_3 is not a representative, despite the lowest NRMSE
    assert lo['selected'] == '3_9_2' and lo['selection_rule'] == 'top_sol with the lowest NRMSE' and lo['selected_is_representative']
    assert r['empty_id']['selected'] == '3_9_2'
    assert r['validation']['selected'] == '4_2_8'
    assert r['robyn']['selected'] == '1_1_1' and r['robyn']['selection_rule'] == 'selectID'
    assert r['outside']['selected'] == '2_5_3' and not r['outside']['selected_is_representative']


def test_identification_fails_without_representatives():
    with pytest.raises(RuntimeError, match='no cluster top solutions'):
        r_json('identify_representatives(data.frame(solID = "1_1_1", top_sol = FALSE, nrmse = 0.1), NULL, FALSE)')


# ---------------------------------------------------------------- reproduction

def _engine(model, nrmse, fitted, contrib):
    return {'engine_version': 'Robyn 3.12.1', 'diagnostics': {'models': {'all': {'selected_model': model, 'nrmse': nrmse}}},
            'fitted': [{'window': w, 'date': d, 'fitted': v} for (w, d), v in fitted.items()],
            'totals': [{'window': w, 'channel': c, 'contribution': v} for (w, c), v in contrib.items()]}


def _refit(model, nrmse, fitted, contrib, status='ok'):
    rep = {'solID': model, 'status': status, 'nrmse': nrmse}
    if status == 'ok':
        rep['engine'] = _engine(model, nrmse, fitted, contrib)
    return {'engine_version': 'Robyn 3.12.1', 'mean_train_kpi': 1000.0, 'selection': {'selected': model}, 'representatives': [rep],
            'pareto': [{'solID': model}, {'solID': '3_125_13'}]}


FITTED = {('train', '2023-07-02'): 1000.0, ('test', '2025-07-06'): 990.0}
CONTRIB = {('train', 'ch01'): 300.0, ('test', 'ch01'): 40.0}


def test_reproduction_separates_bitwise_tolerance_and_failure():
    frozen = _engine('3_125_13', 0.05, FITTED, CONTRIB)
    assert s7.reproduction(frozen, _refit('3_125_13', 0.05, FITTED, CONTRIB))['reproduction'] == 'bitwise'
    near = {k: v + 1e-4 for k, v in FITTED.items()}                         # 1e-7 of the mean KPI
    r = s7.reproduction(frozen, _refit('3_125_13', 0.05, near, CONTRIB))
    assert r['reproduction'] == 'within 1e-6' and abs(r['max_dev_of_mean_kpi'] - 1e-7) < 1e-12
    far = {k: v + 0.01 for k, v in CONTRIB.items()}                          # 1e-5 of the mean KPI
    assert s7.reproduction(frozen, _refit('3_125_13', 0.05, FITTED, far))['reproduction'] == 'not reproduced'
    other = s7.reproduction(frozen, _refit('2_7_4', 0.05, FITTED, CONTRIB))
    assert other['reproduction'] == 'not reproduced' and other['why'] == 'a different model was selected'
    failed = s7.reproduction(frozen, _refit('3_125_13', 0.05, FITTED, CONTRIB, status='failed'))
    assert failed['reproduction'] == 'not reproduced' and 'failed' in failed['why']


# ---------------------------------------------------------------- chance baseline and summaries

def _reps(errors, gains, selected, failed=0):
    rows = [{'solID': f'm{i}', 'selected': i == selected, 'status': 'ok', 'train_contrib_err_media': e, 'alloc_gain_realized_pct': g,
             'train_media_err_rel': -e, 'train_misallocation': e / 2, 'test_mape': 5.0, 'zero_curves': 0, 'alloc_gain_predicted_pct': 10.0}
            for i, (e, g) in enumerate(zip(errors, gains))]
    rows += [{'solID': f'f{i}', 'selected': False, 'status': 'failed'} for i in range(failed)]
    return pd.DataFrame(rows)


def test_rank_of_the_selected_representative():
    vals, sel = pd.Series([40.0, 20.0, 60.0, 20.0]), pd.Series([True, False, False, False])
    assert s7.rank_of_selected(vals, sel, 'low') == (3.0, 4)                 # two lower values; tied ones share a rank
    assert s7.rank_of_selected(vals, sel, 'high') == (2.0, 4)
    assert s7.rank_of_selected(pd.Series([10.0, 30.0]), pd.Series([True, False]), 'low') == (1.0, 2)
    k, n = s7.rank_of_selected(pd.Series([np.nan, 30.0]), pd.Series([True, False]), 'low')
    assert np.isnan(k) and n == 1                                             # the selected has no value: no rank


def test_per_refit_summary_and_chance_values():
    row = s7.per_refit(_reps([40.0, 20.0, 60.0, 30.0], [1.0, -2.0, 3.0, 0.5], selected=0, failed=1))
    assert row['n'] == 4 and row['failed_rebuilds'] == 1 and row['selected_passed']
    assert (row['train_contrib_err_media_min'], row['train_contrib_err_media_median'], row['train_contrib_err_media_max']) == (20.0, 35.0, 60.0)
    assert row['train_contrib_err_media_selected'] == 40.0
    assert row['rank_contrib_err'] == 3 and row['rank_contrib_err_chance'] == 2.5 and row['some_better_contrib_err']
    assert row['rank_realized_gain'] == 2 and row['some_better_realized_gain']
    assert row['some_better_contrib_err_chance'] == 0.75
    assert row['lowest_error_solID'] == 'm1' and row['alloc_gain_realized_pct_lowest_error_rep'] == -2.0
    best = s7.per_refit(_reps([10.0, 20.0], [5.0, 1.0], selected=0))
    assert best['rank_contrib_err'] == 1 and best['some_better_contrib_err'] is False and best['some_better_realized_gain'] is False


def test_per_refit_without_a_passing_selected_representative():
    reps = _reps([20.0, 30.0], [1.0, 2.0], selected=None)
    reps = pd.concat([reps, pd.DataFrame([{'solID': 'sel', 'selected': True, 'status': 'failed'}])], ignore_index=True)
    row = s7.per_refit(reps)
    assert not row['selected_passed'] and np.isnan(row['rank_contrib_err']) and row['some_better_contrib_err'] is None
    assert np.isnan(row['train_contrib_err_media_selected'])


def test_per_generator_counts_against_the_chance_sum():
    fits = pd.DataFrame([{'family': 'google', 'dataset': f'google-reference-e0{i}', 'status': 'ok', **s7.per_refit(r)}
                         for i, r in enumerate([_reps([40.0, 20.0, 60.0], [1.0, 2.0, 3.0], 0), _reps([10.0, 20.0], [5.0, 1.0], 0),
                                                _reps([10.0, 20.0, 30.0, 40.0], [1.0, 2.0, 3.0, 4.0], 3)], 1)])
    g = s7.per_generator(fits).iloc[0]
    assert g['refits'] == 3 and g['completed'] == 3
    assert g['some_better_contrib_err'] == 2 and abs(g['some_better_contrib_err_chance'] - (2 / 3 + 1 / 2 + 3 / 4)) < 1e-12
    assert g['some_better_realized_gain'] == 1                                # only the first refit: the third selects the best gain
    assert g['rank_contrib_err__max'] == 4 and g['n__min'] == 2


def test_zero_curves_counts_identically_zero_curves_only():
    resp = {'status': 'ok', 'curves': [{'values': [0.0, 0.0, 0.0]}, {'values': [0.0, 1.0, 2.0]}, {'values': [-1e-9, 0.0, 0.0]}]}
    assert s7.zero_curves({'response': resp}) == 2
    assert s7.zero_curves({'response': {'status': 'failed'}}) is None


# ---------------------------------------------------------------- order, cap and paths

def test_order_puts_the_dataset_number_outside_the_generators(study):
    fits = s7.order(study)
    assert len(fits) == 30 and [f.dataset.key for f in fits[:4]] == [f'{f}-reference-e01' for f in study.families] + [f'{list(study.families)[0]}-reference-e02']
    assert {f.cell.configuration for f in fits} == {'robyn/national'}


def test_cap_counts_the_s7_ledger_only_and_reserves_a_full_deadline(study):
    assert s7.ledger_path(study) == study.results_dir / 'sensitivity' / 's7' / 'ledger.jsonl'
    assert not s7.ledger_path(study).match(f'sensitivity/*/{study.version}/ledger.jsonl')     # outside the D16 budget sum
    results.append_jsonl(study.results_dir / 'sensitivity' / 's4' / study.version / 'ledger.jsonl', {'kind': 'sensitivity', 'seconds': 50 * 3600})
    assert s7.budget_allows(study)[0]
    results.append_jsonl(s7.ledger_path(study), {'kind': 's7', 'seconds': 14.5 * 3600})
    assert s7.budget_allows(study)[0]                                          # 14.5 + 0.5 = 15
    results.append_jsonl(s7.ledger_path(study), {'kind': 'development', 'seconds': 1.0})
    assert not s7.budget_allows(study)[0]


def test_run_stops_at_the_cap_and_records_nothing_else(study, monkeypatch):
    results.append_jsonl(s7.ledger_path(study), {'kind': 's7', 'seconds': 14.9 * 3600})
    monkeypatch.setattr(s7, 'run_process', lambda *a, **k: pytest.fail('a run started past the cap'))
    logs = []
    s7.run(log=logs.append)
    assert any('budget-limited' in m for m in logs)
    assert not (s7.s7_dir(study) / 'refits').exists()


def test_ties_with_the_selected_representative_are_counted():
    sel = pd.Series([True, False, False, False])
    assert s7.tied_with_selected(pd.Series([2.0, 2.0, 2.0, 5.0]), sel) == 2
    assert s7.tied_with_selected(pd.Series([2.0, 3.0, 4.0, 5.0]), sel) == 0
    assert np.isnan(s7.tied_with_selected(pd.Series([np.nan, 3.0, 4.0, 5.0]), sel))
    row = s7.per_refit(_reps([40.0, 20.0, 60.0], [1.0, 1.0, 3.0], selected=0))
    assert row['tied_realized_gain'] == 1 and row['rank_realized_gain'] == 2 and row['tied_contrib_err'] == 0


def test_selected_metrics_against_the_frozen_scorecard():
    same = {f'{m}_selected': 1.5 for m in s7.METRICS} | {f'{m}_frozen': 1.5 for m in s7.METRICS}
    r = s7.metrics_vs_frozen(same)
    assert r['metrics_reproduced'] and r['metrics_max_abs_diff_vs_frozen'] == 0 and r['metrics_one_sided'] is None
    off = {**same, 'alloc_gain_realized_pct_frozen': 1.5 + 1e-6}
    r = s7.metrics_vs_frozen(off)
    assert not r['metrics_reproduced'] and abs(r['metrics_max_abs_diff_vs_frozen'] - 1e-6) < 1e-12
    missing = {**same, 'zero_curves_frozen': np.nan}
    r = s7.metrics_vs_frozen(missing)
    assert not r['metrics_reproduced'] and r['metrics_one_sided'] == 'zero_curves'
    assert not s7.metrics_vs_frozen({})['metrics_reproduced']


def test_store_replaces_a_datasets_earlier_representative_records(study):
    fit = s7.order(study)[0]

    def result(ids):
        return {'run': {'status': 'ok', 'attempt_id': 'a'}, 'provenance': {},
                'engine': {'representatives': [{'solID': i, 'status': 'ok', 'selected': i == ids[0], 'engine': {}} for i in ids]
                           + [{'solID': 'bad', 'status': 'failed', 'selected': False}]}}
    assert s7.store(study, fit, result(['1_1_1', '2_2_2'])) == 2
    assert s7.store(study, fit, result(['3_3_3'])) == 1
    left = sorted(p.stem for p in s7.rep_path(study, fit, 'x').parent.glob('*.json'))
    assert left == ['3_3_3']
    assert json.loads(s7.rep_path(study, fit, '3_3_3').read_text())['run']['selected'] is True


def test_distinct_values_expose_ties_the_chance_values_assume_away():
    # the reviewer's case: the selected representative worst of three on realized gain, the other two tied
    row = s7.per_refit(_reps([10.0, 20.0, 30.0], [1.0, 3.0, 3.0], selected=0))
    assert row['rank_realized_gain'] == 3 and row['tied_realized_gain'] == 0
    assert row['rank_realized_gain_n'] == 3 and row['rank_realized_gain_distinct'] == 2      # the tie shows here, not in the tie count
    assert row['rank_contrib_err_distinct'] == 3
    assert s7.distinct_values(pd.Series([1.0, np.nan, 1.0])) == 1


def test_reproduction_says_whether_the_frozen_model_is_among_the_pareto_models():
    frozen = _engine('3_125_13', 0.05, FITTED, CONTRIB)
    assert s7.reproduction(frozen, _refit('2_7_4', 0.05, FITTED, CONTRIB))['frozen_model_in_pareto'] is True
    refit = _refit('2_7_4', 0.05, FITTED, CONTRIB)
    refit['pareto'] = [{'solID': '2_7_4'}]
    assert s7.reproduction(frozen, refit)['frozen_model_in_pareto'] is False
