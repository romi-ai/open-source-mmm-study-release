"""Sensitivity analyses after the evaluation (docs/oss_laptop_v1/decisions.md D16). They never touch
the frozen results: each writes its own tree, results/<version>/sensitivity/<name>/<version>/ (fits,
attempts, ledger), selected through OSSTUDY_RESULTS, and the budget counts every tree's ledger.

  s1  Harmonized convergence monitoring (D15, point 1). Meridian's adapter monitors every posterior
      variable, derived ones included; PyMC-Marketing's monitors its free parameters and the channel
      contributions, as protocol s6 asks. The 'harmonized' policy leaves out the two Meridian
      variables that are deterministic functions of other monitored ones: mu_t (of knot_values) and
      beta_m (of roi_m, under the ROI prior every configuration uses). tau_g, beta_gm and gamma_gc
      stay: they stand for sampled per-geography deviates that Meridian does not store.
        s1-eval    every Meridian fit of the evaluation roster refit at its frozen settings variant
                   with per-variable diagnostics, so both policies judge the same fits; the frozen
                   policy must reproduce the frozen verdict
        s1-screen  every Meridian cell the screen rejected at its base settings piloted again at
                   base, and, while still rejected as unconverged, at the repaired configuration,
                   judged by the harmonized policy with the same early rejection; a cell so
                   admitted that the frozen roster lacks is then evaluated on its ten seeds
  s2  Meridian with training-only KPI scaling and its default prior on the training weeks (D15,
      point 2): every Meridian fit of the evaluation roster refit at its frozen settings variant with
      OSSTUDY_MERIDIAN_KPI_SCALING=training.
  s3  Meridian with training-only media history (D16, S3): every Meridian fit of the evaluation
      roster refit at its frozen settings variant with OSSTUDY_MERIDIAN_MEDIA_HISTORY=training, so
      its media starts at the first training week, as PyMC-Marketing's and Robyn's do, instead of
      26 initialization weeks earlier.
  s4  Robyn with a longer search (D16, S4): Robyn national fits of the frozen evaluation roster refit
      with iterations 10,000 per trial instead of 2,000 (OSSTUDY_SET={"iterations": 10000}), trials,
      seed, ranges and everything else frozen; the reference profile, seeds 1 to --seeds, as far as the
      budget allows. Robyn's own convergence messages are compared with the frozen fits' as well.

  report     results/<version>/sensitivity/report.md and CSVs from the trees and the frozen results.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import results, runner, scoring, screen
from .config import ROOT, Cell, Dataset, Fit, Study, load, location

DERIVED = {'meridian': {'mu_t', 'beta_m'}}      # deterministic functions of other monitored variables
PRACTITIONER_RHAT = 1.2       # Meridian's documented model health check (decisions.md D17); ESS and divergences not used
MAX_SLEEP_REATTEMPTS = 2


# The frozen results tree, read once at import: `tree` later points OSSTUDY_RESULTS at a sensitivity
# tree for this process and its children (fit adapters, which never import this module).
FROZEN_RESULTS = location('OSSTUDY_RESULTS')


def _frozen_dir(study: Study) -> Path:
    return FROZEN_RESULTS / study.version


def tree(name: str) -> Study:
    """The study with its results directory switched to the analysis' own tree (this process and its
    children)."""
    study = load()
    os.environ['OSSTUDY_RESULTS'] = str(_frozen_dir(study) / 'sensitivity' / name)
    return study


def _all_hours(study: Study) -> float:
    total = 0.0
    for p in [_frozen_dir(study) / 'ledger.jsonl', *(_frozen_dir(study) / 'sensitivity').glob(f'*/{study.version}/ledger.jsonl')]:
        total += sum(e['seconds'] for e in results.read_jsonl(p)) / 3600.0
    return total


def _budget_allows(study: Study) -> tuple[bool, str]:
    al, need = study.execution['allowance_h'], study.execution['timeout_min'] / 60.0
    used = _all_hours(study)
    cap = al['total'] - al['reserve_non_fitting']
    return (used + need <= cap), f'{used:.2f} h used of the {cap} h fitting cap (frozen and sensitivity ledgers together)'


# ---------------------------------------------------------------- policies

def verdict(study: Study, result: dict, policy: str) -> tuple[str, str | None]:
    """'frozen' is results.verdict; 'harmonized' recomputes a Meridian verdict from its per-variable
    diagnostics without the DERIVED variables (other platforms: unchanged); 'practitioner' (D17)
    accepts a completed Bayesian fit with finite outputs whose worst R-hat, over every monitored
    scalar of every component model, is below PRACTITIONER_RHAT (Robyn: unchanged)."""
    if policy == 'practitioner':
        v, why = results.verdict(study, result)
        d = ((result.get('engine') or {}).get('diagnostics') or {})
        if result['run']['status'] != 'ok' or not d.get('bayesian') or v == 'failed_checks':
            return v, why
        problems = []
        for name, m in (d.get('models') or {'model': d}).items():
            rh = m.get('rhat_max')
            if rh is None or not np.isfinite(rh) or not m.get('finite', False):
                problems.append(f'{name}: diagnostics missing or not finite')
            elif rh >= PRACTITIONER_RHAT:
                problems.append(f'{name}: R-hat {rh:.3f} >= {PRACTITIONER_RHAT}')
        return ('unconverged', '; '.join(problems)) if problems else ('accepted', None)
    if policy == 'frozen' or result['run']['status'] != 'ok' or result['run']['cell'].split('/')[2] != 'meridian':
        return results.verdict(study, result)
    # The frozen policy's output checks apply unchanged, and a record without diagnostics is not accepted.
    v, why = results.verdict(study, result)
    if v == 'failed_checks':
        return v, why
    models = (result['engine'].get('diagnostics') or {}).get('models')
    if not models:
        return 'unconverged', 'no per-model diagnostics'
    rules = study.acceptance['bayesian']
    problems = []
    for name, m in models.items():
        per = m.get('per_variable')
        if not per:
            return 'unconverged', f'{name}: no per-variable diagnostics (refit needed)'
        kept = {v: d for v, d in per.items() if v not in DERIVED['meridian']}
        vals = [d for d in kept.values() if d['n_scalars']]
        if not all(d['finite'] for d in kept.values()) or not vals:
            problems.append(f'{name}: diagnostics missing or not finite')
            continue
        rhat, bulk, tail = max(d['rhat_max'] for d in vals), min(d['ess_bulk_min'] for d in vals), min(d['ess_tail_min'] for d in vals)
        div = m.get('divergences')
        if rhat > rules['rhat_max']:
            problems.append(f'{name}: R-hat {rhat:.3f} > {rules["rhat_max"]}')
        if bulk < rules['ess_bulk_min']:
            problems.append(f'{name}: bulk ESS {bulk:.0f} < {rules["ess_bulk_min"]}')
        if tail < rules['ess_tail_min']:
            problems.append(f'{name}: tail ESS {tail:.0f} < {rules["ess_tail_min"]}')
        if div is None or div > rules['divergences_max']:
            problems.append(f'{name}: {div} divergent transitions > {rules["divergences_max"]}')
    return ('unconverged', '; '.join(problems)) if problems else ('accepted', None)


# ---------------------------------------------------------------- running

def _fit(study: Study, fit: Fit, extra_env: dict | None, log) -> dict | None:
    existing = results.read(study, fit)
    if existing is not None and existing['run']['status'] != 'void_sleep':
        return existing
    res = None
    for _ in range(1 + MAX_SLEEP_REATTEMPTS):
        ok, why = _budget_allows(study)
        if not ok:
            log(f'STOPPED: budget: {why}')
            return None
        runner.wait_for_quiet(log)
        res = runner.run_fit(fit, study, kind='sensitivity', extra_env=extra_env)
        v1, _ = verdict(study, res, 'frozen')
        v2, why2 = verdict(study, res, 'harmonized')
        v3, _ = verdict(study, res, 'practitioner')
        log(f'{fit.key}: frozen policy {v1}, harmonized {v2}, practitioner {v3} in {res["run"]["runtime_s"] / 60:.2f} min'
            + (f' ({str(why2)[:120]})' if v2 != 'accepted' else ''))
        if res['run']['status'] != 'void_sleep':
            return res
    log(f'STOPPED: {fit.key} voided by sleep {1 + MAX_SLEEP_REATTEMPTS} times; not a measurement, no decision; rerun to resume')
    return None                                          # the callers stop without a decision, as for the budget


def _strip_minutes(record: dict) -> None:
    """Drop the unrounded working field of the pilots before a record is written."""
    for t in record['tried']:
        for p in t['pilots']:
            p.pop('_minutes', None)


def _frozen_roster(study: Study) -> tuple[list, dict]:
    frozen = json.loads((_frozen_dir(study) / 'freeze.json').read_text())
    return [Cell.parse(k) for k in frozen['roster']['cells']], frozen['roster'].get('variants', {})


def run_eval(name: str, extra_env: dict | None = None, log=print, platform: str = 'meridian',
             profiles: tuple | None = None, seeds: int | None = None) -> None:
    """Every fit of `platform` on the frozen evaluation roster, at its frozen variant, in the analysis'
    tree; `profiles` and `seeds` (1 to seeds) narrow the roster. Seeds are the outer loop, so a run
    the budget stops leaves the families balanced up to the last complete seed."""
    study = tree(name)
    cells, variants = _frozen_roster(study)
    for k in range(1, int(seeds or study.raw['stages']['eval']) + 1):
        for cell in cells:
            if cell.platform != platform or (profiles and cell.profile not in profiles):
                continue
            if _fit(study, Fit(cell, Dataset(cell.family, cell.profile, 'eval', k), variants.get(cell.key, 'base')), extra_env, log) is None:
                return
    log(f'{name} evaluation refits complete')


def run_screen(log=print) -> dict:
    """s1-screen: the base-rejected Meridian cells under the harmonized policy; then the evaluation of
    any cell so admitted that the frozen roster lacks."""
    study = tree('s1')
    frozen_screen = json.loads((_frozen_dir(study) / 'screen.json').read_text())
    cells, _ = _frozen_roster(study)
    on_roster = {c.key for c in cells}
    budget = study.execution['budget_min']
    path = study.results_dir / 'screen_harmonized.json'
    decisions = json.loads(path.read_text()) if path.exists() else {}
    for cell in study.cells():
        d = frozen_screen.get(cell.key) or {}
        if cell.platform != 'meridian' or d.get('decision') != 'rejected' or cell.key in decisions:
            continue
        record = {'cell': cell.key, 'frozen_screen': d['decision'], 'tried': []}
        for variant in ('base', 'repair'):
            pilots = []
            for k in range(1, int(study.raw['stages']['dev']) + 1):
                res = _fit(study, Fit(cell, Dataset(cell.family, cell.profile, 'dev', k), variant), None, log)
                if res is None:
                    return decisions
                v, why = verdict(study, res, 'harmonized')
                pilots.append({'dataset': res['run']['dataset'], 'verdict': v, 'why': why, 'runtime_min': round(res['run']['runtime_s'] / 60, 3),
                               'frozen_policy': verdict(study, res, 'frozen')[0], '_minutes': res['run']['runtime_s'] / 60})
                if v != 'accepted':
                    break
            record['tried'].append({'variant': variant, 'pilots': pilots})
            if all(p['verdict'] == 'accepted' for p in pilots) and len(pilots) == int(study.raw['stages']['dev']):
                mean = sum(p.pop('_minutes') for p in pilots) / len(pilots)              # unrounded, as screen.decide (D28)
                record.update(decision='admitted' if mean <= budget['frequent'] else 'costly', variant=variant, mean_runtime_min=round(mean, 3))
                break
            if pilots[-1]['verdict'] != 'unconverged':
                break
        record.setdefault('decision', 'rejected')
        _strip_minutes(record)
        decisions[cell.key] = record
        results.write_json(path, decisions)
        log(f'== {cell.key}: harmonized screen {record["decision"]}' + (f' at {record.get("variant")}' if record.get('variant') else ''))
    for key, r in decisions.items():
        if r['decision'] == 'admitted' and key not in on_roster:
            cell = Cell.parse(key)
            for k in range(1, int(study.raw['stages']['eval']) + 1):
                if _fit(study, Fit(cell, Dataset(cell.family, cell.profile, 'eval', k), r['variant']), None, log) is None:
                    return decisions
    log('s1 screen complete')
    return decisions


def _read_at(root: Path, fit: Fit) -> dict | None:
    """A fit's stored result in the results tree `root` (the frozen tree, or an analysis' tree)."""
    c = fit.cell
    conf = c.configuration.replace('/', '__') + ('' if fit.variant == 'base' else f'__{fit.variant}')
    p = root / 'fits' / fit.dataset.stage / c.family / c.profile / conf / f'{fit.dataset.key}.json'
    return json.loads(p.read_text()) if p.exists() else None


def run_practitioner(log=print) -> dict:
    """D17: every cell screened under the practitioner policy with the frozen procedure (frozen pilot
    fits reused, a pilot the frozen screen never ran is run here); then the ten evaluation seeds of
    every cell so admitted that the frozen roster lacks."""
    study = tree('practitioner')
    frozen_root = _frozen_dir(study)
    path = study.results_dir / 'screen_practitioner.json'
    decisions = json.loads(path.read_text()) if path.exists() else {}
    budget, n_pilots = study.execution['budget_min'], int(study.raw['stages']['dev'])
    for cell in study.cells():
        if cell.key in decisions:
            continue
        record = {'cell': cell.key, 'tried': []}
        for variant in ('base', 'repair'):
            if variant == 'repair' and cell.platform not in study.repair_settings:
                break
            pilots = []
            for k in range(1, n_pilots + 1):
                fit = Fit(cell, Dataset(cell.family, cell.profile, 'dev', k), variant)
                res, source = _read_at(frozen_root, fit), 'frozen'
                if res is None or res['run']['status'] == 'void_sleep':
                    res, source = _fit(study, fit, None, log), 'practitioner run'
                    if res is None:
                        return decisions
                v, why = verdict(study, res, 'practitioner')
                pilots.append({'dataset': fit.dataset.key, 'verdict': v, 'why': why, 'runtime_min': round(res['run']['runtime_s'] / 60, 3),
                               'source': source, '_minutes': res['run']['runtime_s'] / 60})
                if v != 'accepted':
                    break
            record['tried'].append({'variant': variant, 'pilots': pilots})
            if len(pilots) == n_pilots and all(p['verdict'] == 'accepted' for p in pilots):
                mean = sum(p.pop('_minutes') for p in pilots) / n_pilots                  # unrounded, as screen.decide (D28)
                record.update(decision='admitted' if mean <= budget['frequent'] else 'costly', variant=variant, mean_runtime_min=round(mean, 3))
                break
            if pilots[-1]['verdict'] != 'unconverged':
                break
        record.setdefault('decision', 'rejected')
        _strip_minutes(record)
        decisions[cell.key] = record
        results.write_json(path, decisions)
        log(f'== {cell.key}: practitioner screen {record["decision"]}' + (f' at {record.get("variant")}' if record.get('variant') else ''))
    on_roster = {c.key for c in _frozen_roster(study)[0]}
    for key, r in decisions.items():
        if r['decision'] == 'admitted' and key not in on_roster:
            cell = Cell.parse(key)
            for k in range(1, int(study.raw['stages']['eval']) + 1):
                if _fit(study, Fit(cell, Dataset(cell.family, cell.profile, 'eval', k), r['variant']), None, log) is None:
                    return decisions
    log('practitioner analysis complete')
    return decisions


# ---------------------------------------------------------------- report

PAIRED = ['test_mape', 'train_contrib_err_media', 'train_media_err_rel', 'train_misallocation', 'train_roi_mdape',
          'train_coverage', 'alloc_regret_pct']


def _tree_rows(study: Study, name: str) -> pd.DataFrame:
    """One row per fit of an analysis' tree: both policies' verdicts and, for completed fits, every metric."""
    root = _frozen_dir(study) / 'sensitivity' / name / study.version / 'fits'
    off_ac = scoring.off_ac_attempts(study)          # timing flags (decisions.md D13), read from the frozen tree
    rows = []
    for p in sorted(root.glob('*/*/*/*/*.json')):
        res = json.loads(p.read_text())
        run = res['run']
        cell, ds = Cell.parse(run['cell']), Dataset.parse(run['dataset'])
        fit = Fit(cell, ds, run.get('settings_variant', 'base'))
        vf, _ = verdict(study, res, 'frozen')
        vh, wh = verdict(study, res, 'harmonized')
        vp, _ = verdict(study, res, 'practitioner')
        row = {'analysis': name, 'verdict_practitioner': vp, 'cell': cell.key, 'family': cell.family, 'profile': cell.profile, 'configuration': cell.configuration,
               'platform': cell.platform, 'dataset': ds.key, 'stage': ds.stage, 'seed_index': ds.index,
               'settings_variant': fit.variant, 'status': run['status'], 'verdict_frozen_policy': vf, 'verdict_harmonized': vh,
               'why_harmonized': wh, 'runtime_min': run['runtime_s'] / 60.0,
               'runtime_timed_min': run['runtime_s'] / 60.0 if run.get('power') == 'ac' and run['attempt_id'] not in off_ac else np.nan,
               'alloc_status': ((res.get('engine') or {}).get('response') or {}).get('status'),
               'native_not_converged': scoring._native_not_converged(res) if run['status'] == 'ok' else None}
        if run['status'] == 'ok':
            row.update(scoring.score_fit(study, fit, res))
        rows.append(row)
    return pd.DataFrame(rows)


def _rejudge_frozen(study: Study, fev: pd.DataFrame) -> pd.DataFrame:
    """The frozen evaluation rows with the practitioner verdict; a completed fit the strict rule rejected
    is scored here (the frozen scorecard scores accepted fits only)."""
    root, rows = _frozen_dir(study), []
    for r in fev.to_dict('records'):
        fit = Fit(Cell.parse(r['cell']), Dataset.parse(r['dataset']), r['settings_variant'])
        res = _read_at(root, fit)
        vp, _ = verdict(study, res, 'practitioner')
        r['verdict_practitioner'] = vp
        if r['verdict'] != 'accepted' and res['run']['status'] == 'ok' and vp == 'accepted':
            r.update(scoring.score_fit(study, fit, res))
        rows.append(r)
    return pd.DataFrame(rows)


def _practitioner_section(study: Study, fev: pd.DataFrame, out_dir: Path, rng) -> tuple[list, list]:
    from . import report as rep
    path = out_dir / 'practitioner' / study.version / 'screen_practitioner.json'
    if not path.exists():
        return [], []
    scr = json.loads(path.read_text())
    eff = screen.effective_decisions(study)
    st = pd.DataFrame([{'cell': k, 'strict': eff.get(k, {}).get('decision'), 'strict_variant': eff.get(k, {}).get('settings_variant'),
                        'practitioner': v['decision'], 'practitioner_variant': v.get('variant'),
                        'pilots': '; '.join(f"{t['variant']}: " + ', '.join(f"{p['verdict']} {p['runtime_min']:.1f} min" for p in t['pilots'])
                                            for t in v['tried'])} for k, v in scr.items()])
    st.to_csv(out_dir / 'practitioner_screen.csv', index=False)
    paths = [out_dir / 'practitioner_screen.csv']
    changed = st[st['strict'] != st['practitioner']]
    md = ['## Practitioner standard: Meridian\'s own health check, R-hat < 1.2 (decisions.md D17)\n',
          'A secondary analysis beside the preregistered strict standard (R-hat <= 1.01, ESS >= 400, no divergences), which '
          'stays primary. The same rule for Meridian and PyMC-Marketing: worst R-hat over every monitored scalar below 1.2; '
          'ESS and divergences reported, not used; the time rule unchanged. Current practice recommends R-hat <= 1.01: '
          'results admitted only by this rule carry that caveat.\n',
          f"- Screen: {st['practitioner'].value_counts().to_dict()} under the practitioner standard, against "
          f"{st['strict'].value_counts().to_dict()} under the strict one; cells whose decision changes:\n",
          rep._md(changed, ['cell', 'strict', 'strict_variant', 'practitioner', 'practitioner_variant', 'pilots'])]
    rj = _rejudge_frozen(study, fev)
    pt = _tree_rows(study, 'practitioner')
    pt = pt[pt['stage'] == 'eval'].rename(columns={'verdict_frozen_policy': 'verdict'}) if len(pt) else pt
    ev = pd.concat([rj, pt], ignore_index=True)
    ev['strict_accepted'] = ev['verdict'] == 'accepted'
    ev['verdict'] = ev['verdict_practitioner']
    ev.to_csv(out_dir / 'practitioner_fits.csv', index=False)
    paths.append(out_dir / 'practitioner_fits.csv')
    md += [f"- Evaluation fits: {int(ev['strict_accepted'].sum())} accepted under the strict standard, "
           f"{int((ev['verdict'] == 'accepted').sum())} under the practitioner one, of {len(ev)} "
           f"({len(pt)} of them in cells the practitioner standard newly admits).\n"]
    for gname, members in rep.GROUPS.items():
        a, pa = rep.group_tables(ev, study, gname, members, rng)
        if len(a):
            a.to_csv(out_dir / f'practitioner_accuracy_{gname}.csv', index=False)
            paths.append(out_dir / f'practitioner_accuracy_{gname}.csv')
            md += [f'### {gname} under the practitioner standard (common accepted subset)\n',
                   rep._md(a[a['common_subset'] > 0], ['family', 'profile', 'configuration', 'attempted', 'accepted', 'common_subset']
                           + [f'{x}_median' for x in PAIRED if f'{x}_median' in a.columns])]
    acc = ev[(ev['verdict'] == 'accepted') & ev['platform'].isin(['meridian', 'pymc'])].copy()
    acc['converged'] = np.where(acc['strict_accepted'], 'strict', 'practitioner only')
    strat = acc.groupby(['platform', 'family', 'converged']).agg(
        fits=('dataset', 'size'), **{f'{x}_median': (x, 'median') for x in ('train_contrib_err_media', 'train_media_err_rel', 'test_mape',
                                                                           'alloc_regret_pct')}).reset_index()
    strat.to_csv(out_dir / 'practitioner_strict_vs_loose.csv', index=False)
    paths.append(out_dir / 'practitioner_strict_vs_loose.csv')
    md += ['### Does strict convergence buy accuracy? Fits accepted by the strict standard against fits accepted only by the '
           'practitioner one (different seeds and cells: descriptive)\n', rep._md(strat, list(strat.columns))]
    # The pooled table mixes cells; within a cell the two groups share the data-generating setup.
    within = []
    for cell, g in acc.groupby('cell'):
        s, lo = g[g['strict_accepted']], g[~g['strict_accepted']]
        if len(s) >= 2 and len(lo) >= 2:
            within.append({'cell': cell, 'strict': len(s), 'practitioner_only': len(lo),
                           **{f'{x}_diff': lo[x].median() - s[x].median()
                              for x in ('train_contrib_err_media', 'test_mape', 'alloc_regret_pct')}})
    if within:
        w = pd.DataFrame(within)
        w.to_csv(out_dir / 'practitioner_strict_vs_loose_within.csv', index=False)
        paths.append(out_dir / 'practitioner_strict_vs_loose_within.csv')
        worse = int((w['train_contrib_err_media_diff'] > 0).sum())
        md += ['Within each cell with at least two fits in each group: median of the practitioner-only fits minus median of '
               'the strict fits (positive: the practitioner-only fits are worse).\n', rep._md(w, list(w.columns)),
               f"- Across these {len(w)} cells, the median difference is {w['train_contrib_err_media_diff'].median():+.1f} "
               f"points of contribution error, {w['test_mape_diff'].median():+.2f} of test MAPE and "
               f"{w['alloc_regret_pct_diff'].median():+.2f} of allocation regret; the practitioner-only fits have the larger "
               f"contribution error in {worse} of {len(w)}.\n"]
    return paths, md


def _paired_table(df: pd.DataFrame, fev: pd.DataFrame, key: list, name: str) -> tuple[pd.DataFrame, list]:
    """Per cell: acceptance in the frozen run and the refit, and the metrics paired over the seeds accepted in both."""
    m = df.merge(fev, on=key, how='left', suffixes=('', '_frozen'))
    rows = []
    for cell, g in m.groupby('cell'):
        row = {'cell': cell, 'fits': len(g), 'accepted_frozen': int((g['verdict'] == 'accepted').sum()),
               f'accepted_{name}': int((g['verdict_frozen_policy'] == 'accepted').sum()),
               f'accepted_{name}_harmonized': int((g['verdict_harmonized'] == 'accepted').sum())}
        both = g[(g['verdict'] == 'accepted') & (g['verdict_frozen_policy'] == 'accepted')]
        row['paired_seeds'] = len(both)
        for x in PAIRED:
            if x in both and f'{x}_frozen' in both:
                d = (both[x] - both[f'{x}_frozen']).dropna()
                row[f'{x}_frozen_median'] = float(both[f'{x}_frozen'].median()) if len(both) else np.nan
                row[f'{x}_{name}_median'] = float(both[x].median()) if len(both) else np.nan
                row[f'{x}_diff_median'] = float(d.median()) if len(d) else np.nan
        rows.append(row)
    return pd.DataFrame(rows), rows


S5_BOUNDS = [(0.5, 1.5), (0.7, 1.3), (0.8, 1.2), (0.9, 1.1)]      # the frozen bounds first (decisions.md D20)
S5_MULTIPLIERS = (0.5, 1.0, 1.5)


def _curve_bend(v) -> float:
    """slope between 1x and 1.5x over slope between 0.5x and 1x: 1 for a straight line, below 1 where the
    curve levels off."""
    v = np.asarray(v, float)
    return float((v[2] - v[1]) / (v[1] - v[0])) if v[1] > v[0] else float('nan')


def _s5_truth(ds_key: str) -> tuple[dict, dict]:
    """One dataset's oracles at every S5 bound (full and half resolution, as the frozen analysis) and the
    bend of every true curve (a worker of run_s5)."""
    from . import allocation
    study = load()
    cfg = study.scoring_allocation
    fine = int(cfg['oracle_units'])
    oracles, truth_bend = {}, {}
    for product, tr in allocation.responses(study, Dataset.parse(ds_key)).items():
        for b in S5_BOUNDS:
            m_star, r_star = allocation.oracle(tr, b, fine)
            _, r_half = allocation.oracle(tr, b, fine // 2)
            oracles[(ds_key, product, b)] = {'m': m_star, 'r': r_star, 'refine_pct': 100 * (r_star - r_half) / r_half,
                                             'r1': float(tr.value(np.ones((1, len(tr.channels)))).sum())}
        for i, c in enumerate(tr.channels):
            truth_bend[(ds_key, product, c)] = _curve_bend(tr.channel_value(i, np.array(S5_MULTIPLIERS)))
    return oracles, truth_bend


def run_s5(log=print) -> list:
    """S5 (decisions.md D20): the frozen allocation step rerun on every accepted evaluation fit's SAVED
    response curves under other optimizer conventions, with no refit: narrower per-channel bounds, and
    tied plans broken toward the existing plan instead of by scan order. Plans are valued on the true
    response against an oracle computed at the same bounds, as in the frozen analysis. Also records the
    shape of every saved curve and of the true curve over the allocation range."""
    from . import allocation
    study = load()
    cfg = study.scoring_allocation
    mg = allocation.grid(cfg['model_grid'])
    units, fine, tol = int(cfg['budget_units']), int(cfg['oracle_units']), float(cfg['oracle_refine_tol_pct'])
    frozen_dir = _frozen_dir(study)
    out_dir = frozen_dir / 'sensitivity'
    sc = pd.read_csv(frozen_dir / 'scorecard.csv')
    acc = sc[(sc['stage'] == 'eval') & (sc['verdict'] == 'accepted')]
    log(f's5: {len(acc)} accepted evaluation fits')
    from concurrent.futures import ProcessPoolExecutor
    oracles, truth_bend = {}, {}
    ds_keys = sorted(acc['dataset'].unique())
    with ProcessPoolExecutor() as ex:
        for o, t in ex.map(_s5_truth, ds_keys):
            oracles.update(o)
            truth_bend.update(t)
    log(f's5: oracles for {len(ds_keys)} datasets at {len(S5_BOUNDS)} bounds')
    fits, curves, excluded = [], [], []
    for _, r in acc.iterrows():
        fit = Fit(Cell.parse(r['cell']), Dataset.parse(r['dataset']), r['settings_variant'])
        rec = results.read(study, fit)
        resp = (rec or {}).get('engine', {}).get('response') or {}
        if resp.get('status') != 'ok':
            continue
        grid = np.asarray(resp['grid'], float)
        idx = [int(np.flatnonzero(np.isclose(grid, m))[0]) for m in S5_MULTIPLIERS]
        for c in resp['curves']:
            v = np.asarray(c['values'], float)
            curves.append({'cell': r['cell'], 'family': r['family'], 'profile': r['profile'], 'configuration': r['configuration'],
                           'dataset': r['dataset'], 'settings_variant': r['settings_variant'], 'product': c['product'], 'channel': c['channel'],
                           'zero': bool(v[-1] <= 0), 'bend': _curve_bend(v[idx]),
                           'chord_excess_pct': float(100 * (v[idx[1]] - (v[idx[0]] + v[idx[2]]) / 2) / v[idx[1]]) if v[idx[1]] > 0 else float('nan'),
                           'truth_bend': truth_bend.get((r['dataset'], c['product'], c['channel']), float('nan'))})
        for b in S5_BOUNDS:
            for tie in allocation.TIES:
                if tie == 'nearest' and b != S5_BOUNDS[0]:
                    continue
                per = []
                for product, tr in allocation.responses(study, fit.dataset).items():
                    est = allocation.model_curves(resp, product, tr.channels, mg)
                    m_hat = allocation.optimize(mg, est, tr.spend, b, units, tie)
                    o = oracles[(r['dataset'], product, b)]
                    if o['refine_pct'] > tol:
                        if tie == 'first':
                            excluded.append({'cell': r['cell'], 'dataset': r['dataset'], 'settings_variant': r['settings_variant'],
                                             'product': product, 'lo': b[0], 'hi': b[1], 'oracle_refine_pct': o['refine_pct'], 'tolerance_pct': tol})
                        continue
                    r_hat = float(tr.value(m_hat[None]).sum())
                    p1, p_hat = allocation._curve_sum(np.ones(len(tr.channels)), mg, est), allocation._curve_sum(m_hat, mg, est)
                    per.append({'alloc_gain_true_pct': 100 * (o['r'] - o['r1']) / o['r1'],
                                'alloc_gain_realized_pct': 100 * (r_hat - o['r1']) / o['r1'],
                                'alloc_gain_predicted_pct': 100 * (p_hat - p1) / o['r1'],
                                'alloc_regret_pct': 100 * (o['r'] - r_hat) / o['r'],
                                'moved_share_pct': 50 * float(np.abs((m_hat - 1) * tr.spend).sum() / tr.spend.sum()),
                                'zero_channels': int(sum(1 for i in range(len(tr.channels)) if est[i].max() <= 0))})
                if not per:
                    continue
                m = pd.DataFrame(per).mean().to_dict()
                fits.append({'cell': r['cell'], 'family': r['family'], 'profile': r['profile'], 'configuration': r['configuration'],
                             'dataset': r['dataset'], 'settings_variant': r['settings_variant'], 'lo': b[0], 'hi': b[1], 'tie': tie,
                             'products': len(per), **m,
                             'frozen_alloc_gain_realized_pct': r['alloc_gain_realized_pct'], 'frozen_alloc_regret_pct': r['alloc_regret_pct'],
                             'frozen_alloc_gain_predicted_pct': r['alloc_gain_predicted_pct'], 'frozen_alloc_gain_true_pct': r['alloc_gain_true_pct']})
    fits_df, curves_df = pd.DataFrame(fits), pd.DataFrame(curves)
    base = fits_df[(fits_df['lo'] == S5_BOUNDS[0][0]) & (fits_df['tie'] == 'first')]
    dev = max((base[k] - base[f'frozen_{k}']).abs().max() for k in ('alloc_gain_realized_pct', 'alloc_regret_pct', 'alloc_gain_predicted_pct', 'alloc_gain_true_pct'))
    if not dev < 1e-9:
        raise RuntimeError(f's5: the frozen bounds and convention do not reproduce the frozen scorecard (max deviation {dev:.2e})')
    log(f's5: frozen convention reproduced, max deviation {dev:.2e}; {len(curves_df)} curves')
    out_dir.mkdir(parents=True, exist_ok=True)
    p1, p2, p3 = out_dir / 's5_alloc_fits.csv', out_dir / 's5_curves.csv', out_dir / 's5_exclusions.csv'
    fits_df.to_csv(p1, index=False)
    curves_df.to_csv(p2, index=False)
    # dataset-products whose oracle failed the pre-specified refinement check at a bound (D14's rule, applied at
    # every bound); a fit leaves a bound's summary only when all of its products fail there
    pd.DataFrame(excluded, columns=['cell', 'dataset', 'settings_variant', 'product', 'lo', 'hi', 'oracle_refine_pct', 'tolerance_pct']).to_csv(p3, index=False)
    log(f's5: {len(excluded)} dataset-product exclusions by the oracle refinement check')
    return [p1, p2, p3]


def s5_summaries(out_dir: Path) -> tuple[list, tuple]:
    """The S5 summary tables (bounds per generator and per configuration, tie-breaking, curve shape) from
    s5_alloc_fits.csv and s5_curves.csv, written beside them."""
    s5 = pd.read_csv(out_dir / 's5_alloc_fits.csv')
    cv = pd.read_csv(out_dir / 's5_curves.csv')
    first = s5[s5['tie'] == 'first']
    bounds = _s5_summary(first, ['family', 'lo', 'hi'])
    bounds_cfg = _s5_summary(first, ['family', 'configuration', 'lo', 'hi'])
    # the same, over the fits present at every bound (the oracle refinement check excludes a few Meta fits at some bounds)
    key = ['cell', 'dataset', 'settings_variant']
    n_bounds = first.groupby(key)['lo'].nunique()
    common = first.merge(n_bounds[n_bounds == len(S5_BOUNDS)].rename('n').reset_index()[key], on=key)
    bounds_common = _s5_summary(common, ['family', 'lo', 'hi'])
    ties = _s5_summary(s5[(s5['lo'] == S5_BOUNDS[0][0])], ['family', 'configuration', 'tie'])
    shape = _s5_shape(cv)
    paths = []
    for name, t in (('s5_bounds', bounds), ('s5_bounds_common', bounds_common), ('s5_bounds_by_configuration', bounds_cfg),
                    ('s5_ties', ties), ('s5_curve_shape', shape)):
        t.to_csv(out_dir / f'{name}.csv', index=False)
        paths.append(out_dir / f'{name}.csv')
    return paths, (bounds, bounds_cfg, ties, shape)


def _s5_shape(cv: pd.DataFrame) -> pd.DataFrame:
    """Per family and configuration: every curve counted, the zero (flat) curves counted, and the bend
    statistics over the non-zero curves. A group whose curves are all zero keeps its row, with its
    counts and empty bend statistics: the table reports flat curves and must not lose them."""
    by = ['family', 'configuration']
    counts = cv.groupby(by).agg(curves=('zero', 'size'), zero=('zero', 'sum')).reset_index()
    counts['zero'] = counts['zero'].astype(int)
    nz = cv[~cv['zero'].astype(bool)]
    stats = (nz.groupby(by).agg(bend_median=('bend', 'median'), bend_p10=('bend', lambda x: x.quantile(.1)),
                                bend_p90=('bend', lambda x: x.quantile(.9)), truth_bend_median=('truth_bend', 'median')).reset_index())
    shape = counts.merge(stats, on=by, how='left')
    return shape[by + ['curves', 'bend_median', 'bend_p10', 'bend_p90', 'truth_bend_median', 'zero']]


def _s5_summary(fits: pd.DataFrame, by: list) -> pd.DataFrame:
    def summary(g: pd.DataFrame) -> pd.Series:
        return pd.Series({'fits': len(g), 'achievable': g['alloc_gain_true_pct'].median(), 'estimated': g['alloc_gain_predicted_pct'].median(),
                          'realized': g['alloc_gain_realized_pct'].median(), 'regret': g['alloc_regret_pct'].median(),
                          'worse_pct': 100 * (g['alloc_gain_realized_pct'] < 0).mean(), 'moved_share': g['moved_share_pct'].median()})
    return fits.groupby(by).apply(summary, include_groups=False).reset_index()


def _s1_against_frozen(s1e: pd.DataFrame, fev: pd.DataFrame, key: list) -> tuple[pd.DataFrame, int, pd.Series]:
    """The S1 refits matched to the frozen evaluation records: the matched rows, how many the frozen
    policy judged as the frozen run did, and the absolute change in the contribution error. A tree
    whose refits all failed carries no error column: the change is then empty, not an exception."""
    m = s1e.merge(fev[key + ['verdict', 'train_contrib_err_media', 'rhat_max']], on=key, how='left', suffixes=('', '_frozen_run'))
    refit = m[m['verdict'].notna()]
    same_verdict = int((refit['verdict_frozen_policy'] == refit['verdict']).sum()) if 'verdict_frozen_policy' in refit else 0
    if 'train_contrib_err_media' in refit and 'train_contrib_err_media_frozen_run' in refit:
        dev = (refit['train_contrib_err_media'] - refit['train_contrib_err_media_frozen_run']).abs().dropna()
    else:
        dev = pd.Series(dtype=float)
    return refit, same_verdict, dev


def report(log=print) -> list:
    from . import report as rep
    study = load()
    out_dir = _frozen_dir(study) / 'sensitivity'
    frozen = pd.read_csv(_frozen_dir(study) / 'scorecard.csv')
    fev = frozen[frozen['stage'] == 'eval']
    key = ['cell', 'dataset', 'settings_variant']
    paths, md = [], ['# Sensitivity analyses of oss_laptop_v1 (decisions.md D16)\n',
                     f'Generated {results.now()}. Labelled sensitivity results beside the frozen ones, which stand unchanged. '
                     'Medians over dataset seeds; ten seeds or fewer per cell: wide uncertainty, no ranking.\n']
    rng = np.random.default_rng(int(study.raw['study']['root_seed']))
    s1, s2, s3, s4 = _tree_rows(study, 's1'), _tree_rows(study, 's2'), _tree_rows(study, 's3'), _tree_rows(study, 's4')
    for name, df in (('s1', s1), ('s2', s2), ('s3', s3), ('s4', s4)):
        if len(df):
            p = out_dir / f'{name}_fits.csv'
            df.to_csv(p, index=False)
            paths.append(p)

    # ---- S1: the same fits under both policies
    if len(s1):
        s1e = s1[s1['stage'] == 'eval']
        refit, same_verdict, dev = _s1_against_frozen(s1e, fev, key)
        md += ['## S1: harmonized convergence monitoring\n',
               'Meridian judged without `mu_t` and `beta_m`, deterministic functions of the monitored `knot_values` and `roi_m` '
               '(the policy PyMC-Marketing already follows: free parameters and channel contributions).\n',
               f'- Refits of the frozen evaluation roster: {len(refit)}. The frozen policy reproduces the frozen verdict in '
               f'{same_verdict} of them; largest change in the contribution error between the refit and the frozen fit '
               f'{np.nanmax(dev) if len(dev) else float("nan"):.2e} percentage points (a determinism check).\n']
        tab = (refit.groupby('cell').agg(fits=('dataset', 'size'), accepted_frozen=('verdict', lambda v: int((v == 'accepted').sum())),
                                          accepted_harmonized=('verdict_harmonized', lambda v: int((v == 'accepted').sum())))
               .reset_index())
        md += ['### Acceptance of the evaluation fits, frozen and harmonized policy\n', rep._md(tab, list(tab.columns))]
        scr_path = _frozen_dir(study) / 'sensitivity' / 's1' / study.version / 'screen_harmonized.json'
        if scr_path.exists():
            scr = json.loads(scr_path.read_text())
            st = pd.DataFrame([{'cell': k, 'harmonized_screen': v['decision'], 'variant': v.get('variant'),
                                'pilots': '; '.join(f"{t['variant']}: " + ', '.join(f"{p['verdict']} ({p['frozen_policy']} frozen) {p['runtime_min']:.1f} min"
                                                                               for p in t['pilots']) for t in v['tried'])}
                               for k, v in scr.items()])
            st.to_csv(out_dir / 's1_screen.csv', index=False)
            paths.append(out_dir / 's1_screen.csv')
            md += ['### Screen of the Meridian cells the frozen screen rejected at base, harmonized policy\n',
                   rep._md(st, ['cell', 'harmonized_screen', 'variant', 'pilots'])]
        # the comparison tables with Meridian judged by the harmonized policy (non-Meridian rows: frozen)
        hm = s1e.copy()
        hm['verdict'] = hm['verdict_harmonized']
        ev_h = pd.concat([fev[fev['platform'] != 'meridian'], hm], ignore_index=True)
        for gname, members in rep.GROUPS.items():
            a, p = rep.group_tables(ev_h, study, gname, members, rng)
            if len(a):
                a.to_csv(out_dir / f's1_accuracy_{gname}.csv', index=False)
                paths.append(out_dir / f's1_accuracy_{gname}.csv')
                md += [f'### {gname}: common accepted subset with Meridian under the harmonized policy\n',
                       rep._md(a, ['family', 'profile', 'configuration', 'attempted', 'accepted', 'common_subset']
                               + [f'{x}_median' for x in PAIRED if f'{x}_median' in a.columns])]

    # ---- S2 and S3: Meridian refits paired by seed with the frozen fits
    for name, df, title, intro in (
            ('s2', s2, 'S2: Meridian with training-only KPI scaling and prior',
             'Each frozen Meridian evaluation fit refit with the KPI scaling and the default ROI prior built from the training '
             'weeks only.'),
            ('s3', s3, 'S3: Meridian with training-only media history',
             'Each frozen Meridian evaluation fit refit without the 26 initialization weeks\' media, so its media history starts '
             'at the first training week as PyMC-Marketing\'s and Robyn\'s do.')):
        if not len(df):
            continue
        t, p = _paired_table(df, fev, key, name)
        t.to_csv(out_dir / f'{name}_paired.csv', index=False)
        paths.append(out_dir / f'{name}_paired.csv')
        md += [f'## {title}\n',
               f'{intro} `accepted_*` count fits accepted (frozen policy unless named); metrics are paired over the seeds '
               f'accepted in both runs (`paired_seeds`), as medians of the frozen fit, of the {name.upper()} fit, and of their difference.\n',
               rep._md(t, ['cell', 'fits', 'accepted_frozen', f'accepted_{name}', f'accepted_{name}_harmonized', 'paired_seeds']
                       + [c for x in PAIRED for c in (f'{x}_frozen_median', f'{x}_{name}_median', f'{x}_diff_median') if c in t.columns], 2)]
    # ---- S4: Robyn refits with a longer search, paired by seed with the frozen fits
    if len(s4):
        t, _ = _paired_table(s4, fev, key, 's4')
        fcols = ['native_not_converged', 'runtime_min', 'runtime_timed_min', 'verdict'] + [x for x in PAIRED if x in fev.columns]
        m = s4.merge(fev[key + fcols], on=key, how='left', suffixes=('', '_frozen'))

        def _conv(v):           # explicit denominators: True = NOT converged, False = converged, None/NaN = unknown
            v = list(v)
            return (sum(x is True for x in v), sum(x is False for x in v), sum(x is not True and x is not False for x in v))
        rows = []
        for cell, g in m.groupby('cell'):
            ok = g[g['status'] == 'ok']
            timed = ok[ok['runtime_timed_min'].notna() & ok['runtime_timed_min_frozen'].notna()]
            nf, cf, uf = _conv(g['native_not_converged_frozen'])
            n4, c4, u4 = _conv(g['native_not_converged'])
            rows.append({'cell': cell, 'completed_s4': len(ok), 'timeouts_s4': int((g['status'] == 'timeout').sum()),
                         'other_status_s4': int((~g['status'].isin(['ok', 'timeout'])).sum()),
                         'not_converged_frozen': nf, 'converged_frozen': cf, 'unknown_frozen': uf,
                         'not_converged_s4': n4, 'converged_s4': c4, 'unknown_s4': u4,
                         'runtime_frozen_median_min': float(g['runtime_min_frozen'].median()) if len(g) else np.nan,
                         'runtime_s4_completed_median_min': float(ok['runtime_min'].median()) if len(ok) else np.nan,
                         # timed (D13): on AC power in both runs, the only runtimes the study compares
                         'timed_pairs': int(timed.shape[0]),
                         'runtime_frozen_timed_median_min': float(timed['runtime_timed_min_frozen'].median()) if len(timed) else np.nan,
                         'runtime_s4_timed_median_min': float(timed['runtime_timed_min'].median()) if len(timed) else np.nan})
        t = t.merge(pd.DataFrame(rows), on='cell', how='left')
        t.to_csv(out_dir / 's4_paired.csv', index=False)
        paths.append(out_dir / 's4_paired.csv')
        # every attempted fit, paired: the frozen and S4 values and the convergence state transition
        per = m[['cell', 'dataset', 'status', 'verdict', 'verdict_frozen_policy', 'native_not_converged_frozen', 'native_not_converged',
                 'runtime_min_frozen', 'runtime_min', 'runtime_timed_min_frozen', 'runtime_timed_min']
                + [c for x in PAIRED for c in (f'{x}_frozen', x) if c in m.columns]].copy()
        per = per.rename(columns={'verdict': 'verdict_frozen', 'verdict_frozen_policy': 'verdict_s4', 'native_not_converged': 'native_not_converged_s4',
                                  'runtime_min': 'runtime_s4_min', 'runtime_min_frozen': 'runtime_frozen_min',
                                  'runtime_timed_min': 'runtime_s4_timed_min', 'runtime_timed_min_frozen': 'runtime_frozen_timed_min'}
                         | {x: f'{x}_s4' for x in PAIRED if x in m.columns})
        for x in PAIRED:
            if f'{x}_s4' in per.columns and f'{x}_frozen' in per.columns:
                per[f'{x}_diff'] = per[f'{x}_s4'] - per[f'{x}_frozen']
        per.to_csv(out_dir / 's4_fits_paired.csv', index=False)
        paths.append(out_dir / 's4_fits_paired.csv')
        md += ['## S4: Robyn with a longer search (10,000 iterations per trial)\n',
               'Each frozen Robyn national evaluation fit of the reference profile, as far as the budget allowed, refit with '
               'Nevergrad iterations 10,000 per trial instead of 2,000; trials, seed, hyperparameter ranges and every other '
               'setting frozen. `not_converged_*`, `converged_*` and `unknown_*` count fits by what Robyn\'s own convergence '
               'messages say (recorded, never an acceptance rule; unknown: no diagnostics recorded); `completed_s4` and '
               '`timeouts_s4` count attempts by status, and the S4 runtime median covers completed fits only; the `*_timed_*` runtimes '
               'are the fits timed on AC power in both runs (D13), the only runtimes the study compares. Metrics are paired '
               'over the seeds accepted in both runs; `s4_fits_paired.csv` lists every attempted fit with both values and the '
               'convergence state in each run.\n',
               rep._md(t, ['cell', 'fits', 'completed_s4', 'timeouts_s4', 'accepted_frozen', 'accepted_s4', 'paired_seeds',
                           'not_converged_frozen', 'converged_frozen', 'not_converged_s4', 'converged_s4', 'unknown_s4',
                           'runtime_frozen_median_min', 'runtime_s4_completed_median_min', 'timed_pairs',
                           'runtime_frozen_timed_median_min', 'runtime_s4_timed_median_min']
                       + [c for x in PAIRED for c in (f'{x}_frozen_median', f'{x}_s4_median', f'{x}_diff_median') if c in t.columns], 2),
               '### S4: every attempted fit\n',
               rep._md(per, ['dataset', 'status', 'verdict_frozen', 'verdict_s4', 'native_not_converged_frozen', 'native_not_converged_s4',
                             'runtime_frozen_min', 'runtime_s4_min', 'runtime_frozen_timed_min', 'runtime_s4_timed_min',
                             'train_contrib_err_media_frozen', 'train_contrib_err_media_s4',
                             'train_contrib_err_media_diff', 'train_media_err_rel_diff', 'test_mape_diff', 'alloc_regret_pct_diff'], 2)]
    # ---- S5: the frozen allocation step under other optimizer conventions, on the saved curves
    if (out_dir / 's5_alloc_fits.csv').exists():
        s5_paths, (bounds, bounds_cfg, ties, shape) = s5_summaries(out_dir)
        paths += s5_paths
        md += ['## S5: allocation conventions (decisions.md D20)\n',
               'The frozen allocation step rerun on every accepted evaluation fit\'s saved response curves, with no refit: '
               'narrower per-channel bounds (the frozen bounds are 0.5 to 1.5), and tied plans broken toward the existing plan '
               '(`nearest`) instead of by scan order (`first`, the frozen convention). Each plan is valued on the true response '
               'against an oracle at the same bounds. Medians over accepted fits; `worse_pct` is the share of fits whose plan is '
               'worse than the existing plan; `moved_share` the median share of the window budget the plan moves.\n',
               '### Bounds, per generator (all configurations pooled)\n', rep._md(bounds, list(bounds.columns), 1),
               '### Bounds, per generator, fits present at every bound (`s5_exclusions.csv` lists the oracle refinement exclusions)\n',
               rep._md(pd.read_csv(out_dir / 's5_bounds_common.csv'), list(bounds.columns), 1),
               '### Bounds, per configuration\n', rep._md(bounds_cfg, list(bounds_cfg.columns), 1),
               '### Tie-breaking at the frozen bounds\n', rep._md(ties, list(ties.columns), 1),
               '### Shape of the saved response curves\n',
               '`bend` is the slope between 1x and 1.5x divided by the slope between 0.5x and 1x (1: a straight line); `zero` '
               'counts curves that are identically zero; `truth_bend` is the same statistic of the true response.\n',
               rep._md(shape, list(shape.columns), 3)]
    pp, pm = _practitioner_section(study, fev, out_dir, rng)
    paths += pp
    md += pm
    p = out_dir / 'report.md'
    p.write_text('\n'.join(md) + '\n')
    paths.append(p)
    return paths
