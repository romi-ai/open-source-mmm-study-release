"""The development screen and the evaluation roster (protocol section 7).

Screen. Every configuration cell (family x profile x configuration) is piloted on its two
development datasets at the frozen settings, in the fixed balanced order of
`Study.cells()`, one fit at a time. A cell is

    admitted        both pilots accepted, no resource breach, mean complete iteration <= frequent budget
    costly          both accepted, mean iteration above the frequent budget and within the usable one:
                    reported as usable but costly on the screening evidence, not expanded
    rejected        a pilot was not accepted: unconverged, failed checks, timeout, memory, adapter error
                    (the reason is the first failing pilot's; the second pilot is then not run)
    budget_limited  not attempted, or not completed, because the development allowance could not
                    cover another fit's full deadline: a budget finding, not a model failure
    pending         a pilot was voided by sleep every time it was tried (runner.py: not a measurement);
                    not decided: the next run of the screen or the repair takes the cell up again

A failed pilot stops its own cell only. Decisions are recorded with their evidence in
results/<version>/screen.json and are not revisited: an attempt is not repeated on unchanged
settings, except one voided by machine sleep.

Repair (protocol section 7: "during development, one documented repaired configuration can be
tried within the same budget"; decisions.md D10). Every cell the screen rejected as unconverged, on
a platform the config's `repair.settings` covers, is piloted once more on the same two development
datasets at those settings, under the same acceptance rules, deadline and early rejection, and in
the same order. A cell rejected for time, memory or an adapter error is not eligible: the repair
adds draws, which cannot help a fit that ran out of either. Repair decisions are recorded in
results/<version>/repair.json; screen.json is never rewritten. A cell's effective decision (what
the roster and the freeze use) is its repair decision where the repair completed, with settings
variant 'repair', and its screening decision otherwise.

Roster. Evaluation cost per admitted cell is forecast as eval seeds x forecast_factor x (the slower
pilot + the allocation step's measured overhead, `allocation_overhead_min`). Whole profile blocks are kept in the priority order of screen_order.profiles while the
forecast fits the fitting time that remains; the rest stay 'unexpanded' with their pilot outcomes.
Each roster cell is evaluated at the settings variant it was admitted with.
"""
from __future__ import annotations

import json

from . import results, runner
from .config import Cell, Dataset, Fit, Study, load

MAX_SLEEP_REATTEMPTS = 2
RESUMABLE = ('budget_limited', 'pending')          # decisions a later run of the screen or the repair takes up again
REPAIR = 'repair'


def screen_path(study: Study):
    return study.results_dir / 'screen.json'


def repair_path(study: Study):
    return study.results_dir / 'repair.json'


def roster_path(study: Study):
    return study.results_dir / 'roster.json'


def read_screen(study: Study) -> dict:
    p = screen_path(study)
    return json.loads(p.read_text()) if p.exists() else {}


def read_repair(study: Study) -> dict:
    p = repair_path(study)
    return json.loads(p.read_text()) if p.exists() else {}


def repair_eligible(study: Study, decision: dict) -> bool:
    return (decision.get('decision') == 'rejected' and decision.get('category') == 'unconverged'
            and Cell.parse(decision['cell']).platform in study.repair_settings)


def effective_decisions(study: Study) -> dict:
    """Per screened cell, the decision the roster and the freeze use, with its `settings_variant`;
    a repaired cell also carries its screening decision as `screen_decision` / `screen_reason`."""
    repairs = read_repair(study)
    out = {}
    for key, d in read_screen(study).items():
        r = repairs.get(key)
        if r is not None and r['decision'] not in RESUMABLE:
            out[key] = {**r, 'settings_variant': REPAIR, 'screen_decision': d['decision'], 'screen_reason': d['reason']}
        else:
            out[key] = {**d, 'settings_variant': 'base', **({'repair_decision': r['decision']} if r is not None else {})}
    return out


def dataset_admitted(study: Study, ds: Dataset) -> tuple[bool, str]:
    p = study.truth_dir / ds.key / 'audit.json'
    if not p.exists():
        return False, f'{ds.key}: not generated or not audited'
    bad = [f['check'] for f in json.loads(p.read_text())['findings'] if not f['ok']]
    return (not bad), (f'{ds.key}: failed audit checks {bad}' if bad else '')


def _pilot(study: Study, fit: Fit, log) -> dict | None:
    """The fit's stored result, or a fresh attempt; None when the budget does not allow one."""
    existing = results.read(study, fit)
    if existing is not None and existing['run']['status'] != 'void_sleep':
        return existing
    for _ in range(1 + MAX_SLEEP_REATTEMPTS):
        ok, why = results.budget_allows(study, fit.dataset.stage)
        if not ok:
            log(f'   {fit.key}: not started ({why})')
            return None
        res = runner.run_fit(fit, study)
        v, reason = results.verdict(study, res)
        log(f'   {fit.key}: {v} in {res["run"]["runtime_s"] / 60:.2f} min, peak {res["run"]["peak_rss_gib"]:.1f} GiB'
            + (f' ({str(reason)[:160]})' if v != 'accepted' else ''))
        if res['run']['status'] != 'void_sleep':
            return res
    log(f'   {fit.key}: voided by sleep {1 + MAX_SLEEP_REATTEMPTS} times; the decision stays pending (rerun to resume)')
    return res                                           # a void_sleep result: `decide` leaves the cell pending


def decide(study: Study, cell: Cell, pilots: list) -> dict:
    """The screening decision of a cell from its pilots (results, or None for one not run)."""
    budget = study.execution['budget_min']
    evidence, minutes, voided = [], [], []
    for res in pilots:
        if res is None:
            continue
        if res['run']['status'] == 'void_sleep':         # not a measurement of anything (runner.py): never a decision
            voided.append(res['run']['dataset'])
            continue
        v, why = results.verdict(study, res)
        evidence.append({'dataset': res['run']['dataset'], 'attempt_id': res['run']['attempt_id'], 'verdict': v, 'why': why,
                         'runtime_min': round(res['run']['runtime_s'] / 60, 3), 'peak_rss_gib': res['run']['peak_rss_gib'],
                         'cpu_cores_used': res['run']['cpu_cores_used']})
        minutes.append(res['run']['runtime_s'] / 60)     # unrounded: the admission boundary is compared on these
    out = {'cell': cell.key, 'evidence': evidence, 'recorded_at': results.now(), 'budget_min': budget}
    bad = [e for e in evidence if e['verdict'] != 'accepted']
    if bad:
        return {**out, 'decision': 'rejected', 'reason': f"{bad[0]['verdict']}: {bad[0]['why']}", 'category': bad[0]['verdict']}
    if voided:
        return {**out, 'decision': 'pending', 'category': 'pending',
                'reason': f'pilot on {voided[0]} voided by sleep {1 + MAX_SLEEP_REATTEMPTS} times; not decided, rerun to resume'}
    if len(evidence) < len(pilots) or not evidence:
        return {**out, 'decision': 'budget_limited', 'category': 'budget_limited',
                'reason': f'{len(evidence)} of {len(pilots)} pilots run before the development allowance was exhausted'}
    mean, slower = sum(minutes) / len(minutes), max(minutes)
    out.update(mean_runtime_min=round(mean, 3), slower_runtime_min=round(slower, 3))
    if mean <= budget['frequent']:
        return {**out, 'decision': 'admitted', 'category': 'admitted', 'reason': f'both pilots accepted; mean iteration {mean:.2f} min'}
    return {**out, 'decision': 'costly', 'category': 'costly',
            'reason': f'both pilots accepted; mean iteration {mean:.2f} min is above the {budget["frequent"]} min admission '
                      f'boundary: usable but costly, not expanded'}


def _pilots(study: Study, cell: Cell, variant: str, log) -> list:
    """The cell's pilots in dataset order, stopping at the first that is not accepted (early
    rejection); padded with None when the budget stopped them, as `decide` expects."""
    n_pilots = int(study.raw['stages']['dev'])
    pilots = []
    for k in range(1, n_pilots + 1):
        fit = Fit(cell, Dataset(cell.family, cell.profile, 'dev', k), variant)
        ok, why = dataset_admitted(study, fit.dataset)
        if not ok:
            raise RuntimeError(f'screen: {why}')
        res = _pilot(study, fit, log)
        pilots.append(res)
        if res is None or results.verdict(study, res)[0] != 'accepted':
            break                                   # early rejection: the cell cannot be admitted
    if pilots[-1] is None:
        pilots += [None] * (n_pilots - len(pilots))
    return pilots


def _selected(cell: Cell, only: list | None) -> bool:
    return not only or any(cell.key.startswith(o) or o in cell.key for o in only)


def run_screen(study: Study | None = None, only: list | None = None, log=print) -> dict:
    study = study or load()
    decisions = read_screen(study)
    for cell in study.cells():
        if not _selected(cell, only):
            continue
        if cell.key in decisions and decisions[cell.key]['decision'] not in RESUMABLE:
            continue
        log(f'== {cell.key}')
        d = decide(study, cell, _pilots(study, cell, 'base', log))
        decisions[cell.key] = d
        results.write_json(screen_path(study), decisions)
        log(f'   -> {d["decision"]}: {d["reason"][:200]}')
    return decisions


def run_repair(study: Study | None = None, only: list | None = None, log=print) -> dict:
    """The one repaired configuration of every eligible cell, in screening order, resumable."""
    study = study or load()
    screened = read_screen(study)
    missing = [c.key for c in study.cells() if c.key not in screened or screened[c.key].get('decision') == 'pending']
    if missing:                                          # a pending cell is undecided: the shared allowance is the screen's first
        raise SystemExit(f'{len(missing)} cells have no screening decision yet (first: {missing[0]}); finish `screen` first')
    decisions = read_repair(study)
    for cell in study.cells():
        if not _selected(cell, only) or not repair_eligible(study, screened[cell.key]):
            continue
        if cell.key in decisions and decisions[cell.key]['decision'] not in RESUMABLE:
            continue
        settings = study.variant_settings(cell.platform, REPAIR)
        log(f'== {cell.key} (repair: {settings})')
        d = decide(study, cell, _pilots(study, cell, REPAIR, log))
        decisions[cell.key] = {**d, 'settings_variant': REPAIR, 'settings': settings}
        results.write_json(repair_path(study), decisions)
        log(f'   -> {d["decision"]}: {d["reason"][:200]}')
    return decisions


def allocation_overhead_min(study: Study, cell: Cell, variant: str) -> float:
    """Minutes the allocation step adds to one evaluation fit of the cell (the screen's pilots did not
    run it): allocation.forecast_overhead_min of its configuration, measured on development fits at
    the base settings, scaled by the variant's ratio of kept draws (the step's passes scale with them)."""
    if 'allocation' not in study.raw:
        return 0.0
    measured = study.raw['allocation'].get('forecast_overhead_min') or {}
    if cell.configuration not in measured:
        raise SystemExit(f'allocation.forecast_overhead_min has no measurement for {cell.configuration}; '
                         f'measure it on development fits before the freeze')
    over, base, ratio = study.variant_settings(cell.platform, variant), study.engine_settings(cell.platform), 1.0
    for k in ('keep', 'draws'):
        if k in over:
            ratio *= float(over[k]) / float(base[k])
    return float(measured[cell.configuration]) * ratio


def forecast_roster(study: Study | None = None) -> dict:
    """The evaluation roster that fits the remaining budget: admitted cells, whole profile blocks in
    priority order, with the forecast cost and each cell's settings variant. Written by `freeze`."""
    study = study or load()
    decisions = effective_decisions(study)
    ex = study.execution
    n_eval = int(study.raw['stages']['eval'])
    used = results.ledger_hours(study)
    al = ex['allowance_h']
    remaining = al['total'] - max(al['reserve_non_fitting'], used['non_fitting']) - used['development'] - used['evaluation']
    blocks, kept, spent = [], [], 0.0
    cells = study.cells()
    overhead = {}
    for c in cells:
        if decisions.get(c.key, {}).get('decision') == 'admitted':
            overhead[c.key] = allocation_overhead_min(study, c, decisions[c.key]['settings_variant'])
    for profile in study.raw['screen_order']['profiles']:
        admitted = [c for c in cells if c.profile == profile and decisions.get(c.key, {}).get('decision') == 'admitted']
        cost = sum(n_eval * ex['forecast_factor'] * (decisions[c.key]['slower_runtime_min'] + overhead[c.key]) / 60.0 for c in admitted)
        fits = spent + cost <= remaining and all(b['kept'] for b in blocks)      # whole blocks, in order, no skipping ahead
        blocks.append({'profile': profile, 'admitted_cells': [c.key for c in admitted], 'forecast_h': round(cost, 2), 'kept': bool(fits)})
        if fits:
            spent += cost
            kept += admitted
    return {'recorded_at': results.now(), 'remaining_fitting_h': round(remaining, 2), 'forecast_h': round(spent, 2),
            'forecast_rule': f'{n_eval} seeds x {ex["forecast_factor"]} x (the slower pilot + the allocation step\'s measured '
                             f'overhead), per admitted cell',
            'allocation_overhead_min': {k: round(v, 3) for k, v in overhead.items()},
            'blocks': blocks, 'cells': [c.key for c in kept],
            'variants': {c.key: decisions[c.key]['settings_variant'] for c in kept if decisions[c.key]['settings_variant'] != 'base'},
            'ledger_h': {k: round(v, 2) for k, v in used.items()}}
