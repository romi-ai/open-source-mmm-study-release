"""The summaries of S8, the rerun of Meridian with the settings suggested in the pre-publication review
of its configuration (docs/oss_laptop_v1/decisions.md D50; the fits: osstudy/s8.py).

Written beside the other sensitivity summaries, and fixed by D50 before any fit:
  s8_fits.csv            one row per fit: the rerun's metrics, verdicts and allocation status beside
                         the stored fit's, and whether the rerun's record counts
  s8_paired.csv          per cell: each metric in the rerun and in the stored fits, and their paired
                         difference
  s8_suggested_rule.csv  the suggested convergence rule on the stored fits (no fit is needed)
  s8_abstract.csv        the statistics behind the abstract's two statements about Meridian, for the
                         stored fits and for the rerun

Which records count. An evaluation record counts only if S8 stamped it as verified when it was made,
it was launched by the same code as the run's first verified fit, and it passes the settings'
verification again here (s8.stored_record_problems). A record that does not is kept in s8_fits.csv
with status 'rejected' and the reason, and without metrics, so that it cannot be aggregated by
mistake. The three aggregate tables use complete passes only: the leading dataset passes in which
every cell has a record that counts. A rejected record, like a missing one, ends them.

This module is not among the files whose fingerprint a formal record carries (s8.LAUNCH_FILES): it
reads records and launches nothing, so changing a summary does not put the fits in question.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import results, s8, scoring
from .config import Fit, Study, load

RULES = ('frozen', 'harmonized', 'suggested', 'practitioner')   # the frozen rule, S1's (D16), the suggested one (D50), R-hat < 1.2 (D17)
# contribution error on both denominators, total bias, misallocation, the estimated and the true total media share (training
# weeks); the realized gain beside the achievable gain, the model's estimated gain and regret (allocation)
METRICS = ('train_contrib_err_media', 'train_contrib_err_kpi', 'train_media_err_rel', 'train_media_err', 'train_misallocation',
           'media_share_est', 'media_share_true', 'alloc_gain_realized_pct', 'alloc_gain_true_pct', 'alloc_gain_predicted_pct', 'alloc_regret_pct')
PAIRED = METRICS + ('runtime_timed_min',)      # ... and fit time, over the fits timed under the study's conditions
MIN_FITS = 4                    # D50: a median needs at least four accepted fits or common datasets, the paper's minimum for a paired comparison
NATIONAL = ('meridian/national', 'pymc/national', 'robyn/national')
# The abstract's Meta comparison uses these national and geographic cells under the R-hat < 1.2 rule.
META_CELLS = ('meta/reference/meridian/national', 'meta/media16/meridian/national', 'meta/geo16/meridian/national',
              'meta/reference/meridian/geo', 'meta/media16/meridian/geo')
NATIONAL_PROFILES = tuple((f, p) for f in ('google', 'pymclabs') for p in ('reference', 'media16', 'geo16'))
NOT_COUNTED = ('not run', 'rejected', 'void_sleep')      # a pass with such a fit is not complete


def untimed_attempts(study: Study) -> set:
    """Attempts whose time is not a measurement under the study's conditions although their record
    says they started on mains power: the frozen tree's battery and contention windows (D13), and
    the S8 fits that ended off mains power."""
    ids = set()
    for pattern in ('battery_window_*.json', 'contention_window_*.json'):
        for p in s8.frozen_dir(study).glob(pattern):
            ids |= {f['attempt_id'] for f in json.loads(p.read_text())['fits']}
    return ids | {e['attempt_id'] for e in results.read_jsonl(s8.root(study) / 'off_mains.jsonl')}


def run_code(study: Study) -> dict | None:
    """The code of the evaluation: the stamp of its first record, in the run's order, that was verified when made."""
    ev = s8.tree_dir(study, 'eval')
    for fit in s8.fits(study):
        mark = (s8.read_at(ev, fit) or {}).get('s8') or {}
        if mark.get('verified') is True and mark.get('code'):
            return mark['code']
    return None


def rejection(study: Study, fit: Fit, res: dict, code: dict | None) -> list:
    """Why an evaluation record does not count; empty when it does."""
    own = (res.get('s8') or {}).get('code') or {}
    state = code or {k: own.get(k) for k in s8.FINGERPRINTS}
    return s8.stored_record_problems(study, fit, res, s8.SETTINGS, False, 'evaluation', state)


def media_shares(study: Study, fit: Fit, res: dict) -> dict:
    """The estimated and the true total media contribution over the training weeks, in % of the
    training KPI; a product panel is averaged over its products with equal weights, as the scorer does."""
    truth, actual = scoring._truth(study, fit.dataset, study.view_of(fit.cell.configuration))
    totals = pd.DataFrame(res['engine']['totals'])
    est, tru = [], []
    for product in sorted(truth['product'].unique()):
        kpi = float(actual[(actual['product'] == product) & (actual['window'] == 'train')]['kpi'].sum())
        tru.append(100 * float(truth[(truth['product'] == product) & (truth['window'] == 'train')]['contribution'].sum()) / kpi)
        est.append(100 * float(totals[(totals['product'] == product) & (totals['window'] == 'train')]['contribution'].sum()) / kpi)
    return {'media_share_est': float(np.mean(est)), 'media_share_true': float(np.mean(tru))}


def _side(study: Study, fit: Fit, res: dict | None, diag: dict | None, untimed: set, allocation: bool = True, rejected: list | None = None) -> dict:
    """One run's columns for one fit: status, the four verdicts, the allocation step's status, fit
    time and, for a completed fit, the metrics. `diag` is the record whose per-variable diagnostics
    S1's rule and the suggested rule read (the record itself, or S1's refit of a frozen roster fit).
    runtime_timed_min is the time of a completed fit measured under the study's conditions and blank
    otherwise (D13); every summary of fit time uses it. With `rejected` (why the record does not
    count) the row keeps the attempt, its recorded status and the reason, and nothing else."""
    from . import sensitivity
    out = {'status': 'not run', 'recorded_status': None, 'verification': None, 'attempt_id': None, 'runtime_min': np.nan, 'runtime_timed_min': np.nan,
           'alloc_status': None, **{f'verdict_{r}': None for r in RULES}, 'diagnostics_from_same_verdict': None, **{k: np.nan for k in METRICS}}
    if res is None:
        return out
    run, diag = res['run'], diag if diag is not None else res
    minutes = run['runtime_s'] / 60.0
    out.update({'status': run['status'], 'recorded_status': run['status'], 'attempt_id': run.get('attempt_id'), 'runtime_min': minutes})
    if rejected:
        out.update({'status': 'rejected', 'verification': '; '.join(rejected)})
        return out
    out.update({'runtime_timed_min': minutes if run['status'] == 'ok' and run.get('power') == 'ac' and run.get('attempt_id') not in untimed else np.nan,
                'alloc_status': ((res.get('engine') or {}).get('response') or {}).get('status'),
                'verdict_frozen': results.verdict(study, res)[0], 'verdict_harmonized': sensitivity.verdict(study, diag, 'harmonized')[0],
                'verdict_suggested': s8.suggested_verdict(study, diag)[0], 'verdict_practitioner': sensitivity.verdict(study, res, 'practitioner')[0],
                'diagnostics_from_same_verdict': results.verdict(study, diag)[0] == results.verdict(study, res)[0]})
    if run['status'] == 'ok':
        scored = scoring.score_fit(study, fit, res if allocation else {**res, 'engine': {**res['engine'], 'response': None}})
        scored.update(media_shares(study, fit, res))
        out.update({k: scored.get(k, np.nan) for k in METRICS})
    return out


def fits_table(study: Study, passes: int | None = None, allocation: bool = True, rerun: bool = True) -> pd.DataFrame:
    """One row per fit of S8's order: the rerun's columns (s8_*) beside the stored fit's (stored_*).
    The stored fits of the frozen roster carry no per-variable diagnostics, so S1's rule and the
    suggested rule read those of S1's refit of the same fit (D16), which reproduced it."""
    ev, s1 = s8.tree_dir(study, 'eval'), s8.frozen_dir(study) / 'sensitivity' / 's1' / study.version
    where, untimed, code = {c: w for c, _, w in s8.CELLS}, untimed_attempts(study), run_code(study) if rerun else None
    rows = []
    for fit in s8.fits(study, passes):
        old, new = s8.stored(study, fit), s8.read_at(ev, fit) if rerun else None
        why = rejection(study, fit, new, code) if new is not None and new['run']['status'] != 'void_sleep' else []
        row = {'cell': fit.cell.key, 'family': fit.cell.family, 'profile': fit.cell.profile, 'configuration': fit.cell.configuration,
               'settings_variant': fit.variant, 'dataset': fit.dataset.key, 'seed_index': fit.dataset.index, 'stored_in': where[fit.cell.key]}
        row.update({f's8_{k}': v for k, v in _side(study, fit, new, None, untimed, allocation, rejected=why).items()})
        row.update({f'stored_{k}': v for k, v in
                    _side(study, fit, old, s8.read_at(s1, fit) if where[fit.cell.key] == 'frozen' else None, untimed, allocation).items()})
        row['knots_equal'] = (not s8.knot_problems(study, fit, new)) if new is not None and new['run']['status'] == 'ok' and not why else None
        rows.append(row)
    return pd.DataFrame(rows)


def complete_passes(df: pd.DataFrame) -> int:
    """The number of leading dataset passes in which every cell has a rerun record that counts (D50:
    the summaries use complete passes only, so every cell is summarised over the same datasets). A
    fit that was not run, was voided by sleep, or whose record was rejected ends them."""
    n = 0
    for k in sorted(df['seed_index'].unique()):
        sub = df[df['seed_index'] == k]
        if len(sub) != len(s8.CELLS) or sub['s8_status'].isin(NOT_COUNTED).any():
            break
        n = int(k)
    return n


def _own_rule(cell_stored_in: str) -> str:
    """The standard under which the cell's stored fits were evaluated."""
    return 'frozen' if cell_stored_in == 'frozen' else 'practitioner'


def paired(df: pd.DataFrame) -> pd.DataFrame:
    """Per cell and subset of datasets, each metric's median in the rerun and in the stored fits and
    the median of the paired differences (rerun minus stored). Subsets: every dataset on which both
    fits completed, and the datasets accepted in both runs under each rule. A metric's three figures
    are over the same datasets, those on which both runs have it (an allocation step that failed
    on one side, or a time that is not a measurement, leaves the pair out), and their number is
    given beside them (<metric>_n)."""
    rows = []
    for cell, g in df.groupby('cell', sort=False):
        base = {'cell': cell, 'stored_in': g['stored_in'].iloc[0], 'datasets': len(g),
                **{f'{side}_accepted_{r}': int((g[f'{side}_verdict_{r}'] == 'accepted').sum()) for side in ('s8', 'stored') for r in RULES},
                **{f'{side}_alloc_ok': int((g[f'{side}_alloc_status'] == 'ok').sum()) for side in ('s8', 'stored')},
                's8_completed': int((g['s8_status'] == 'ok').sum()), 'knots_equal': int((g['knots_equal'] == True).sum())}      # noqa: E712
        done = g[(g['s8_status'] == 'ok') & (g['stored_status'] == 'ok')]
        subsets = {'completed in both': done, **{f'accepted in both, {r} rule': done[(done[f's8_verdict_{r}'] == 'accepted')
                                                                               & (done[f'stored_verdict_{r}'] == 'accepted')] for r in RULES}}
        for name, sub in subsets.items():
            row = {**base, 'subset': name, 'n': len(sub)}
            for m in PAIRED:
                a, b = sub[f's8_{m}'].astype(float), sub[f'stored_{m}'].astype(float)
                both = a.notna() & b.notna()
                a, b = a[both], b[both]
                row.update({f'{m}_n': int(both.sum()), f'{m}_s8': a.median(), f'{m}_stored': b.median(), f'{m}_diff': (a - b).median()})
            rows.append(row)
    return pd.DataFrame(rows)


def suggested_rule(df: pd.DataFrame) -> pd.DataFrame:
    """The suggested rule on the stored fits (no fit is needed): per cell, the number accepted under
    each rule, and the metrics' medians over the fits the suggested rule accepts beside those over
    the fits the cell's own standard accepts, each with the number of fits it is over."""
    rows = []
    for cell, g in df.groupby('cell', sort=False):
        own = _own_rule(g['stored_in'].iloc[0])
        row = {'cell': cell, 'stored_in': g['stored_in'].iloc[0], 'own_rule': own, 'datasets': len(g),
               **{f'accepted_{r}': int((g[f'stored_verdict_{r}'] == 'accepted').sum()) for r in RULES},
               'diagnostics_from_same_verdict': int(g['stored_diagnostics_from_same_verdict'].sum())}
        for label, rule in (('suggested', 'suggested'), ('own', own)):
            sub = g[g[f'stored_verdict_{rule}'] == 'accepted']
            for m in METRICS:
                x = sub[f'stored_{m}'].astype(float).dropna()
                row.update({f'{m}_{label}': x.median(), f'{m}_{label}_n': len(x)})
        rows.append(row)
    return pd.DataFrame(rows)


def _other_platforms(study: Study) -> pd.DataFrame:
    """PyMC-Marketing's and Robyn's national evaluation fits with their verdicts under both
    standards, from the summary of the analysis under the R-hat < 1.2 standard (D17). They are
    unchanged by S8."""
    p = pd.read_csv(s8.frozen_dir(study) / 'sensitivity' / 'practitioner_fits.csv')
    p = p[(p['stage'] == 'eval') & p['configuration'].isin(NATIONAL[1:])]
    return pd.DataFrame({'family': p['family'], 'profile': p['profile'], 'configuration': p['configuration'], 'seed_index': p['seed_index'],
                         'practitioner': p['verdict'] == 'accepted', 'strict': p['strict_accepted'].astype(bool),
                         'error': p['train_contrib_err_media'].astype(float)})


def abstract(df: pd.DataFrame, others: pd.DataFrame) -> pd.DataFrame:
    """The statistics behind the abstract's two statements about Meridian (D50), for the stored fits
    and for the rerun. Statement A: the median media bias, in % of the true media effect, of each of
    the five Meta cells over its fits accepted under the R-hat < 1.2 rule. Statement B: per national
    profile of Google and PyMC Labs data, the three platforms' median contribution error on the
    datasets all three accepted under that rule, and which is lowest; and, under the strict rule,
    Meridian's paired differences from each other platform on the datasets all three accepted.
    A median over fewer than MIN_FITS fits is not given."""
    rows = []
    for run in ('stored', 's8'):
        for cell in META_CELLS:
            g = df[df['cell'] == cell]
            acc = g[g[f'{run}_verdict_practitioner'] == 'accepted'][f'{run}_train_media_err_rel'].astype(float)
            enough = len(acc) >= MIN_FITS
            rows.append({'statement': 'A', 'run': run, 'cell': cell, 'rule': 'practitioner', 'n': len(acc), 'too_few': not enough,
                         'media_bias_median': acc.median() if enough else np.nan, 'times_truth': 1 + acc.median() / 100 if enough else np.nan})
        for family, profile in NATIONAL_PROFILES:
            g = df[(df['family'] == family) & (df['profile'] == profile) & (df['configuration'] == NATIONAL[0])]
            o = others[(others['family'] == family) & (others['profile'] == profile)]
            for rule, mcol in (('practitioner', f'{run}_verdict_practitioner'), ('strict', f'{run}_verdict_frozen')):
                sets = [set(g[g[mcol] == 'accepted']['seed_index'])] + [set(o[(o['configuration'] == c) & o[rule]]['seed_index']) for c in NATIONAL[1:]]
                common = sorted(set.intersection(*sets)) if all(sets) else []
                mer = g[g['seed_index'].isin(common)].set_index('seed_index')[f'{run}_train_contrib_err_media'].astype(float)
                oth = {c: o[(o['configuration'] == c) & o['seed_index'].isin(common)].set_index('seed_index')['error'] for c in NATIONAL[1:]}
                enough = len(common) >= MIN_FITS
                row = {'statement': 'B', 'run': run, 'cell': f'{family}/{profile}', 'rule': rule, 'n': len(common), 'too_few': not enough}
                if enough:
                    med = {'meridian': mer.median(), 'pymc': oth['pymc/national'].median(), 'robyn': oth['robyn/national'].median()}
                    row.update({f'{k}_median': v for k, v in med.items()})
                    row['lowest'] = min(med, key=med.get)
                    for c, name in (('pymc/national', 'pymc'), ('robyn/national', 'robyn')):
                        diff = (mer - oth[c]).dropna()
                        row.update({f'meridian_minus_{name}_median': diff.median(), f'meridian_lower_than_{name}': int((diff < 0).sum())})
                rows.append(row)
    return pd.DataFrame(rows)


def summarize(log=print) -> list:
    """The four summaries. s8_fits.csv has every fit; the other three are over the complete passes."""
    study = load()
    out = s8.frozen_dir(study) / 'sensitivity'
    df = fits_table(study)
    n = complete_passes(df)
    df.to_csv(out / 's8_fits.csv', index=False)
    counts = df['s8_status'].value_counts().to_dict()
    log(f"{len(df) - counts.get('not run', 0)} of {len(df)} fits run; by status: {counts}; {n} complete passes; code of the run: {run_code(study)}")
    for row in df[df['s8_status'] == 'rejected'].to_dict('records'):
        log(f"REJECTED, not summarised: {row['cell']} on {row['dataset']}: {row['s8_verification'][:300]}")
    done = df[df['seed_index'] <= n]
    paths = [out / 's8_fits.csv']
    for name, table in (('s8_paired.csv', paired(done)), ('s8_suggested_rule.csv', suggested_rule(done)),
                        ('s8_abstract.csv', abstract(done, _other_platforms(study)))):
        table.insert(0, 'passes', n)
        table.to_csv(out / name, index=False)
        paths.append(out / name)
    return paths
