"""Report tables and figures from the current raw results (protocol sections 8 and 9.7).

Everything is regenerated from results/<version>/fits; nothing is read from an older scorecard.
Written to results/<version>/report/:

    report.md            the tables below with their denominators, in reading order
    feasibility.csv      per cell: screening decision, pilot times, evaluation fits by state
    runtime.csv          per cell: complete iteration time (median, min, max), peak memory, CPU cores
                         used, over accepted evaluation fits; censored fits counted, never averaged
    accuracy_<group>.csv per comparison group, family and profile: every metric's median, min and max
                         (prediction, effect recovery, uncertainty and budget allocation)
                         on the group's COMMON SUCCESSFUL SUBSET (the dataset seeds every member of the
                         group has an accepted fit for), with that subset's size and every member's
                         all-attempt counts. A member with no accepted fit stays in the table with
                         blank metrics and the subset is then empty: the survivors are not renamed
                         an all-platform comparison.
    paired_<group>.csv   per dataset seed differences between each pair of members on the common
                         subset: median and a bootstrap interval over seeds
    workflow.csv         the practical-workflow comparison: per platform, family and profile the most
                         granular configuration the screen admitted (chosen without evaluation truth),
                         scored on the same national outcomes
    individual.csv       every accepted evaluation fit's metrics (the ten seeds are shown, not only summaries)
    fig_*.png            individual results by platform for the headline metrics

Comparison groups (protocol section 5):
    national          meridian/national, pymc/national, robyn/national     (all three platforms)
    geographic        meridian/geo, pymc/geo                               (the two panel models)
    product_national  meridian/per_product, pymc/product, robyn/per_product
    product_geo       meridian/per_product_geo                             (Meridian only)
"""
from __future__ import annotations

import json
import os
from itertools import combinations

import numpy as np
import pandas as pd

from . import results, screen
from .config import ROOT, Study
from .scoring import coverage, scorecard

GROUPS = {
    'national': ['meridian/national', 'pymc/national', 'robyn/national'],
    'geographic': ['meridian/geo', 'pymc/geo'],
    'product_national': ['meridian/per_product', 'pymc/product', 'robyn/per_product'],
    'product_geo': ['meridian/per_product_geo'],
}
HEADLINE = ['test_mape', 'train_contrib_err_media', 'train_media_err', 'train_media_err_rel', 'train_misallocation', 'train_roi_mdape',
            'train_coverage', 'train_width', 'alloc_regret_pct', 'alloc_capture_pct']
ALLOCATION = ['alloc_regret_pct', 'alloc_capture_pct', 'alloc_gain_true_pct', 'alloc_gain_realized_pct', 'alloc_gain_predicted_pct',
              'alloc_level_ratio', 'alloc_share_dist', 'alloc_media_share_window_pct', 'alloc_gain_true_kpi_pct', 'alloc_regret_kpi_pct']
ALLOCATION_EXPECTED = ['alloc_exp_regret_pct', 'alloc_exp_capture_pct', 'alloc_exp_gain_true_pct', 'alloc_exp_gain_realized_pct',
                       'alloc_exp_gain_predicted_pct', 'alloc_exp_gain_true_kpi_pct']
GEO_HEADLINE = ['test_geo_mape', 'train_geo_contrib_err_media', 'train_geo_roi_mdape', 'train_geo_coverage']
GRANULARITY = {'meridian': ['meridian/geo', 'meridian/national'], 'pymc': ['pymc/geo', 'pymc/national'], 'robyn': ['robyn/national']}
PRODUCT_GRANULARITY = {'meridian': ['meridian/per_product_geo', 'meridian/per_product'], 'pymc': ['pymc/product'],
                       'robyn': ['robyn/per_product']}


def _metrics(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c.startswith(('train_', 'test_', 'alloc_')) and pd.api.types.is_numeric_dtype(df[c])]


def _summ(sub: pd.DataFrame, metrics: list, seeds: dict | None = None) -> dict:
    """Median, min and max of each metric; a metric in `seeds` only over those dataset seeds."""
    out = {}
    for m in metrics:
        v = sub[m] if m in sub else pd.Series(dtype=float)
        if seeds is not None and m in seeds:
            v = v[sub['seed_index'].isin(seeds[m])]
        v = v.dropna()
        out[f'{m}_n'] = int(len(v))                      # the values behind the summary (blank ones are not counted)
        out[f'{m}_median'] = float(v.median()) if len(v) else np.nan
        out[f'{m}_min'] = float(v.min()) if len(v) else np.nan
        out[f'{m}_max'] = float(v.max()) if len(v) else np.nan
    return out


def runtime_table(ev: pd.DataFrame, study: Study) -> pd.DataFrame:
    rows = []
    budget = study.execution['budget_min']
    for cell, sub in ev.groupby('cell', sort=False):
        ok = sub[sub['verdict'] == 'accepted']
        done = sub[sub['status'] == 'ok']
        timed = done[~done['runtime_flagged'].astype(bool)]           # fits measured on AC power (decisions.md D13)
        med = float(timed['runtime_min'].median()) if len(timed) else np.nan
        rows.append({'cell': cell, 'family': sub['family'].iloc[0], 'profile': sub['profile'].iloc[0],
                     'configuration': sub['configuration'].iloc[0], 'attempted': len(sub), 'completed': len(done),
                     'accepted': len(ok), 'censored_at_deadline': int(sub['censored'].sum()),
                     'runtime_flagged': int(done['runtime_flagged'].astype(bool).sum()),
                     'timed_over_frequent': int((timed['runtime_min'] > budget['frequent']).sum()),
                     'runtime_min_median': med, 'runtime_min_min': float(timed['runtime_min'].min()) if len(timed) else np.nan,
                     'runtime_min_max': float(timed['runtime_min'].max()) if len(timed) else np.nan,
                     'runtime_ex_alloc_min_median': float(timed['runtime_ex_alloc_min'].median()) if len(timed) else np.nan,
                     'class': ('frequent iteration' if med <= budget['frequent'] else 'usable, costly' if med <= budget['usable']
                               else 'outside budget') if len(timed) else None,
                     'peak_rss_gib_max': float(sub['peak_rss_gib'].max()),
                     'cpu_cores_used_median': float(timed['cpu_cores_used'].median()) if len(timed) else np.nan})
    return pd.DataFrame(rows)


def group_tables(ev: pd.DataFrame, study: Study, name: str, members: list, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    acc, paired = [], []
    metrics = _metrics(ev)
    n_eval = int(study.raw['stages']['eval'])
    sub_all = ev[ev['configuration'].isin(members)]
    for (family, profile), sub in sub_all.groupby(['family', 'profile'], sort=False):
        ok = sub[sub['verdict'] == 'accepted']
        seeds = [set(ok.loc[ok['configuration'] == m, 'seed_index']) for m in members]
        common = sorted(set.intersection(*seeds)) if all(seeds) else []
        # Allocation metrics are summarized on the common seeds where every member has a value, so a
        # failed allocation step drops that seed for the whole group, not only for its own member.
        on_all = ok[ok['seed_index'].isin(common)]
        alloc_seeds = {a: set.intersection(*(set(on_all.loc[(on_all['configuration'] == c) & on_all[a].notna(), 'seed_index'])
                                             for c in members))
                       for a in metrics if a.startswith('alloc_')}
        for m in members:
            ms = sub[sub['configuration'] == m]
            on = ok[(ok['configuration'] == m) & ok['seed_index'].isin(common)]
            acc.append({'group': name, 'family': family, 'profile': profile, 'configuration': m, 'planned': n_eval,
                        'attempted': len(ms), 'accepted': int((ms['verdict'] == 'accepted').sum()),
                        'not_accepted': json.dumps(ms.loc[ms['verdict'] != 'accepted', 'verdict'].value_counts().to_dict()),
                        'common_subset': len(common), 'runtime_min_median': float(on['runtime_timed_min'].median()) if len(on) else np.nan,
                        'alloc_ok': int((on['alloc_status'] == 'ok').sum()) if 'alloc_status' in on else 0,
                        'alloc_not_ok': json.dumps(ms.loc[(ms['verdict'] == 'accepted') & (ms['alloc_status'] != 'ok'), 'alloc_status']
                                                   .fillna('none').value_counts().to_dict()) if 'alloc_status' in ms else '{}',
                        'alloc_products_flagged': int(on['alloc_products_flagged'].sum()) if 'alloc_products_flagged' in on else 0,
                        **_summ(on, metrics, alloc_seeds)})
        for a, b in combinations(members, 2):
            xa = ok[(ok['configuration'] == a) & ok['seed_index'].isin(common)].set_index('seed_index')
            xb = ok[(ok['configuration'] == b) & ok['seed_index'].isin(common)].set_index('seed_index')
            for m in HEADLINE + GEO_HEADLINE + ['runtime_timed_min']:
                if m not in xa or m not in xb:
                    continue
                d = (xa[m] - xb[m]).dropna()
                if len(d) == 0:
                    continue
                boot = [float(np.median(rng.choice(d.to_numpy(), len(d)))) for _ in range(2000)] if len(d) > 1 else [np.nan]
                paired.append({'group': name, 'family': family, 'profile': profile, 'a': a, 'b': b, 'metric': m, 'seeds': len(d),
                               'median_a_minus_b': float(d.median()), 'boot90_lo': float(np.nanquantile(boot, 0.05)),
                               'boot90_hi': float(np.nanquantile(boot, 0.95)), 'a_lower_in': int((d < 0).sum())})
    return pd.DataFrame(acc), pd.DataFrame(paired)


def workflow_table(ev: pd.DataFrame, study: Study) -> pd.DataFrame:
    """Per family, profile and platform: the platform's most granular configuration admitted by the
    screen and kept on the roster (the selected workflow), with its accuracy on two denominators,
    both labelled: `<metric>_median` (with `_n`, `_min`, `_max`) over the configuration's own
    accepted fits, and `<metric>_common_median` (with `_common_n`, ...) over the block's common
    subset, the seeds accepted by every selected workflow of the family and profile
    (`common_members` names them, `common_seeds` counts them; an allocation metric's common
    values are further restricted to the seeds where every member has one, as in the same-input
    comparisons). A platform without a selected workflow keeps its row, with a note. The
    protocol's accuracy-comparison rule is the common subset; the own-fit medians are descriptive
    (decisions.md D24)."""
    decisions = screen.effective_decisions(study)
    rp = screen.roster_path(study)
    roster = set(json.loads(rp.read_text())['cells']) if rp.exists() else set()
    rows = []
    metrics = [m for m in _metrics(ev) if '_geo_' not in m]
    for profile, spec in study.profiles.items():
        order = PRODUCT_GRANULARITY if spec['products'] > 1 else GRANULARITY
        for family in study.families:
            selected = {}
            for platform, confs in order.items():
                selected[platform] = next((c for c in confs if f'{family}/{profile}/{c}' in roster), None)
            members = {p: f'{family}/{profile}/{c}' for p, c in selected.items() if c is not None}
            ok_all = ev[(ev['verdict'] == 'accepted') & ev['cell'].isin(members.values())]
            seeds = [set(ok_all.loc[ok_all['cell'] == cell, 'seed_index']) for cell in members.values()]
            common = sorted(set.intersection(*seeds)) if seeds and all(seeds) else []
            on_all = ok_all[ok_all['seed_index'].isin(common)]
            alloc_seeds = {a: set.intersection(*(set(on_all.loc[(on_all['cell'] == cell) & on_all[a].notna(), 'seed_index'])
                                                 for cell in members.values())) if members else set()
                           for a in metrics if a.startswith('alloc_')}
            for platform, confs in order.items():
                chosen = selected[platform]
                row = {'family': family, 'profile': profile, 'platform': platform, 'workflow': chosen,
                       'rule': 'most granular configuration admitted by the screen and kept on the roster',
                       'medians_over': "the configuration's own accepted fits",
                       'common_over': 'seeds accepted by every selected workflow of the family and profile',
                       'common_members': ','.join(c for _, c in sorted(selected.items()) if c is not None), 'common_seeds': len(common)}
                if chosen is None:
                    states = {c: decisions.get(f'{family}/{profile}/{c}', {}).get('decision', 'not screened') for c in confs}
                    rows.append({**row, 'note': f'no admitted configuration: {states}'})
                    continue
                sub = ev[(ev['cell'] == f'{family}/{profile}/{chosen}')]
                ok = sub[sub['verdict'] == 'accepted']
                on = ok[ok['seed_index'].isin(common)]
                rows.append({**row, 'attempted': len(sub), 'accepted': len(ok),
                             'runtime_min_median': float(ok['runtime_timed_min'].median()) if len(ok) else np.nan, **_summ(ok, metrics),
                             'runtime_min_common_median': float(on['runtime_timed_min'].median()) if len(on) else np.nan,
                             **{_common_key(k): v for k, v in _summ(on, metrics, alloc_seeds).items()}})
    return pd.DataFrame(rows)


def _common_key(k: str) -> str:
    """`<metric>_<stat>` -> `<metric>_common_<stat>` (the statistics _summ writes)."""
    for stat in ('_median', '_min', '_max', '_n'):
        if k.endswith(stat):
            return k[:-len(stat)] + '_common' + stat
    return k


def _md(df: pd.DataFrame, cols: list, digits: int = 1) -> str:
    if df.empty:
        return '_none_\n'
    cols = [c for c in cols if c in df.columns]
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '|'.join('---' for _ in cols) + '|']
    for r in df[cols].to_dict('records'):
        cells = []
        for c in cols:
            v = r[c]
            cells.append('' if v is None or (isinstance(v, float) and np.isnan(v)) else f'{v:.{digits}f}' if isinstance(v, float) else str(v))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines) + '\n'


def figures(ev: pd.DataFrame, out) -> list:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    paths = []
    ok = ev[ev['verdict'] == 'accepted']
    if ok.empty:
        return paths
    for metric, label in (('train_contrib_err_media', 'Channel contribution error, % of true media effect (training window)'),
                          ('test_mape', 'Held-out national KPI MAPE, %'), ('runtime_timed_min', 'Complete iteration, minutes (on AC power)')):
        if metric not in ok:
            continue
        cells = [(f, p) for p in ok['profile'].unique() for f in ok['family'].unique() if len(ok[(ok['family'] == f) & (ok['profile'] == p)])]
        if not cells:
            continue
        ncol = min(3, len(cells))
        nrow = int(np.ceil(len(cells) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.2 * nrow), squeeze=False)
        for ax, (family, profile) in zip(axes.ravel(), cells):
            sub = ok[(ok['family'] == family) & (ok['profile'] == profile)]
            confs = list(sub['configuration'].unique())
            for i, c in enumerate(confs):
                v = sub.loc[sub['configuration'] == c, metric].dropna()
                if not len(v):                                  # every value excluded (e.g. all timings flagged): nothing to draw
                    continue
                ax.plot(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)) if len(v) > 1 else [i], v, 'o', ms=4, alpha=0.75, color='#33558b')
                ax.hlines(v.median(), i - 0.25, i + 0.25, color='#b23a48', lw=2)
            ax.set_xticks(range(len(confs)))
            ax.set_xticklabels([c.replace('/', '\n') for c in confs], fontsize=7)
            ax.set_title(f'{family} / {profile}', fontsize=9)
            ax.grid(axis='y', alpha=0.3)
            if metric != 'train_media_err':
                ax.set_ylim(bottom=0)
        for ax in axes.ravel()[len(cells):]:
            ax.axis('off')
        fig.suptitle(f'{label}: every accepted evaluation fit (dots), median (bar)', fontsize=10)
        fig.tight_layout()
        p = out / f'fig_{metric}.png'
        fig.savefig(p, dpi=130)
        plt.close(fig)
        paths.append(p)
    return paths


def sensitivity_scope(study: Study) -> list:
    """The scope bullet that adds the sensitivity analyses' machine time and evaluation fits, if they exist."""
    sdir = study.results_dir / 'sensitivity'
    if not sdir.exists():
        return []
    from . import sensitivity
    al = study.execution['allowance_h']
    line = (f'- With the sensitivity analyses (decisions.md D15 to D17 and D20; {os.path.relpath(sdir, ROOT)}/report.md): '
            f'{sensitivity._all_hours(study):.1f} recorded machine-hours across all ledgers, within the '
            f'{al["total"] - al["reserve_non_fitting"]} h fitting cap the budget check applies to all recorded time')
    pf = sdir / 'practitioner_fits.csv'
    if pf.exists():
        line += f'; {len(pd.read_csv(pf))} evaluation fits across the primary and R-hat < 1.2 analyses'
    return [line + '. The findings below draw on both.']


def findings(study: Study) -> list:
    """The hand-written interpretation (docs/<version>/findings.md), one heading level down, if it exists."""
    path = ROOT / 'docs' / study.version / 'findings.md'
    if not path.exists():
        return []
    text = '\n'.join('#' + line if line.startswith('#') else line for line in path.read_text().splitlines())
    return [text + '\n', f'_Included from docs/{study.version}/findings.md: written by hand after the results were seen, unlike the '
                         'generated sections of this report._\n']


def build(study: Study, df: pd.DataFrame | None = None) -> list:
    """The report from the raw fit results, or from a scorecard just computed from them (`df`)."""
    out = study.results_dir / 'report'
    out.mkdir(parents=True, exist_ok=True)
    df = scorecard(study) if df is None else df
    paths = []
    if df.empty:
        raise SystemExit('no results yet')
    df.to_csv(study.results_dir / 'scorecard.csv', index=False)
    ev = df[df['stage'] == 'eval']
    cov = coverage(study, df)
    rng = np.random.default_rng(int(study.raw['study']['root_seed']))
    tables = {'feasibility': cov, 'runtime': runtime_table(ev, study) if len(ev) else pd.DataFrame(),
              'workflow': workflow_table(ev, study) if len(ev) else pd.DataFrame(),
              'individual': ev[ev['verdict'] == 'accepted'] if len(ev) else pd.DataFrame()}
    for name, members in GROUPS.items():
        a, p = group_tables(ev, study, name, members, rng) if len(ev) else (pd.DataFrame(), pd.DataFrame())
        tables[f'accuracy_{name}'], tables[f'paired_{name}'] = a, p
    for name, t in tables.items():
        p = out / f'{name}.csv'
        t.to_csv(p, index=False)
        paths.append(p)
    paths += figures(ev, out) if len(ev) else []

    used = results.ledger_hours(study)
    al = study.execution['allowance_h']
    fz = study.results_dir / 'freeze.json'
    frozen = json.loads(fz.read_text()) if fz.exists() else None
    md = [f'# Open-source MMM on a laptop: results of {study.version}\n',
          f'Generated {results.now()} from the raw fit results. Protocol: docs/open_source_mmm_laptop_study_plan_2026-09-29.md; '
          f'implementation decisions: docs/{study.version}/decisions.md.\n',
          '## Scope and budget\n',
          f'- Frozen primary evaluation. Machine time used: {used["total"]:.1f} h of the {al["total"]} h allowance (development fits {used["development"]:.1f} h of '
          f'{al["development"]} h; evaluation fits {used["evaluation"]:.1f} h; generation, audits and scoring {used["non_fitting"]:.1f} h).',
          f'- Screen: {cov["screen"].value_counts().to_dict()} over {len(cov)} configuration cells.',
          f'- Evaluation: {int(cov["eval_planned"].sum())} fits planned on the roster, {int(cov["eval_attempted"].sum())} attempted, '
          f'{int(cov["eval_accepted"].sum())} accepted, {int(cov["eval_unattempted"].sum())} not attempted.',
          *sensitivity_scope(study),
          f'- Robyn is accepted on finite outputs and an exact reconstruction, not on convergence (no R-hat exists for it): its own '
          f'search diagnostics say NOT converged in {int(ev["native_not_converged"].fillna(False).astype(bool).sum())} of '
          f'{int(ev["native_not_converged"].notna().sum())} evaluation fits. The Bayesian platforms\' convergence monitoring is not '
          f'identical either: Meridian\'s adapter checks every posterior variable, derived ones included, PyMC-Marketing\'s its free '
          f'parameters and channel contributions (decisions.md D15).',
          '- Changes after the freeze, all before any accuracy result was examined (decisions.md): invalid Meta 16-channel '
          'markets redrawn before any evaluation fit (D12); fits run partly on battery or beside another CPU-bound job keep '
          'their accuracy but not their time, and fits now start only on a quiet machine (D13); the numerical oracle\'s '
          'resolution raised to 64,000 budget units under the preregistered tolerance (D14).',
          '- Unconfigured (reported, never fitted): ' + '; '.join(f'{k}: {" ".join(str(v).split())}' for k, v in (study.raw.get('unconfigured') or {}).items()),
          '- Conclusions are limited to these generators, sizes, settings, versions and this machine. Ten seeds a cell are shown '
          'individually (individual.csv, figures); medians carry wide uncertainty and are not a ranking of platforms.\n',
          *findings(study),
          '## Feasibility: every configuration cell\n',
          'Pilot times are the two development fits; evaluation counts are the denominators of every accuracy table. '
          'A timeout is a censored duration (at least the deadline), not a completed fit.\n',
          'Cells marked `repair` were rejected as unconverged by the screen and admitted, or decided, at the one repaired '
          'configuration (`screen_before_repair` is the screening decision; decisions.md D10).\n',
          _md(cov, ['cell', 'screen', 'settings_variant', 'screen_before_repair', 'pilot_min', 'eval_planned', 'eval_attempted', 'eval_accepted', 'eval_unconverged', 'eval_timeout',
                    'eval_memory', 'eval_adapter_error', 'eval_failed_checks', 'eval_dataset_excluded', 'eval_unattempted']),
          '### Cells not admitted, and why\n',
          _md(cov[~cov['screen'].isin(['admitted'])], ['cell', 'screen', 'screen_reason']),
          '## Complete iteration time and memory (evaluation fits)\n',
          'Complete iteration as measured; `runtime_ex_alloc_min` leaves out the allocation response the adapters compute since '
          'the screen (decisions.md D11), the like-for-like counterpart of the pilot times. Times are summarized over fits '
          'measured on AC power with no other heavy workload: `runtime_flagged` fits ran at least partly on battery or beside '
          'another CPU-bound job (decisions.md D13); their accuracy is in every accuracy table, their time in no runtime summary. '
          '`class` is the class of the cell\'s MEDIAN iteration; `timed_over_frequent` counts its timed fits above the frequent budget.\n',
          _md(tables['runtime'], ['cell', 'attempted', 'completed', 'accepted', 'censored_at_deadline', 'runtime_flagged', 'timed_over_frequent', 'runtime_min_median', 'runtime_min_min',
                                  'runtime_min_max', 'runtime_ex_alloc_min_median', 'class', 'peak_rss_gib_max', 'cpu_cores_used_median'], 2)]
    titles = {'national': 'National comparison: all three platforms on the same national series',
              'geographic': 'Geographic comparison: the two configured panel models',
              'product_national': 'Product panel, national: all three platforms',
              'product_geo': 'Product panel, geographic: Meridian only'}
    for name in GROUPS:
        a = tables[f'accuracy_{name}']
        md += [f'## {titles[name]}\n',
               'Medians over the common accepted subset of dataset seeds (`common_subset`: the seeds on which every member\'s fit '
               'was accepted; for Robyn acceptance is the reconstruction check, not convergence, and its own search diagnostics '
               'often say NOT converged); `accepted` of `attempted` is every attempt. Errors in %, misallocation in points; '
               '`media_err` is the signed media bias in points of total KPI, `media_err_rel` the same in % of the true media effect. Effect metrics are for the training window; `test_mape` is the '
               'held-out forecast, a separate outcome: good prediction does not establish correct attribution. `alloc_regret_pct` '
               'and `alloc_capture_pct` score the budget plan each model recommends for the held-out weeks against the numerical '
               'oracle (osstudy/allocation.py), a secondary outcome; see the budget-allocation section for definitions and counts.\n',
               _md(a, ['family', 'profile', 'configuration', 'attempted', 'accepted', 'common_subset', 'runtime_min_median']
                   + [f'{m}_median' for m in HEADLINE + (GEO_HEADLINE if name in ('geographic', 'product_geo') else [])])]
        p = tables[f'paired_{name}']
        if len(p):
            md += ['Paired differences per dataset seed (a minus b; median and bootstrap 90% interval over seeds):\n',
                   _md(p[p['metric'].isin(['train_contrib_err_media', 'test_mape', 'runtime_timed_min'])],
                       ['family', 'profile', 'a', 'b', 'metric', 'seeds', 'median_a_minus_b', 'boot90_lo', 'boot90_hi', 'a_lower_in'], 2)]
    md += ['## Budget allocation (secondary outcome)\n',
           'Each model\'s window-plan response curves choose a plan for the held-out weeks (channel multipliers in the configured '
           'bounds, total spend fixed, whole units of 1/4,000 of the budget; one optimizer for every model). The plan is valued '
           'exactly on the true response and compared with the numerical oracle: the best plan in whole budget units on the '
           'true response, or the status quo where that is better; it is the optimum over plans in whole units, not of the '
           'continuous problem. `regret` is the window-plan revenue lost against the oracle, % of the oracle\'s. The gains are '
           'all % of the SAME denominator, the TRUE window-plan revenue of the actual plan R(1): `gain_true` what the oracle '
           'gains, `gain_realized` what the model\'s plan gains, `gain_predicted` what the model\'s own curves say its plan '
           'gains; `level_ratio` is the model\'s window-plan revenue of the actual plan over the true one. `capture` is '
           'gain_realized / gain_true, % (negative: worse than the actual plan), only where gain_true is at least 1% of R(1); '
           '`alloc_capture_pct_n` is the number of fits with an eligible product behind its median. `share_dist` (spend-share '
           'points between the model\'s and the oracle\'s plan) is descriptive: plans far apart can be worth nearly the same. '
           '`alloc_ok` counts the common-subset fits whose allocation step completed; `alloc_not_ok` the accepted fits whose step '
           'failed or ran out of time (their primary outcomes stand). The window-plan revenue is only part of the business\'s '
           'revenue: `media_share_window` is R(1) as % of the window\'s total KPI, and `gain_true_kpi`, `regret_kpi` restate the '
           'achievable gain and the regret on that total. KPI amounts per fit are in individual.csv. decisions.md D11, D14.\n',
           'These are HINDSIGHT measures: the truth includes the held-out weeks\' realized response shocks (Meta\'s campaign '
           'conversion rates, Google\'s revenue per conversion), which the oracle exploits and no model can foresee. The '
           'expected-response sensitivity below separates that part (decisions.md D15).\n']
    for name in GROUPS:
        md += [f'### {titles[name]}\n', _md(tables[f'accuracy_{name}'], ['family', 'profile', 'configuration', 'common_subset', 'alloc_ok',
                                                                       'alloc_not_ok', 'alloc_products_flagged', 'alloc_capture_pct_n']
                                            + [f'{m}_median' for m in ALLOCATION])]
    md += ['## Budget allocation against the expected response (sensitivity, decisions.md D15)\n',
           'The same model plans, valued on the EXPECTED response (every random response factor of the window at its '
           'expectation) against that response\'s own oracle: regret a model could in principle avoid. PyMC Labs\' response has '
           'no random factor, so its rows equal the hindsight ones; Google\'s revenue per conversion varies by +-1.4%; Meta\'s '
           'campaign conversion rates vary about as much as their mean.\n']
    for name in GROUPS:
        md += [f'### {titles[name]}\n', _md(tables[f'accuracy_{name}'], ['family', 'profile', 'configuration', 'common_subset',
                                                                       'alloc_exp_capture_pct_n'] + [f'{m}_median' for m in ALLOCATION_EXPECTED])]
    md += ['## Practical workflow: each platform\'s most granular admitted configuration\n',
           'Differences here combine model and aggregation choices, and which datasets each configuration had accepted; kept apart '
           'from the same-input comparisons above. Two denominators, both shown: `*_median` over the configuration\'s own accepted '
           'fits (descriptive; decisions.md D24), and `*_common_median` over the block\'s common subset, the `common_seeds` seeds '
           'accepted by every selected workflow of the family and profile (`common_members`), the protocol\'s comparison rule. '
           'An allocation metric\'s common median is over the common seeds where every member has a value (`*_common_n`).\n',
           _md(tables['workflow'], ['family', 'profile', 'platform', 'workflow', 'attempted', 'accepted', 'runtime_min_median']
               + [f'{m}_median' for m in HEADLINE] + ['common_members', 'common_seeds', 'runtime_min_common_median']
               + [f'{m}_common_median' for m in HEADLINE] + ['alloc_regret_pct_common_n', 'alloc_capture_pct_common_n', 'note'])]
    bad = df[(df['verdict'] != 'accepted')]
    md += ['## Every attempt that was not accepted\n', _md(bad.assign(why=bad['why'].astype(str).str.slice(0, 160)),
                                                          ['cell', 'settings_variant', 'dataset', 'stage', 'verdict', 'runtime_min', 'why'], 2)]
    if frozen:
        md += ['## Frozen settings\n', f"Frozen {frozen['frozen_at']} at commit {frozen['commit']}{' (uncommitted changes)' if frozen['dirty'] else ''}.\n"]
        for conf, v in frozen['configurations'].items():
            md.append(f"- `{conf}`: {v['engine_version']}; " + ', '.join(f'{k}={val}' for k, val in v['settings'].items()
                                                                          if not isinstance(val, (dict, list)) and len(str(val)) < 40))
        if frozen.get('repair'):
            md.append(f"- Repaired configuration, for the cells evaluated at settings variant `repair`: {frozen['repair']['settings']}")
    p = out / 'report.md'
    p.write_text('\n'.join(md) + '\n')
    paths.append(p)
    return paths
