"""Tables, figures and numbers of the paper, generated from the study's results.

Run from the repository root in the driver environment, then build the PDF:

    .venv-oss/bin/python paper/build_assets.py
    cd paper && latexmk -pdf open-source-mmm-study.tex

It reads results/oss_laptop_v1/ (the frozen evaluation, its report tables and the sensitivity
analyses) and writes paper/generated/. No number in a table or figure of the paper is typed by
hand; numbers.tex holds the counts and statistics the text quotes.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = Path(os.environ.get('OSSTUDY_RESULTS', ROOT / 'results')) / 'oss_laptop_v1'
REP = RES / 'report'
SEN = RES / 'sensitivity'
OUT = ROOT / 'paper' / 'generated'

FAM = {'pymclabs': 'PyMC Labs', 'google': 'Google', 'meta': 'Meta'}
PLAT = {'meridian': 'Meridian', 'pymc': 'PyMC-Marketing', 'robyn': 'Robyn'}
PROF = {'reference': 'Reference', 'geo16': 'Geo16', 'media16': 'Media16', 'product': 'Product'}
MODE = {'national': 'national', 'geo': 'geo', 'per_product': 'per-product', 'per_product_geo': 'per-product geo',
        'product': 'product'}
CONFIGS = {'single': ['meridian/national', 'pymc/national', 'robyn/national', 'meridian/geo', 'pymc/geo'],
           'product': ['meridian/per_product', 'pymc/product', 'robyn/per_product', 'meridian/per_product_geo']}
FAM_COLOR = {'pymclabs': '#1f77b4', 'google': '#ff7f0e', 'meta': '#2ca02c'}
PLAT_COLOR = {'meridian': '#4c72b0', 'pymc': '#dd8452', 'robyn': '#55a868'}
PLAT_MARK = {'meridian': 'o', 'pymc': 's', 'robyn': '^'}


def cfg(c: str) -> str:
    p, m = c.split('/')
    return f'{PLAT[p]} {MODE[m]}'


def num(x, d: int = 1, sign: bool = False) -> str:
    if x is None or pd.isna(x):
        return '--'
    x = float(x)
    if round(x, d) == 0:
        x = 0.0
    s = f'{x:+.{d}f}' if sign else f'{x:.{d}f}'
    return s.replace('-', '$-$')


def signed(x, d: int = 1) -> str:
    """A signed number that keeps the sign of a value that rounds to zero (decisions.md D43): the
    paired-differences table counts the seeds where a difference is negative, so '+0' beside a count
    that includes the seed would mislead."""
    if x is None or pd.isna(x):
        return '--'
    x = float(x)
    if round(x, d) == 0 and x != 0:
        return ('$-$' if x < 0 else '+') + f'{0:.{d}f}'
    return num(x, d, True)


def tex_escape(s: str) -> str:
    return (str(s).replace('\\', r'\textbackslash{}').replace('_', r'\_').replace('%', r'\%').replace('&', r'\&')
            .replace('#', r'\#').replace('>', r'$>$').replace('<', r'$<$'))


def tabular(name: str, colspec: str, head: list[str], rows: list) -> None:
    lines = [f'\\begin{{tabular}}{{{colspec}}}', r'\toprule'] + [h if h.startswith('\\') else h + r' \\' for h in head] + [r'\midrule']
    for r in rows:
        lines.append(r if r.startswith('\\') else r + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    (OUT / name).write_text('\n'.join(lines) + '\n')


def load() -> dict:
    sc = pd.read_csv(RES / 'scorecard.csv')
    ev = sc[sc['stage'] == 'eval']
    d = {'sc': sc, 'ev': ev, 'acc': ev[ev['verdict'] == 'accepted'].copy(),
         'pf': pd.read_csv(SEN / 'practitioner_fits.csv'),
         'feas': pd.read_csv(REP / 'feasibility.csv'), 'rt': pd.read_csv(REP / 'runtime.csv'),
         'nat': pd.read_csv(REP / 'accuracy_national.csv'), 'pair': pd.read_csv(REP / 'paired_national.csv'),
         'pgeo_strict': pd.read_csv(REP / 'accuracy_product_geo.csv'),
         'wf': pd.read_csv(REP / 'workflow.csv'), 'pscr': pd.read_csv(SEN / 'practitioner_screen.csv'),
         'pgeo': pd.read_csv(SEN / 'practitioner_accuracy_geographic.csv'),
         'pnat': pd.read_csv(SEN / 'practitioner_accuracy_national.csv'),
         's1': pd.read_csv(SEN / 's1_fits.csv'), 's2': pd.read_csv(SEN / 's2_paired.csv'),
         's3': pd.read_csv(SEN / 's3_paired.csv'),
         's4': pd.read_csv(SEN / 's4_paired.csv') if (SEN / 's4_paired.csv').exists() else pd.DataFrame(),
         'within': pd.read_csv(SEN / 'practitioner_strict_vs_loose_within.csv')}
    REV = RES / 'revision'      # the revision's tables (scripts/revision_report.py; decisions.md D38 to D40)
    # The accuracy tables of the intermediate standard are not printed in the paper; they are in the results
    # archive as revision/intermediate_accuracy_national.csv and revision/intermediate_accuracy_geographic.csv.
    for k, f in (('ifits', 'intermediate_fits.csv'), ('icounts', 'intermediate_counts.csv')):
        d[k] = pd.read_csv(REV / f)
    for k, f in (('ppred', 'prior_predictive.csv'), ('psens', 'prior_sensitivity_summary.csv'), ('psfits', 'prior_sensitivity_fits.csv'),
                 ('psorder', 'prior_sensitivity_ordering.csv'),
                 ('seeds', 'seeds_summary.csv'), ('seedsd', 'seeds_datasets.csv'), ('seedfits', 'seeds_fits.csv'),
                 ('mcexact', 'mc_error_exact.csv'), ('mcapprox', 'mc_error_approx.csv'), ('mcstored', 'mc_error_stored.csv'),
                 ('revhours', 'hours.csv'), ('rejtot', 'rejected_totals.csv'), ('ssbase', 'spend_share_baseline.csv'),
                 ('sssplit', 'spend_share_split.csv'), ('robsel', 'robyn_selection.csv'),
                 ('pmpred', 'pymc_prior_predictive.csv'), ('pmfits', 'pymc_sensitivity_fits.csv'),
                 ('pmsum', 'pymc_sensitivity_summary.csv')):
        d[k] = pd.read_csv(REV / f) if (REV / f).exists() else pd.DataFrame()
    for k, f in (('s5b', 's5_bounds.csv'), ('s5bc', 's5_bounds_by_configuration.csv'), ('s5t', 's5_ties.csv'),
                 ('s5s', 's5_curve_shape.csv'), ('s5c', 's5_curves.csv')):
        d[k] = pd.read_csv(SEN / f) if (SEN / f).exists() else pd.DataFrame()
    diags = sorted((SEN / 's5').glob('pymc_geo_saturation_google-reference-e04.json')) if (SEN / 's5').exists() else []
    d['diag'] = json.loads(diags[0].read_text()) if diags else {}
    d['s5common'] = pd.read_csv(SEN / 's5_bounds_common.csv') if (SEN / 's5_bounds_common.csv').exists() else pd.DataFrame()
    d['tmr'] = pd.read_csv(SEN / 'true_marginal_returns_summary.csv') if (SEN / 'true_marginal_returns_summary.csv').exists() else pd.DataFrame()
    if (SEN / 's5_alloc_fits.csv').exists():      # D40: the S5 summaries with equal weight per profile; the pooled ones stay for the comparison
        first = pd.read_csv(SEN / 's5_alloc_fits.csv')
        first = first[first['tie'] == 'first']
        key = ['cell', 'dataset', 'settings_variant']
        nb = first.groupby(key)['lo'].nunique()
        common = first.merge(nb[nb == first['lo'].nunique()].rename('n').reset_index()[key], on=key)
        for k, fits, by in (('s5b', first, ['family', 'lo', 'hi']), ('s5bc', first, ['family', 'configuration', 'lo', 'hi']),
                            ('s5common', common, ['family', 'lo', 'hi'])):
            d[k + '_pooled'] = d[k]
            d[k] = s5_summary(fits, by)
    d['s5excl'] = pd.read_csv(SEN / 's5_exclusions.csv') if (SEN / 's5_exclusions.csv').exists() else pd.DataFrame()
    for k, f in (('s7reps', 's7_robyn_representatives.csv'), ('s7fits', 's7_robyn_representatives_fits.csv')):      # S7 (decisions.md D49)
        d[k] = pd.read_csv(SEN / f) if (SEN / f).exists() else pd.DataFrame()
    for k, f in (('s8fits', 's8_fits.csv'), ('s8paired', 's8_paired.csv'), ('s8rule', 's8_suggested_rule.csv'),
                 ('s8abs', 's8_abstract.csv')):                                                                      # S8 (decisions.md D50)
        d[k] = pd.read_csv(SEN / f) if (SEN / f).exists() else pd.DataFrame()
    for k in ('acc', 'pf'):
        d[k]['platform'] = d[k]['configuration'].str.split('/').str[0]
    return d


# ---------------------------------------------------------------------------------------------- equal weight per profile

def by_profile(g: pd.DataFrame, stats: dict) -> dict:
    """decisions.md D40: each statistic within a profile, then the unweighted mean over the profiles that
    have a value. A pooled median weights a profile by its number of accepted fits; the protocol
    asks for equal weights in an aggregate."""
    out = {}
    for k, fn in stats.items():
        vals = [v for v in (fn(x) for _, x in g.groupby('profile')) if not pd.isna(v)]
        out[k] = float(np.mean(vals)) if vals else np.nan
    return out


S5_STATS = {'achievable': lambda g: g['alloc_gain_true_pct'].median(), 'estimated': lambda g: g['alloc_gain_predicted_pct'].median(),
            'realized': lambda g: g['alloc_gain_realized_pct'].median(), 'regret': lambda g: g['alloc_regret_pct'].median(),
            'worse_pct': lambda g: 100 * (g['alloc_gain_realized_pct'] < 0).mean(), 'moved_share': lambda g: g['moved_share_pct'].median()}


def s5_summary(fits: pd.DataFrame, by: list) -> pd.DataFrame:
    """osstudy.sensitivity._s5_summary with equal weight per profile."""
    rows = [{**dict(zip(by, k if isinstance(k, tuple) else (k,))), 'fits': len(g), 'profiles': g['profile'].nunique(), **by_profile(g, S5_STATS)}
            for k, g in fits.groupby(by, sort=True)]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- tables

def tab_screen(d: dict) -> None:
    feas, pscr = d['feas'].set_index('cell'), d['pscr'].set_index('cell')
    rows = []
    for prof in PROF:
        configs = CONFIGS['product' if prof == 'product' else 'single']
        if rows:
            rows.append(r'\midrule')
        for i, c in enumerate(configs):
            cells = []
            for fam in FAM:
                key = f'{fam}/{prof}/{c}'
                r, practitioner = feas.loc[key], pscr.loc[key, 'practitioner']
                if r['screen'] == 'admitted':
                    s = f"{int(r['eval_accepted'])}/{int(r['eval_attempted'])}" + (r'\textsuperscript{r}' if r['settings_variant'] == 'repair' else '')
                elif r['screen'] == 'costly':
                    s = 'costly'
                else:
                    s = 'rej.' + {'admitted': r'$^\dagger$', 'costly': r'$^\ddagger$'}.get(practitioner, '')
                cells.append(s)
            rows.append(' & '.join([PROF[prof] if i == 0 else '', cfg(c)] + cells))
    tabular('tab_screen.tex', 'llccc', [r'Profile & Configuration & PyMC Labs & Google & Meta'], rows)


def tab_runtime(d: dict) -> None:
    rt = d['rt']
    rows = []
    for c in CONFIGS['single'] + CONFIGS['product']:
        g = rt[rt['configuration'] == c]
        if g.empty:
            rows.append(' & '.join([cfg(c), '0', '--', '--', '--']))
            continue
        lo, hi = g['runtime_min_median'].min(), g['runtime_min_median'].max()
        rows.append(' & '.join([cfg(c), str(len(g)), f'{num(lo, 1)}--{num(hi, 1)}' if len(g) > 1 else num(lo, 1),
                                num(g['peak_rss_gib_max'].max(), 1), num(g['cpu_cores_used_median'].median(), 1)]))
    tabular('tab_runtime.tex', 'lcccc', [r'Configuration & Admitted cells & Median iteration (min) & Peak memory (GiB) & Cores used'], rows)


# The accuracy tables' columns. The error and the bias of the total are given on both denominators the
# protocol allowed (the true media effect and total sales), with the misallocation (decisions.md D40).
METRICS = [('train_contrib_err_media', 0, False), ('train_contrib_err_kpi', 1, False), ('train_media_err_rel', 0, True),
           ('train_media_err', 1, True), ('train_misallocation', 0, False), ('train_roi_mdape', 0, False),
           ('train_coverage', 0, False), ('test_mape', 1, False), ('alloc_regret_pct', 1, False)]
METRIC_COLS = 'r' * len(METRICS)


def _metric_head(lead: str) -> list:
    """The two header lines of an accuracy table whose leading columns are `lead` (their names, & separated)."""
    n = lead.count('&') + 1
    return [' & ' * n + r'\multicolumn{2}{c}{Contribution error} & \multicolumn{2}{c}{Media bias} & & & & &',
            rf'\cmidrule(lr){{{n + 1}-{n + 2}}}\cmidrule(lr){{{n + 3}-{n + 4}}}',
            lead + r' & \% media & pts sales & \% media & pts sales & Misalloc. & ROI err. & Cover. & Test MAPE & Regret']


MAPE_MARK = r'\textsuperscript{f}'  # Meridian's test MAPE is not reported in the body (decisions.md D19)
MERIDIAN_MAPE = '--' + MAPE_MARK


def _metric_cells(r, platform: str) -> list[str]:
    cells = [num(r[f'{m}_median'], dd, sg) for m, dd, sg in METRICS]
    if platform == 'meridian':
        cells[[m for m, _, _ in METRICS].index('test_mape')] = MERIDIAN_MAPE
    return cells


def _range(lo, hi, d: int, sign: bool) -> str:
    return rf'{{\scriptsize [{num(lo, d, sign)}, {num(hi, d, sign)}]}}'


def _range_cells(r, platform: str) -> list[str] | None:
    """The minimum and maximum behind each median, for the line under it; None when no metric rests on
    more than one fit (a range would repeat the value)."""
    cells = []
    for m, dd, sg in METRICS:
        hide = (m == 'test_mape' and platform == 'meridian') or pd.isna(r.get(f'{m}_min')) or int(r.get(f'{m}_n', 0)) < 2
        cells.append('' if hide else _range(r[f'{m}_min'], r[f'{m}_max'], dd, sg))
    return cells if any(cells) else None


def _accuracy_rows(t: pd.DataFrame, blocks: list, *, compact: bool) -> list:
    rows = []
    for fam, prof in blocks:
        g = t[(t['family'] == fam) & (t['profile'] == prof) & (t['common_subset'] > 0)]
        if g.empty:
            continue
        if rows:
            rows.append(r'\midrule')
        for i, (_, r) in enumerate(g.iterrows()):
            platform = r['configuration'].split('/')[0]
            label = PLAT[platform] if compact else cfg(r['configuration'])
            rows.append(' & '.join([f'{FAM[fam]} {PROF[prof]}' if i == 0 else '', label,
                                    f"{int(r['accepted'])}/{int(r['attempted'])}", str(int(r['common_subset']))]
                                   + _metric_cells(r, platform)))
            if not compact:
                ranges = _range_cells(r, platform)
                if ranges:
                    rows.append(' & '.join([''] * 4 + ranges))
    return rows


def tab_national(d: dict) -> None:
    blocks = [('pymclabs', 'media16'), ('pymclabs', 'geo16'), ('google', 'reference'), ('google', 'media16')]
    tabular('tab_national.tex', 'llcc' + METRIC_COLS, _metric_head(r'Data & Platform & Acc. & $n$'),
            _accuracy_rows(d['nat'], blocks, compact=True))


def tab_prac(d: dict) -> None:
    blocks = [(f, p) for p in ('reference', 'media16', 'geo16') for f in FAM]
    tabular('tab_prac_geo.tex', 'llcc' + METRIC_COLS, _metric_head(r'Data & Platform & Acc. & $n$'),
            _accuracy_rows(d['pgeo'], blocks, compact=True))
    tabular('tab_prac_national.tex', 'llcc' + METRIC_COLS, _metric_head(r'Data & Configuration & Acc. & $n$'),
            _accuracy_rows(d['pnat'], blocks, compact=False))


NATIONAL = ['meridian/national', 'pymc/national', 'robyn/national']


def paired_differences(acc: pd.DataFrame) -> pd.DataFrame:
    """a - b per seed on the common accepted subset of the three national configurations (the
    report's rule), for the cells with at least four common seeds. decisions.md D40."""
    from itertools import combinations
    rows = []
    for (fam, prof), sub in acc[acc['configuration'].isin(NATIONAL)].groupby(['family', 'profile'], sort=False):
        seeds = [set(sub.loc[sub['configuration'] == m, 'seed_index']) for m in NATIONAL]
        common = sorted(set.intersection(*seeds)) if all(seeds) else []
        if len(common) < 4:
            continue
        on = sub[sub['seed_index'].isin(common)]
        for a, b in combinations(NATIONAL, 2):
            for metric in ('train_contrib_err_media', 'test_mape'):
                if metric == 'test_mape' and 'meridian/national' in (a, b):      # not compared (decisions.md D19)
                    continue
                xa = on[on['configuration'] == a].set_index('seed_index')[metric]
                xb = on[on['configuration'] == b].set_index('seed_index')[metric]
                diff = (xa - xb).dropna().sort_values()
                rows.append({'family': fam, 'profile': prof, 'a': a, 'b': b, 'metric': metric, 'seeds': len(diff),
                             'median': float(diff.median()), 'differences': diff.tolist(), 'a_lower_in': int((diff < 0).sum())})
    return pd.DataFrame(rows)


def tab_paired(d: dict) -> pd.DataFrame:
    t = paired_differences(d['acc'])
    ref = d['pair'][d['pair']['metric'].isin(['train_contrib_err_media', 'test_mape'])].set_index(['family', 'profile', 'a', 'b', 'metric'])
    order = list(dict.fromkeys(zip(d['pair']['family'], d['pair']['profile'])))      # the blocks in the report's order
    t['block'] = [order.index(k) for k in zip(t['family'], t['profile'])]
    t = t.sort_values(['block'], kind='stable')
    rows, last = [], None
    for _, r in t.iterrows():
        stored = ref.loc[(r['family'], r['profile'], r['a'], r['b'], r['metric'])]
        assert np.isclose(stored['median_a_minus_b'], r['median']) and int(stored['seeds']) == r['seeds'], (r, stored)
        block = (r['family'], r['profile'])
        if last is not None and block != last:
            rows.append(r'\midrule')
        dd = 0 if r['metric'] == 'train_contrib_err_media' else 1
        rows.append(' & '.join([f'{FAM[r["family"]]} {PROF[r["profile"]]}' if block != last else '',
                                f"{PLAT[r['a'].split('/')[0]]} $-$ {PLAT[r['b'].split('/')[0]]}",
                                {'train_contrib_err_media': 'Contrib.\\ err.', 'test_mape': 'Test MAPE'}[r['metric']],
                                signed(r['median'], 1), ', '.join(signed(x, dd) for x in r['differences']),
                                f"{int(r['a_lower_in'])}/{int(r['seeds'])}"]))
        last = block
    tabular('tab_paired.tex', 'lllrlc', [r'Data & $a - b$ & Metric & Median & Difference in each common seed, ascending & $a$ lower'], rows)
    return t


WORKFLOW_PARTS = [('tab_workflow_1.tex', ('reference', 'geo16')), ('tab_workflow_2.tex', ('media16', 'product'))]


def tab_workflow(d: dict) -> None:
    """In two parts, by profile, so that each fits a sideways page in legible type."""
    assert set(d['wf']['profile']) == {p for _, ps in WORKFLOW_PARTS for p in ps}
    base = d['ssbase'].groupby(['family', 'profile'])['spend_vs_truth'].median().to_dict() if len(d['ssbase']) else {}
    for name, profiles in WORKFLOW_PARTS:
        _tab_workflow(d['wf'][d['wf']['profile'].isin(profiles)], name, base)


def _tab_workflow(wf: pd.DataFrame, name: str, base: dict) -> None:
    rows, last = [], None
    mis = [m for m, _, _ in METRICS].index('train_misallocation')

    def baseline(block) -> None:
        """decisions.md D43: what crediting channels in proportion to spend scores, median of the block's ten datasets."""
        if block in base:
            rows.append(' & '.join(['', r'\textit{Spend shares}', '', ''] + [num(base[block], 0) if i == mis else '' for i in range(len(METRICS))]))

    for _, r in wf.iterrows():
        block = (r['family'], r['profile'])
        if last is not None and block != last:
            baseline(last)
            rows.append(r'\midrule')
        lead = [f'{FAM[r["family"]]} {PROF[r["profile"]]}' if block != last else '', PLAT[r['platform']]]
        if pd.isna(r['workflow']):
            rows.append(' & '.join(lead + [rf'\multicolumn{{{2 + len(METRICS)}}}{{l}}{{\textit{{no admitted configuration}}}}']))
        else:
            rows.append(' & '.join(lead + [MODE[r['workflow'].split('/')[1]], f"{int(r['accepted'])}/{int(r['attempted'])}"]
                                   + _metric_cells(r, r['platform'])))
            ranges = _range_cells(r, r['platform'])
            if ranges:
                rows.append(' & '.join([''] * 4 + ranges))
        last = block
    baseline(last)
    tabular(name, 'lllc' + METRIC_COLS, _metric_head(r'Data & Platform & Model & Acc.'), rows)


BRAND = ['meridian/national', 'pymc/national', 'robyn/national', 'meridian/geo', 'pymc/geo']


def spend_share_rows(d: dict) -> pd.DataFrame:
    """decisions.md D43: per generator and brand-level configuration, over the accepted fits with equal
    weight per profile: the distance of the estimated split from the truth and from spend shares, the
    distance of spend shares from the truth on the same datasets, and the fits that beat that baseline."""
    s = d['sssplit']
    s = s[s['verdict'] == 'accepted']
    out = []
    for f in FAM:
        for c in BRAND:
            g = s[(s['family'] == f) & (s['configuration'] == c)]
            if g.empty:
                continue
            stats = {k: (lambda x, k=k: x[k].median()) for k in ('split_vs_truth', 'split_vs_spend', 'spend_vs_truth')}
            out.append({'family': f, 'configuration': c, 'fits': len(g), 'profiles': g['profile'].nunique(), **by_profile(g, stats),
                        'beats': int(g['beats_spend_share'].sum())})
    return pd.DataFrame(out)


def tab_spend_share(d: dict) -> pd.DataFrame:
    t = spend_share_rows(d)
    rows, last = [], None
    for _, r in t.iterrows():
        if last is not None and r['family'] != last:
            rows.append(r'\midrule')
        rows.append(' & '.join([FAM[r['family']] if r['family'] != last else '', cfg(r['configuration']), str(int(r['fits'])),
                                num(r['split_vs_truth'], 1), num(r['split_vs_spend'], 1), num(r['spend_vs_truth'], 1),
                                f"{int(r['beats'])}/{int(r['fits'])}"]))
        last = r['family']
    tabular('tab_spend_share.tex', 'llcrrrc',
            [r' & & & \multicolumn{2}{c}{Estimated split, distance from} & Spend shares, & Fits below',
             r'\cmidrule(lr){4-5}',
             r'Data & Configuration & Fits & the truth & spend shares & distance from the truth & the baseline'], rows)
    return t


def bias_by_config(a: pd.DataFrame) -> pd.DataFrame:
    out = []
    for f in FAM:
        for c in CONFIGS['single'] + CONFIGS['product']:
            g = a[(a['family'] == f) & (a['configuration'] == c)]
            if g.empty:
                continue
            stats = {'bias': lambda x: x['train_media_err_rel'].median(), 'under': lambda x: (x['train_media_err_rel'] < 0).mean() * 100,
                     'coverage': lambda x: x['train_coverage'].median(), 'width': lambda x: x['train_width'].median()}
            out.append({'family': f, 'configuration': c, 'fits': len(g), 'profiles': g['profile'].nunique(), **by_profile(g, stats),
                        **{f'{k}_pooled': fn(g) for k, fn in stats.items()},
                        'bias_by_profile': {p: x['train_media_err_rel'].median() for p, x in g.groupby('profile')}})
    return pd.DataFrame(out)


def tab_bias(d: dict) -> pd.DataFrame:
    t = bias_by_config(d['acc'])
    rows, last = [], None
    for _, r in t.iterrows():
        if last is not None and r['family'] != last:
            rows.append(r'\midrule')
        bp = r['bias_by_profile']
        each = (num(bp['product'], 0, True) if 'product' in bp else
                ' / '.join(num(bp[k], 0, True) if k in bp else '--' for k in ('reference', 'media16', 'geo16')))
        rows.append(' & '.join([FAM[r['family']] if r['family'] != last else '', cfg(r['configuration']), str(int(r['fits'])),
                                num(r['bias'], 0, True), each, num(r['under'], 0), num(r['coverage'], 0), num(r['width'], 0)]))
        last = r['family']
    tabular('tab_bias.tex', 'llcrcrrr', [r' & & & \multicolumn{2}{c}{Media bias} & & &', r'\cmidrule(lr){4-5}',
                                         r'Data & Configuration & Fits & Mean & By profile & Under-stated (\%) & Coverage & Width'], rows)
    return t


def alloc_by(a: pd.DataFrame) -> pd.DataFrame:
    """Allocation outcome per generator and configuration (configurations of one platform are not pooled)."""
    out = []
    for f in FAM:
        for c in CONFIGS['single'] + CONFIGS['product']:
            g = a[(a['family'] == f) & (a['configuration'] == c) & a['alloc_gain_realized_pct'].notna()]
            if g.empty:
                continue
            stats = {'true': lambda x: x['alloc_gain_true_pct'].median(), 'estimated': lambda x: x['alloc_gain_predicted_pct'].median(),
                     'realized': lambda x: x['alloc_gain_realized_pct'].median(), 'regret': lambda x: x['alloc_regret_pct'].median(),
                     'regret_exp': lambda x: x['alloc_exp_regret_pct'].median(), 'worse': lambda x: (x['alloc_gain_realized_pct'] < 0).mean() * 100,
                     # decisions.md D43: the estimated gain against the model's own estimate of the existing plan's media-driven sales
                     'estimated_own': lambda x: (100 * x['alloc_gain_predicted_abs'] / x['alloc_base_model']).median()}
            out.append({'family': f, 'configuration': c, 'fits': len(g), 'profiles': g['profile'].nunique(), **by_profile(g, stats),
                        **{f'{k}_pooled': fn(g) for k, fn in stats.items()}})
    return pd.DataFrame(out)


def tab_alloc(d: dict) -> pd.DataFrame:
    t = alloc_by(d['acc'])
    rows, last = [], None
    for _, r in t.iterrows():
        if last is not None and r['family'] != last:
            rows.append(r'\midrule')
        rows.append(' & '.join([FAM[r['family']] if r['family'] != last else '', cfg(r['configuration']), str(int(r['fits'])), str(int(r['profiles'])),
                                num(r['true'], 1), num(r['estimated'], 1), num(r['realized'], 1, True), num(r['estimated_own'], 1),
                                num(r['regret'], 1), num(r['regret_exp'], 1), num(r['worse'], 0)]))
        last = r['family']
    tabular('tab_alloc.tex', 'llccrrrrrrr',
            [r" & & & & \multicolumn{3}{c}{Gain, \% of the existing plan's revenue} & Estimated, \% of & \multicolumn{2}{c}{Regret, \% of the oracle's} & Worse",
             r'\cmidrule(lr){5-7}\cmidrule(lr){9-10}',
             r"Data & Configuration & Fits & Profiles & Achievable & Estimated & Realized & model's own & Hindsight & Expected & (\% fits)"], rows)
    return t


PLANNED = [('train_roi_rank', 2, True, 'ROI rank corr.'), ('alloc_capture_pct', 0, True, r'Gain captured (\%)'),
           ('alloc_share_dist', 0, False, 'Split distance'), ('train_geo_contrib_err_media', 0, False, 'Contrib.\\ err.'),
           ('train_geo_roi_mdape', 0, False, 'ROI err.'), ('train_geo_coverage', 0, False, 'Cover.'),
           ('test_nrmse', 1, False, 'National NRMSE'), ('test_geo_mape', 1, False, 'Per-geo.\\ MAPE')]      # the last two: decisions.md D43
PLANNED_FORECAST = ('test_nrmse', 'test_geo_mape')


def planned_outcomes(a: pd.DataFrame) -> pd.DataFrame:
    """Outcomes the protocol names that the other tables do not show (decisions.md D40), by generator
    and configuration with equal weight per profile, and the range over the accepted fits."""
    out = []
    for f in FAM:
        for c in CONFIGS['single'] + CONFIGS['product']:
            g = a[(a['family'] == f) & (a['configuration'] == c)]
            if g.empty:
                continue
            row = {'family': f, 'configuration': c, 'fits': len(g), 'profiles': g['profile'].nunique(),
                   'capture_fits': int(g['alloc_capture_pct'].notna().sum())}
            for m, _, _, _ in PLANNED:
                row.update({m: by_profile(g, {m: lambda x, m=m: x[m].median()})[m], f'{m}_min': g[m].min(), f'{m}_max': g[m].max(),
                            f'{m}_n': int(g[m].notna().sum())})
            out.append(row)
    return pd.DataFrame(out)


def tab_planned(d: dict) -> pd.DataFrame:
    t = planned_outcomes(d['acc'])
    rows, last = [], None
    for _, r in t.iterrows():
        if last is not None and r['family'] != last:
            rows.append(r'\midrule')
        mer = r['configuration'].startswith('meridian')      # its held-out forecast is not reported in the body (decisions.md D19)
        hide = lambda m: mer and m in PLANNED_FORECAST
        rows.append(' & '.join([FAM[r['family']] if r['family'] != last else '', cfg(r['configuration']), str(int(r['fits']))]
                               + [MERIDIAN_MAPE if hide(m) else num(r[m], dd, sg) for m, dd, sg, _ in PLANNED]))
        rows.append(' & '.join(['', '', ''] + ['' if r[f'{m}_n'] < 2 or hide(m) else _range(r[f'{m}_min'], r[f'{m}_max'], dd, sg)
                                               for m, dd, sg, _ in PLANNED]))
        last = r['family']
    tabular('tab_planned.tex', 'llc' + 'r' * len(PLANNED),
            [r' & & & & \multicolumn{2}{c}{Allocation} & \multicolumn{3}{c}{Per geography} & \multicolumn{2}{c}{Held-out forecast (\%)}',
             r'\cmidrule(lr){5-6}\cmidrule(lr){7-9}\cmidrule(lr){10-11}',
             'Data & Configuration & Fits & ' + ' & '.join(h for _, _, _, h in PLANNED)], rows)
    return t


# ---------------------------------------------------------------------------------------------- the revision's fits (D38, D39)

def big(x, d: int = 0) -> str:
    return f'{float(x):,.{d}f}'.replace(',', '{,}')


BAYES_CONFIGS = ['meridian/national', 'meridian/geo', 'pymc/national', 'pymc/geo']


def tab_prior_predictive(d: dict) -> pd.DataFrame:
    """Prior total media share of the training window, as a percentage of sales (decisions.md D38)."""
    t, rows, last = d['ppred'], [], None
    for f in FAM:
        for p in ('reference', 'geo16', 'media16'):
            g = t[(t['family'] == f) & (t['profile'] == p)].set_index('configuration')
            assert set(g.index) == set(BAYES_CONFIGS) and g['true_share'].max() - g['true_share'].min() < 1e-6
            cells = [f"{big(g.loc[c, 'prior_share_mean'])} ({big(g.loc[c, 'prior_share_q05'])} to {big(g.loc[c, 'prior_share_q95'])})"
                     for c in BAYES_CONFIGS]
            if last is not None and f != last:
                rows.append(r'\midrule')
            rows.append(' & '.join([FAM[f] if f != last else '', PROF[p], num(g['true_share'].iloc[0], 0)] + cells))
            last = f
    tabular('tab_prior_predictive.tex', 'llr' + 'r' * len(BAYES_CONFIGS),
            [r' & & & \multicolumn{2}{c}{Meridian} & \multicolumn{2}{c}{PyMC-Marketing}', r'\cmidrule(lr){4-5}\cmidrule(lr){6-7}',
             r'Data & Profile & True & National & Geographic & National & Geographic'], rows)
    return t


SEED_METRICS = [('train_contrib_err_kpi', 1), ('train_contrib_err_media', 0), ('train_misallocation', 1)]


def tab_seeds(d: dict) -> pd.DataFrame:
    """Five fitting seeds on three datasets per cell (decisions.md D39): the spread within a dataset
    (the range over the seeds, median of the three datasets) beside the spread between datasets (the
    range of the three five-seed means)."""
    t, rows, last = d['seeds'], [], None
    for _, r in t.iterrows():
        f, _, platform, _ = r['cell'].split('/')
        if last is not None and f != last:
            rows.append(r'\midrule')
        cells = []
        for m, dd in SEED_METRICS:
            cells += [num(r[f'{m}_mean'], dd), num(r[f'{m}_within_median_range'], dd), num(r[f'{m}_between_range'], dd)]
        rows.append(' & '.join([FAM[f] if f != last else '', PLAT[platform], f"{int(r['accepted'])} of {int(r['fits'])}",
                                f"{int(r['datasets_verdicts_differ'])} of {int(r['datasets'])}"] + cells))
        last = f
    tabular('tab_seeds.tex', 'llcc' + 'rrr' * len(SEED_METRICS),
            [r' & & & & \multicolumn{3}{c}{Contrib.\ err.\ (pts of sales)} & \multicolumn{3}{c}{Contrib.\ err.\ (\% of media)} '
             r'& \multicolumn{3}{c}{Misallocation (pts)}', r'\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}',
             'Data & Platform & Accepted & Verdict varied & ' + ' & '.join(['Mean & Seeds & Datasets'] * len(SEED_METRICS))], rows)
    return t


PRIOR_ORDER = ['m40_s20', 'm20_s20', 'm60_s20', 'm40_s10', 'm40_s40']


def tab_prior_sensitivity(d: dict) -> pd.DataFrame:
    """Meridian's national model under five priors on the total media share (decisions.md D38), with the
    number of datasets on which its contribution error is below each other platform's (D41)."""
    t, o, rows, last = d['psens'], d['psorder'], [], None
    if t.empty:
        return t

    def lower(cell: str, s: str, other: str) -> str:
        g = o[(o['cell'] == cell) & (o['setting'] == s) & (o['other'] == other)] if len(o) else o
        return '--' if g.empty or not int(g['datasets'].iloc[0]) else f"{int(g['meridian_lower'].iloc[0])} of {int(g['datasets'].iloc[0])}"

    for cell in t['cell'].drop_duplicates():
        f, p = cell.split('/')[:2]
        for s in PRIOR_ORDER:
            g = t[(t['cell'] == cell) & (t['setting'] == s)]
            if g.empty:
                continue
            r = g.iloc[0]
            if last is not None and cell != last:
                rows.append(r'\midrule')
            diff = '--' if s == PRIOR_ORDER[0] else (f"{num(r['estimated_share_diff_median'], 1, True)} "
                                                     f"{_range(r['estimated_share_diff_min'], r['estimated_share_diff_max'], 1, True)}")
            both = '--' if s == PRIOR_ORDER[0] else ('none' if not int(r['accepted_pairs']) else
                                                     f"{num(r['estimated_share_diff_accepted_median'], 1, True)} ({int(r['accepted_pairs'])})")
            rows.append(' & '.join([f"{FAM[f]} {PROF[p].lower()}" if cell != last else '', num(r['true_share'], 0) if cell != last else '',
                                    f"{100 * r['prior_mean']:.0f}", f"{100 * r['prior_sd']:.0f}",
                                    f"{int(r['accepted'])} of {int(r['completed'])}", num(r['estimated_share_median'], 0), diff, both,
                                    num(r['train_media_err_median'], 1, True), num(r['train_contrib_err_kpi_median'], 1),
                                    num(r['train_contrib_err_media_median'], 0), num(r['train_misallocation_median'], 1),
                                    lower(cell, s, 'pymc/national'), lower(cell, s, 'robyn/national')]))
            last = cell
    tabular('tab_prior_sensitivity.tex', 'lrrrc' + 'r' * 7 + 'cc',
            [r' & & \multicolumn{2}{c}{Prior} & & \multicolumn{3}{c}{Estimated share} & & \multicolumn{2}{c}{Contrib.\ err.} & '
             r'& \multicolumn{2}{c}{Lower error than}',
             r'\cmidrule(lr){3-4}\cmidrule(lr){6-8}\cmidrule(lr){10-11}\cmidrule(lr){13-14}',
             r'Data & True & Mean & SD & Accepted & Median & Change & Both accepted & Bias (pts) & pts of sales & \% of media & Misalloc. '
             r'& PyMC-M. & Robyn'], rows)
    return t


PM_CELLS = [('google/media16/pymc/national', 'GoogleNat', 'Google media16, national'),
            ('pymclabs/media16/pymc/national', 'PymclabsNat', 'PyMC Labs media16, national'),
            ('meta/reference/pymc/national', 'MetaNat', 'Meta reference, national'),
            ('google/reference/pymc/geo', 'GoogleGeo', 'Google reference, geographic')]
PM_SETTINGS = {'default': ('Default', 'Default prior'), 'spend_share': ('Spend', 'Spend-share prior'),
               'shared_shape': ('Shared', 'Shared across geographies'), 'per_cell': ('PerGeo', 'Per geography')}
PM_BASE = ('default', 'shared_shape')


def tab_pymc_sensitivity(d: dict) -> pd.DataFrame:
    """PyMC-Marketing's national model under the documented spend-share prior and its geographic model with
    adstock and saturation per geography, each beside the study's setting (decisions.md D44)."""
    t, rows = d['pmsum'], []
    if t.empty:
        return t
    for i, (cell, _, label) in enumerate(PM_CELLS):
        g = t[t['cell'] == cell]
        assert len(g) == 2 and g['setting'].iloc[0] in PM_BASE, cell
        if i:
            rows.append(r'\midrule')
        for j, (_, r) in enumerate(g.iterrows()):
            base = r['setting'] in PM_BASE
            assert int(r['fits']) == int(r['completed']) == int(r['alloc_fits']) == 10
            diff = '--' if base else (f"{num(r['estimated_share_diff_median'], 1, True)} "
                                      f"{_range(r['estimated_share_diff_min'], r['estimated_share_diff_max'], 1, True)}")
            both = '--' if base else ('none' if not int(r['accepted_pairs']) else
                                      f"{num(r['estimated_share_diff_accepted_median'], 1, True)} ({int(r['accepted_pairs'])})")
            rows.append(' & '.join([label if not j else '', num(r['true_share'], 0) if not j else '', PM_SETTINGS[r['setting']][1],
                                    f"{int(r['accepted'])} of {int(r['completed'])}", num(r['estimated_share_median'], 0), diff, both,
                                    num(r['train_media_err_median'], 1, True), num(r['train_contrib_err_kpi_median'], 1),
                                    num(r['train_contrib_err_media_median'], 0), num(r['train_misallocation_median'], 1),
                                    num(r['alloc_gain_predicted_pct_median'], 1, True), num(r['alloc_gain_realized_pct_median'], 1, True),
                                    f"{round(r['worse_pct'] * r['alloc_fits'] / 100):.0f} of {int(r['alloc_fits'])}",
                                    num(r['bend_median_median'], 2)]))
    tabular('tab_pymc_sensitivity.tex', 'lrlc' + 'r' * 7 + 'rrcr',
            [r' & & & & \multicolumn{3}{c}{Estimated share} & & \multicolumn{2}{c}{Contrib.\ err.} & '
             r'& \multicolumn{3}{c}{Allocation} &',
             r'\cmidrule(lr){5-7}\cmidrule(lr){9-10}\cmidrule(lr){12-14}',
             r'Data and model & True & Setting & Accepted & Median & Change & Both accepted & Bias (pts) & pts of sales & \% of media & Misalloc. '
             r'& Estimated & Realized & Worse & Bend'], rows)
    return t


def numbers_pymc_sensitivity(d: dict) -> dict:
    """Numbers of the sensitivity analysis of PyMC-Marketing's effect prior and geographic pooling (decisions.md D44)."""
    t, f, pp = d['pmsum'], d['pmfits'], d['pmpred']
    n = {}
    if t.empty:
        return n
    for cell, key, _ in PM_CELLS:
        gc = f[f['cell'] == cell]
        n[f'pm{key}True'] = num(t.loc[t['cell'] == cell, 'true_share'].iloc[0], 0)
        for _, r in t[t['cell'] == cell].iterrows():
            k = f"pm{key}{PM_SETTINGS[r['setting']][0]}"
            g = gc[gc['setting'] == r['setting']]
            acc = g[g['verdict'] == 'accepted']
            n[f'{k}Accepted'], n[f'{k}Fits'] = int(r['accepted']), int(r['fits'])
            n[f'{k}Share'], n[f'{k}Bias'] = num(r['estimated_share_median'], 0), num(r['train_media_err_median'], 1)
            n[f'{k}ShareLo'], n[f'{k}ShareHi'] = num(g['estimated_share'].min(), 0), num(g['estimated_share'].max(), 0)
            n[f'{k}ErrSales'], n[f'{k}ErrMedia'] = num(r['train_contrib_err_kpi_median'], 1), num(r['train_contrib_err_media_median'], 0)
            n[f'{k}Misalloc'] = num(r['train_misallocation_median'], 1)
            n[f'{k}Gain'], n[f'{k}Realized'] = num(r['alloc_gain_predicted_pct_median'], 1), num(r['alloc_gain_realized_pct_median'], 1)
            n[f'{k}Own'], n[f'{k}Bend'] = num(r['alloc_gain_predicted_own_pct_median'], 1), num(r['bend_median_median'], 2)
            n[f'{k}Worse'] = int((g['alloc_gain_realized_pct'] < 0).sum())
            n[f'{k}AcceptedWorse'] = int((acc['alloc_gain_realized_pct'] < 0).sum())
            n[f'{k}OverSales'] = int((g['estimated_share'] > 100).sum())
            n[f'{k}Divergent'] = int((g['divergences'] > 0).sum())
            n[f'{k}RhatLo'], n[f'{k}RhatHi'] = num(g['rhat_max'].min(), 2), num(g['rhat_max'].max(), 2)
            if r['setting'] in PM_BASE:
                continue
            n[f'{k}Pairs'], n[f'{k}LowerError'] = int(r['accepted_pairs']), int(r['lower_error'])
            n[f'{k}SharePairs'] = num(r['estimated_share_diff_accepted_median'], 1) if int(r['accepted_pairs']) else '--'
            for m, name, dd in (('estimated_share', 'Share', 1), ('train_contrib_err_kpi', 'ErrSales', 1), ('train_misallocation', 'Misalloc', 1)):
                n[f'{k}{name}Diff'] = num(abs(r[f'{m}_diff_median']), dd)
                n[f'{k}{name}DiffLo'], n[f'{k}{name}DiffHi'] = num(r[f'{m}_diff_min'], dd), num(r[f'{m}_diff_max'], dd)
            base = gc[gc['setting'].isin(PM_BASE)].set_index('dataset')
            alt = g.set_index('dataset')
            n[f'{k}ShareUp'] = int((alt['estimated_share'] > base['estimated_share'].reindex(alt.index)).sum())
            n[f'{k}MisallocLower'] = int((alt['train_misallocation'] < base['train_misallocation'].reindex(alt.index)).sum())
            n[f'{k}NewlyAccepted'] = int(((alt['verdict'] == 'accepted') & (base['verdict'].reindex(alt.index) != 'accepted')).sum())
            n[f'{k}NewlyRejected'] = int(((alt['verdict'] != 'accepted') & (base['verdict'].reindex(alt.index) == 'accepted')).sum())
    # the prior draws: the total media effect as a multiple of sales
    for s, name in (('default', 'Default'), ('spend_share', 'Spend')):
        g = pp[pp['setting'] == s]
        assert len(g) == 3
        n[f'pmPrior{name}Lo'], n[f'pmPrior{name}Hi'] = num(g['prior_share_mean'].min() / 100, 0), num(g['prior_share_mean'].max() / 100, 0)
    ratio = (pp[pp['setting'] == 'spend_share'].set_index('cell')['prior_share_mean']
             / pp[pp['setting'] == 'default'].set_index('cell')['prior_share_mean'])
    assert ratio.between(0.45, 0.55).all()      # the text: about half
    # the one PyMC Labs fit that failed badly under the alternative prior
    g = f[(f['cell'] == 'pymclabs/media16/pymc/national') & (f['setting'] == 'spend_share')]
    bad = g[g['divergences'] > 100]
    assert len(bad) == 1
    n['pmPymclabsBadDiv'], n['pmPymclabsBadRhat'], n['pmPymclabsBadShare'] = int(bad['divergences'].iloc[0]), num(bad['rhat_max'].iloc[0], 2), \
        num(bad['estimated_share'].iloc[0], 0)
    rest = g[g['divergences'] <= 100].set_index('dataset')
    base = f[(f['cell'] == 'pymclabs/media16/pymc/national') & (f['setting'] == 'default')].set_index('dataset')
    n['pmPymclabsRestShareMove'] = num((rest['estimated_share'] - base['estimated_share'].reindex(rest.index)).abs().max(), 1)
    n['pmPymclabsRestMisallocMove'] = num((rest['train_misallocation'] - base['train_misallocation'].reindex(rest.index)).abs().max(), 1)
    # the spend-share baseline of the same datasets (the attribution results), to set beside the misallocation
    sb = d['ssbase'].groupby(['family', 'profile'])['spend_vs_truth'].median()
    n['pmMetaSpendBaseline'], n['pmGoogleRefSpendBaseline'] = num(sb[('meta', 'reference')], 1), num(sb[('google', 'reference')], 1)
    n['pmGoogleMediaSpendBaseline'] = num(sb[('google', 'media16')], 1)
    # the geographic variant: what failed
    g = f[(f['cell'] == 'google/reference/pymc/geo') & (f['setting'] == 'per_cell')]
    rej = g[g['verdict'] != 'accepted']
    n['pmGeoRejected'], n['pmGeoRejectedDiv'] = len(rej), int((rej['divergences'] > 0).sum())
    n['pmGeoRhatMax'], n['pmGeoEssMin'] = num(g['rhat_max'].max(), 3), big(min(g['ess_bulk_min'].min(), g['ess_tail_min'].min()))
    n['pmGeoRuntime'] = num(g['runtime_min'].median(), 1)
    n['pmGeoRuntimeBase'] = num(f[(f['cell'] == 'google/reference/pymc/geo') & (f['setting'] == 'shared_shape')]['runtime_min'].median(), 1)
    n['pmFits'] = int(f['setting'].isin(['spend_share', 'per_cell']).sum()) + 7      # the variants and the seven new default-prior fits on Meta data
    assert n['pmFits'] == 47
    # Monte Carlo standard error of the estimated total media effect, in points of sales (stored by every new fit). The text sets
    # it beside changes in the estimated share, which is that total; the error summed over the channels (the measure of the Monte Carlo error analysis,
    # mcse_channels_pts_sales) bounds the error of the contribution error instead (decisions.md D46).
    gs = f[(f['cell'] == 'google/media16/pymc/national') & (f['setting'] == 'spend_share')].set_index('dataset')
    g = gs['mcse_total_pts_sales']
    assert g.notna().all()
    n['pmGoogleNatMcseLo'], n['pmGoogleNatMcseHi'] = num(g.min(), 1), num(g.max(), 1)
    change = gs['estimated_share'] - f[(f['cell'] == 'google/media16/pymc/national') & (f['setting'] == 'default')].set_index('dataset')['estimated_share']
    assert len(change) == 10 and change.notna().all() and (change != 0).all()
    n['pmGoogleNatSpendShareDown'] = int((change < 0).sum())
    geo = f[(f['cell'] == 'google/reference/pymc/geo') & (f['setting'] == 'per_cell')]
    assert geo['mcse_total_pts_sales'].notna().all()
    n['pmGeoMcseMedian'], n['pmGeoMcseMax'] = num(geo['mcse_total_pts_sales'].median(), 1), num(geo['mcse_total_pts_sales'].max(), 1)
    n['pmGoogleGeoPerGeoBiasLo'], n['pmGoogleGeoPerGeoBiasHi'] = num(geo['train_media_err'].min(), 1, True), num(geo['train_media_err'].max(), 1, True)
    per = d['ssbase'].groupby('dataset')['spend_vs_truth'].median()
    for s, name in (('shared_shape', 'Shared'), ('per_cell', 'PerGeo')):
        x = f[(f['cell'] == 'google/reference/pymc/geo') & (f['setting'] == s)].set_index('dataset')['train_misallocation']
        n[f'pmGoogleGeo{name}BelowSpend'] = int((x < per.reindex(x.index)).sum())
    # the seed spread of the Meta cell under the default prior (the fitting-seed analysis), to set beside the differences
    sd = d['seeds'].set_index('cell').loc['meta/reference/pymc/national']
    n['pmMetaSeedRange'], n['pmMetaSeedMisalloc'] = num(sd['train_contrib_err_kpi_within_median_range'], 0), num(sd['train_misallocation_within_median_range'], 0)
    # the one rejected PyMC-Marketing evaluation fit whose totals' diagnostics now exist: the verification refit reproduced it exactly
    vp = RES / 'revision' / 'pymc_verify' / 'oss_laptop_v1' / 'fits' / 'eval' / 'google' / 'media16' / 'pymc__national__repair' / 'google-media16-e01.json'
    if vp.exists():
        v = json.loads(vp.read_text())['engine']['diagnostics']
        ct = v['per_variable']['contribution_train']
        assert v['divergences'] > 0 and ct['rhat_max'] <= 1.01 and min(ct['ess_bulk_min'], ct['ess_tail_min']) >= 400
        n['pmVerifyRhat'], n['pmVerifyEss'] = num(ct['rhat_max'], 3), big(min(ct['ess_bulk_min'], ct['ess_tail_min']))
    # what the prose states without a macro
    assert n['pmGoogleGeoPerGeoShareUp'] == 10 and n['pmMetaNatSpendShareUp'] == 0 and n['pmMetaNatSpendLowerError'] == 10
    assert n['pmMetaNatDefaultAccepted'] == 0 and n['pmMetaNatSpendAccepted'] == 0
    assert n['pmGoogleNatDefaultWorse'] == n['pmGoogleNatSpendWorse'] and n['pmGoogleGeoSharedWorse'] == 10
    assert len(rest) == 9 and n['pmGoogleGeoSharedDivergent'] == 0
    pl = f[(f['cell'] == 'pymclabs/media16/pymc/national') & (f['setting'] == 'default')].set_index('dataset')
    assert pl.loc[bad['dataset'].iloc[0], 'verdict'] != 'accepted'      # "whose frozen fit was already rejected"
    return n


MC_GROUPS = [('meridian', 'Meridian'), ('pymc', 'PyMC-Marketing')]


def mc_error_rows(d: dict) -> pd.DataFrame:
    """Monte Carlo standard error of the scored channel totals, summed over channels (decisions.md D40):
    exact for the revision's accepted fits, approximate for the accepted fits of the frozen evaluation."""
    out = []
    ex, ap = d['mcexact'], d['mcapprox']
    for kind, t, pm, ps in (('exact', ex[ex['verdict'] == 'accepted'] if len(ex) else ex, 'exact_pct_media', 'exact_pts_sales'),
                            ('approx', ap, 'approx_pct_media', 'approx_pts_sales')):
        for platform, _ in MC_GROUPS:
            g = t[t['platform'] == platform] if len(t) else t
            if len(g):
                out.append({'kind': kind, 'platform': platform, 'fits': len(g), 'sales_median': g[ps].median(), 'sales_max': g[ps].max(),
                            'media_median': g[pm].median(), 'media_max': g[pm].max()})
    return pd.DataFrame(out)


def tab_mc_error(d: dict) -> pd.DataFrame:
    t, rows, last = mc_error_rows(d), [], None
    label = {'exact': 'Computed from the draws (revision fits)', 'approx': 'Approximated (frozen evaluation)'}
    for _, r in t.iterrows():
        if last is not None and r['kind'] != last:
            rows.append(r'\midrule')
        rows.append(' & '.join([label[r['kind']] if r['kind'] != last else '', PLAT[r['platform']], str(int(r['fits'])),
                                num(r['sales_median'], 2), num(r['sales_max'], 2), num(r['media_median'], 1), num(r['media_max'], 1)]))
        last = r['kind']
    tabular('tab_mc_error.tex', 'llcrrrr',
            [r' & & & \multicolumn{2}{c}{Points of sales} & \multicolumn{2}{c}{\% of media effect}', r'\cmidrule(lr){4-5}\cmidrule(lr){6-7}',
             'Source & Platform & Accepted fits & Median & Max & Median & Max'], rows)
    return t


def pooling_comparison(d: dict) -> pd.DataFrame:
    """The tables of media bias and uncertainty, of budget allocation and of the S5 bounds as first reported (accepted fits pooled across profiles) against equal weight per
    profile (decisions.md D40): every cell of the three tables, written to generated/pooling_comparison.csv."""
    rows = []
    for table, t, stats in (('bias', bias_by_config(d['acc']), ('bias', 'under', 'coverage', 'width')),
                            ('alloc', alloc_by(d['acc']), ('true', 'estimated', 'realized', 'regret', 'regret_exp', 'worse'))):
        for _, r in t.iterrows():
            rows += [{'table': table, 'family': r['family'], 'row': r['configuration'], 'fits': r['fits'], 'profiles': r['profiles'],
                      'statistic': k, 'pooled': r[f'{k}_pooled'], 'equal_weight': r[k]} for k in stats]
    if 's5b_pooled' in d:
        m = d['s5b_pooled'].merge(d['s5b'], on=['family', 'lo', 'hi'], suffixes=('_pooled', ''))
        for _, r in m.iterrows():
            rows += [{'table': 's5_bounds', 'family': r['family'], 'row': f"{r['lo']:.1f} to {r['hi']:.1f}", 'fits': r['fits'], 'profiles': r['profiles'],
                      'statistic': k, 'pooled': r[f'{k}_pooled'], 'equal_weight': r[k]} for k in S5_STATS]
    c = pd.DataFrame(rows)
    c['change'] = c['equal_weight'] - c['pooled']
    c.to_csv(OUT / 'pooling_comparison.csv', index=False)
    return c


def meta_table(d: dict) -> pd.DataFrame:
    pf = d['pf'][d['pf']['family'] == 'meta']
    cols = [('robyn/national', 'strict'), ('pymc/geo', 'strict'), ('meridian/national', 'practitioner'), ('meridian/geo', 'practitioner')]
    out = {}
    for c, std in cols:
        for prof in ('reference', 'media16', 'geo16'):
            g = pf[(pf['configuration'] == c) & (pf['profile'] == prof)]
            g = g[g['strict_accepted']] if std == 'strict' else g[g['verdict'] == 'accepted']
            out[(c, prof)] = {'n': len(g), **{m: g[m].median() if len(g) else np.nan for m, _, _ in METRICS},
                              **{f'{m}_{k}': getattr(g[m], k)() if g[m].notna().sum() > 1 else np.nan for m, _, _ in METRICS for k in ('min', 'max')}}
    return pd.DataFrame(out).T


def tab_meta(d: dict) -> None:
    t = meta_table(d)
    cols = ['robyn/national', 'pymc/geo', 'meridian/national', 'meridian/geo']
    names = {'train_contrib_err_media': r'Contribution error, \% of media', 'train_contrib_err_kpi': 'Contribution error, points of sales',
             'train_media_err_rel': r'Media bias, \% of media', 'train_media_err': 'Media bias, points of sales',
             'train_misallocation': 'Misallocation, points', 'train_roi_mdape': 'ROI error',
             'alloc_regret_pct': 'Allocation regret', 'test_mape': 'Test MAPE', 'n': 'Accepted fits'}
    rows = []
    for m, dd, sg in [('train_contrib_err_media', 0, False), ('train_contrib_err_kpi', 1, False), ('train_media_err_rel', 0, True),
                      ('train_media_err', 1, True), ('train_misallocation', 0, False), ('train_roi_mdape', 0, False),
                      ('alloc_regret_pct', 1, False), ('test_mape', 1, False), ('n', 0, False)]:
        cells, ranges = [], []
        for c in cols:
            if m == 'test_mape' and c.startswith('meridian'):
                cells.append(MERIDIAN_MAPE)
                ranges.append('')
                continue
            v = [t.loc[(c, p), m] for p in ('reference', 'media16', 'geo16')]
            cells.append(' / '.join('--' if (pd.isna(x) or (m == 'n' and x == 0)) else (str(int(x)) if m == 'n' else num(x, dd, sg)) for x in v))
            lohi = [] if m == 'n' else [(t.loc[(c, p), f'{m}_min'], t.loc[(c, p), f'{m}_max']) for p in ('reference', 'media16', 'geo16')]
            ranges.append(r'{\scriptsize ' + ' / '.join('--' if pd.isna(lo) else f'[{num(lo, dd, sg)}, {num(hi, dd, sg)}]' for lo, hi in lohi) + '}'
                          if any(not pd.isna(lo) for lo, _ in lohi) else '')
        rows.append(' & '.join([names[m]] + cells))
        if any(ranges):
            rows.append(' & '.join([''] + ranges))
    tabular('tab_meta.tex', 'lcccc', [r' & Robyn national & PyMC-Marketing geo & Meridian national$^\ast$ & Meridian geo$^\ast$'], rows)


def tab_s1(d: dict) -> None:
    s = d['s1'][d['s1']['stage'] == 'eval']
    rows = []
    for c, g in s.groupby('cell', sort=False):
        fam, prof, plat, mode = c.split('/')
        rows.append(' & '.join([f'{FAM[fam]} {PROF[prof]}', cfg(f'{plat}/{mode}'), str(len(g)),
                                str(int((g['verdict_frozen_policy'] == 'accepted').sum())), str(int((g['verdict_harmonized'] == 'accepted').sum()))]))
    tabular('tab_s1.tex', 'llccc', [r'Data & Configuration & Fits & Accepted (strict) & Accepted (harmonized)'], rows)


def tab_s2(d: dict) -> None:
    _tab_paired(d['s2'], 's2')


def tab_s3(d: dict) -> None:
    _tab_paired(d['s3'], 's3')


def _tab_paired(s: pd.DataFrame, name: str) -> None:
    """A Meridian refit analysis paired by seed with the frozen fits (S2, S3): one row per cell."""
    rows = []
    for _, r in s.iterrows():
        fam, prof, plat, mode = r['cell'].split('/')
        rows.append(' & '.join([f'{FAM[fam]} {PROF[prof]}', MODE[mode], f"{int(r['accepted_frozen'])} / {int(r[f'accepted_{name}'])}",
                                str(int(r['paired_seeds'])), num(r['train_contrib_err_media_frozen_median'], 1),
                                num(r['train_contrib_err_media_diff_median'], 1, True), num(r['train_media_err_rel_diff_median'], 1, True),
                                num(r['test_mape_diff_median'], 2, True), num(r['alloc_regret_pct_diff_median'], 2, True)]))
    tabular(f'tab_{name}.tex', 'llcc' + 'r' * 5,
            [r'Data & Meridian & Accepted & Paired & Contrib.\ err. & $\Delta$ contrib. & $\Delta$ bias & $\Delta$ MAPE & $\Delta$ regret'], rows)


def robyn_convergence(s4_fits: pd.DataFrame) -> dict:
    """Robyn's own convergence messages, per objective, for the S4 datasets: in the frozen fits and in
    the S4 refits (both trees' fit records)."""
    pat = re.compile(r'(NRMSE|DECOMP\.RSSD) (NOT )?converged')
    out = {}
    for tree, root in (('Frozen', RES / 'fits'), ('SFour', SEN / 's4' / 'oss_laptop_v1' / 'fits')):
        conv = {'NRMSE': 0, 'DECOMP.RSSD': 0}
        for _, r in s4_fits.iterrows():
            f = root / 'eval' / r['family'] / r['profile'] / r['configuration'].replace('/', '__') / f"{r['dataset']}.json"
            models = ((json.loads(f.read_text()).get('engine') or {}).get('diagnostics') or {}).get('models') or {}
            msgs = [m for d in models.values() for m in (d.get('convergence_messages') or [])]
            for obj in conv:
                if all(g.group(2) is None for g in pat.finditer(' '.join(msgs)) if g.group(1) == obj) and any(g.group(1) == obj for g in pat.finditer(' '.join(msgs))):
                    conv[obj] += 1
        out[f'sFourNrmseConv{tree}'] = conv['NRMSE']
        out[f'sFourRssdConv{tree}'] = conv['DECOMP.RSSD']
    return out


def tab_s4(d: dict) -> None:
    """S4: Robyn refits with 10,000 iterations per trial, paired by seed with the frozen fits; with Robyn's
    own convergence flag counts."""
    s = d['s4']
    if not len(s):
        return
    rows = []
    for _, r in s.iterrows():
        fam, prof, plat, mode = r['cell'].split('/')
        rows.append(' & '.join([f'{FAM[fam]} {PROF[prof]}', f"{int(r['fits'])}", f"{int(r['accepted_frozen'])} / {int(r['accepted_s4'])}",
                                f"{int(r['not_converged_frozen'])} / {int(r['not_converged_s4'])}", str(int(r['paired_seeds'])),
                                num(r['train_contrib_err_media_frozen_median'], 1), num(r['train_contrib_err_media_diff_median'], 1, True),
                                num(r['train_media_err_rel_diff_median'], 1, True), num(r['test_mape_diff_median'], 2, True),
                                num(r['alloc_regret_pct_diff_median'], 2, True)]))
    tabular('tab_s4.tex', 'lcccc' + 'r' * 5,
            [r'Data & Fits & Accepted & Not conv. & Paired & Contrib.\ err. & $\Delta$ contrib. & $\Delta$ bias & $\Delta$ MAPE & $\Delta$ regret'], rows)


# ---------------------------------------------------------------------------------------------- S7 (decisions.md D49)
# The spread across Robyn's cluster representatives, from the released summaries of
# scripts/robyn_representatives_check.py (sensitivity/s7_robyn_representatives*.csv) and S7's own ledger.
# The S7 script is not changed for the paper: its fingerprint is in the fit records of the run.

def s7_generators(d: dict) -> pd.DataFrame:
    """S7, per generator: the medians over its refits of the selected representative's value and of the
    lowest and the highest value among a refit's representatives, taken separately for each outcome; the
    refits in which some representative beat the selected one, beside the number expected under a
    uniform random choice within each refit; and the achievable gain of the same datasets in the frozen
    scorecard."""
    f = d['s7fits']
    rows = []
    for fam in FAM:
        g = f[f['family'] == fam]
        frozen = d['ev'][(d['ev']['cell'] == f'{fam}/reference/robyn/national') & (d['ev']['settings_variant'] == 'base')
                         & d['ev']['dataset'].isin(g['dataset'])]
        assert len(frozen) == len(g)
        row = {'family': fam, 'refits': len(g), 'reps': int(g['n'].sum()), 'achievable': frozen['alloc_gain_true_pct'].median(),
               'estimated': g['alloc_gain_predicted_pct_selected'].median()}
        for m, k in (('train_contrib_err_media', 'contrib'), ('train_misallocation', 'mis'), ('alloc_gain_realized_pct', 'gain')):
            row.update({f'{k}_sel': g[f'{m}_selected'].median(), f'{k}_lo': g[f'{m}_min'].median(), f'{k}_hi': g[f'{m}_max'].median()})
        for short in ('contrib_err', 'realized_gain'):
            row[f'better_{short}'] = int(g[f'some_better_{short}'].astype(bool).sum())
            row[f'chance_{short}'] = float(g[f'some_better_{short}_chance'].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def tab_s7(d: dict) -> None:
    """S7: the spread across Robyn's cluster representatives, one row per generator."""
    if not len(d['s7fits']):
        return

    def spread(r, k, sign=False):
        return f"{num(r[f'{k}_sel'], 1, sign)} ({num(r[f'{k}_lo'], 1, sign)} to {num(r[f'{k}_hi'], 1, sign)})"
    rows = []
    for _, r in s7_generators(d).iterrows():
        rows.append(' & '.join([FAM[r['family']], str(int(r['reps'])), spread(r, 'contrib'),
                                f"{int(r['better_contrib_err'])} ({num(r['chance_contrib_err'], 1)})", spread(r, 'mis'),
                                num(r['achievable'], 1), num(r['estimated'], 1), spread(r, 'gain', True),
                                f"{int(r['better_realized_gain'])} ({num(r['chance_realized_gain'], 1)})"]))
    tabular('tab_s7.tex', 'lc' + 'c' * 7,
            [r" & & Contribution & Another & Misallocation, & \multicolumn{3}{c}{Gain, \% of the existing plan's revenue} & Another",
             r'\cmidrule(lr){6-8}',
             r'Data & Reps & error, \% & lower & points & Achievable & Estimated & Realized & higher'], rows)


def s7_hours() -> float:
    """S7's machine-hours: every engine run in its own ledger, the development run included."""
    ledger = [json.loads(line) for line in (SEN / 's7' / 'ledger.jsonl').read_text().splitlines() if line.strip()]
    return sum(e['seconds'] for e in ledger) / 3600.0


def numbers_s7(d: dict) -> dict:
    """Numbers of S7 that the text quotes, with the statements the text makes in words checked here."""
    n = {}
    f, reps = d['s7fits'], d['s7reps']
    # the text: every refit reproduced the frozen selected model exactly; each representative passed the checks and was scored
    assert (f['status'] == 'ok').all() and (f['reproduction'] == 'bitwise').all() and f['metrics_reproduced'].astype(bool).all()
    assert (f['failed_rebuilds'] == 0).all() and (reps['status'] == 'ok').all() and (reps['verdict'] == 'accepted').all() and (reps['alloc_status'] == 'ok').all()
    gen = s7_generators(d).set_index('family')
    assert (gen['refits'] == 10).all()                       # the text: 'of the 10 refits', 'the ten Meta refits'
    n['sSevenFits'], n['sSevenReps'] = len(f), len(reps)
    assert n['sSevenReps'] == int(gen['reps'].sum())
    n['sSevenBestContribLo'], n['sSevenBestContribHi'] = num(gen['contrib_lo'].min(), 1), num(gen['contrib_lo'].max(), 1)
    n['sSevenSelContribLo'], n['sSevenSelContribHi'] = num(gen['contrib_sel'].min(), 1), num(gen['contrib_sel'].max(), 1)
    g = reps[reps['family'] == 'google']
    assert (g['alloc_gain_realized_pct'] < g['alloc_gain_predicted_pct']).all()      # the text: all of them realized less than the model estimated
    n['sSevenGoogleReps'], n['sSevenGoogleWorse'] = len(g), int((g['alloc_gain_realized_pct'] < 0).sum())
    n['sSevenMetaGainSel'], n['sSevenMetaGainWorst'], n['sSevenMetaGainBest'] = (num(gen.loc['meta', k], 1) for k in ('gain_sel', 'gain_lo', 'gain_hi'))
    m = reps[reps['family'] == 'meta']
    over = m[m['train_media_err_rel'].abs() >= 100]          # an estimate of zero is at least as close to the total
    assert (over['train_media_err_rel'] > 0).all()           # the text: they over-stated the total
    n['sSevenMetaReps'], n['sSevenMetaOver'] = len(m), len(over)
    n['sSevenMetaOverLo'], n['sSevenMetaOverHi'] = num(over['train_media_err_rel'].min(), 0), num(over['train_media_err_rel'].max(), 0)
    n['sSevenMetaSelCloser'] = int((m[m['selected'].astype(bool)]['train_media_err_rel'].abs() < 100).sum())
    # zero response curves: the refits in which every representative has at least one
    zero_all, gm = f['zero_curves_min'] > 0, f['family'].isin(['google', 'meta'])
    n['sSevenZeroAllGoogle'] = int((zero_all & (f['family'] == 'google')).sum())
    n['sSevenZeroAllMeta'] = int((zero_all & (f['family'] == 'meta')).sum())
    n['sSevenZeroAll'], n['sSevenZeroFits'] = int((zero_all & gm).sum()), int(gm.sum())
    other = f[gm & ~zero_all]
    assert len(other) == 4 and (other['zero_curves_selected'] > 0).all()      # the text: in the other four a representative without one existed and was not selected
    # representatives with the same plan have the same realized gain
    n['sSevenEqualPlanFits'] = int((f['rank_realized_gain_distinct'] < f['rank_realized_gain_n']).sum())
    assert (f['rank_contrib_err_distinct'] == f['rank_contrib_err_n']).all()
    assert (reps.groupby('dataset')['alloc_gain_realized_pct'].agg(lambda v: int((v == v.max()).sum())) == 1).all()   # the text: never for a fit's best plan
    ledger = [json.loads(line) for line in (SEN / 's7' / 'ledger.jsonl').read_text().splitlines() if line.strip()]
    assert sum(e['kind'] == 's7' for e in ledger) == len(f)                    # the text: none ran twice
    n['sSevenHours'] = num(s7_hours(), 2)
    return n


# ---------------------------------------------------------------------------------------------- S8 (decisions.md D50)
# The rerun of every Meridian cell the paper reports with the settings suggested in the pre-publication
# review, from the summaries of `python -m osstudy s8 summarize` (sensitivity/s8_*.csv) and S8's own ledgers.
# Every per-cell figure is over the datasets whose fits met the R-hat below 1.2 standard in both runs, the
# rule of the abstract's statement on Meta data: ten per cell, nine in one.

S8_SUBSET = 'accepted in both, practitioner rule'
S8_CAP_H = 105                     # the cap on S8's machine time, fixed before the run (D50)
S8_FAMILIES = ('pymclabs', 'google', 'meta')
S8_PROFILES = ('reference', 'media16', 'geo16', 'product')
S8_MODES = ('national', 'per_product', 'geo', 'per_product_geo')
S8_METRICS = {'contrib': 'train_contrib_err_media', 'bias': 'train_media_err_rel', 'mis': 'train_misallocation',
              'share': 'media_share_est', 'gain': 'alloc_gain_realized_pct'}


def s8_cells(d: dict) -> pd.DataFrame:
    """S8, one row per cell: the counts of accepted fits under each rule in both runs, and each run's median
    of every metric over the datasets of S8_SUBSET, with the median of the within-dataset changes."""
    q = d['s8paired']
    q = q[q['subset'] == S8_SUBSET].copy()
    parts = q['cell'].str.split('/', expand=True)
    q['family'], q['profile'], q['mode'] = parts[0], parts[1], parts[3]
    q['national'] = q['mode'].isin(['national', 'per_product'])        # one series per product: no geographies
    for col, order in (('family', S8_FAMILIES), ('profile', S8_PROFILES), ('mode', S8_MODES)):
        q[col + '_rank'] = q[col].map({v: i for i, v in enumerate(order)})
    return q.sort_values(['family_rank', 'profile_rank', 'mode_rank']).reset_index(drop=True)


def tab_s8(d: dict) -> None:
    """S8: every refitted Meridian cell beside its stored fits."""
    if not len(d['s8paired']):
        return
    rows, last = [], None
    for _, r in s8_cells(d).iterrows():
        if last is not None and r['family'] != last:
            rows.append(r'\addlinespace')
        last = r['family']
        mark = ('' if r['stored_in'] == 'frozen' else r'\textsuperscript{p}') + ('' if int(r['n']) == 10 else r'\textsuperscript{n}')
        cells = [f"{FAM[r['family']]} {PROF[r['profile']]}", MODE[r['mode']] + mark,
                 f"{int(r['stored_accepted_frozen'])} / {int(r['s8_accepted_frozen'])}",
                 f"{int(r['stored_accepted_suggested'])} / {int(r['s8_accepted_suggested'])}"]
        for k, sign in (('contrib', False), ('bias', True), ('mis', False)):
            cells += [num(r[f'{S8_METRICS[k]}_stored'], 1, sign), num(r[f'{S8_METRICS[k]}_s8'], 1, sign)]
        cells += [num(r['media_share_true_s8'], 1), num(r['alloc_gain_true_pct_s8'], 1),
                  num(r['alloc_gain_realized_pct_stored'], 1, True), num(r['alloc_gain_realized_pct_s8'], 1, True)]
        rows.append(' & '.join(cells))
    tabular('tab_s8.tex', 'll' + 'c' * 2 + 'r' * 10,
            [r" & & \multicolumn{2}{c}{Accepted, study / S8} & \multicolumn{2}{c}{Contribution} & \multicolumn{2}{c}{Media} & \multicolumn{2}{c}{Misallocation,} & True & \multicolumn{3}{c}{Gain, \% of the existing}",
             r" & & \multicolumn{2}{c}{of 10 fits} & \multicolumn{2}{c}{error, \%} & \multicolumn{2}{c}{bias, \%} & \multicolumn{2}{c}{points} & media & \multicolumn{3}{c}{plan's media revenue}",
             r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}\cmidrule(lr){12-14}',
             r"Data & Meridian & Strict & Team's rule & Study & S8 & Study & S8 & Study & S8 & share, \% & Achievable & Study & S8"], rows)


S8_TREES = ('dev', 'check_route_frozen', 'check_route_suggested', 'check_end_to_end', 'eval')      # each has a ledger of its own (D50)


def _s8_jsonl(tree: str, name: str) -> list:
    """The lines of one of S8's ledgers or attempt manifests. A missing file is an error: an absent ledger
    must not count as no machine time."""
    path = SEN / 's8' / tree / 'oss_laptop_v1' / name
    if not path.exists():
        raise FileNotFoundError(f'S8: {path} is missing; the hours and the attempts cannot be stated without it')
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def s8_hours() -> float:
    """S8's machine-hours: every engine run in its five ledgers, the development attempts and the checks included."""
    found = {p.parent.parent.name for p in (SEN / 's8').glob('*/oss_laptop_v1/ledger.jsonl')}
    assert found == set(S8_TREES), f'S8 ledgers: expected {sorted(S8_TREES)}, found {sorted(found)}'
    return sum(e['seconds'] for tree in S8_TREES for e in _s8_jsonl(tree, 'ledger.jsonl')) / 3600.0


def s8_attempts(f: pd.DataFrame) -> None:
    """The text: all the fits ran once. Checked on the evaluation's attempt manifest and ledger themselves: one
    attempt and one ledger line for each of the fits, every attempt completed and stored, and the attempts are
    those of the summary."""
    attempts, ledger = _s8_jsonl('eval', 'attempts.jsonl'), _s8_jsonl('eval', 'ledger.jsonl')
    assert len(attempts) == len(ledger) == len(f) == 210
    keys = [(a['cell'], a['dataset']) for a in attempts]
    assert len(set(keys)) == len(keys) and set(keys) == set(zip(f['cell'], f['dataset']))        # one attempt per fit, none twice
    assert all(a['status'] == 'ok' and a['stored'] for a in attempts)
    assert {a['attempt_id'] for a in attempts} == set(f['s8_attempt_id']) == {e['attempt_id'] for e in ledger}


def numbers_s8(d: dict) -> dict:
    """Numbers of S8 that the text quotes, with the statements the text makes in words checked here."""
    n = {}
    f, c, a = d['s8fits'], s8_cells(d), d['s8abs']
    # the text: every fit ran once and completed, with its allocation step, on the stored fit's knots
    assert len(f) == 210 and f['s8_attempt_id'].is_unique and (f['s8_status'] == 'ok').all() and (f['s8_alloc_status'] == 'ok').all()
    s8_attempts(f)
    assert f['knots_equal'].astype(bool).all() and (f['stored_status'] == 'ok').all() and (f['stored_alloc_status'] == 'ok').all()
    n['sEightFits'] = len(f)
    assert f['cell'].nunique() == len(c) == 21 and (f.groupby('cell').size() == 10).all()
    n['sEightHours'], n['sEightCap'] = num(s8_hours(), 1), S8_CAP_H
    assert s8_hours() < S8_CAP_H
    # acceptance under each rule, stored fits and refits
    for rule, key in (('frozen', 'Strict'), ('suggested', 'Suggested'), ('practitioner', 'Prac')):
        stored, rerun = int((f[f'stored_verdict_{rule}'] == 'accepted').sum()), int((f[f's8_verdict_{rule}'] == 'accepted').sum())
        n[f'sEight{key}Stored'] = stored
        if rule != 'practitioner':
            n[f'sEight{key}Rerun'] = rerun
            assert rerun > stored                           # the overview table: more fits met the strict standard
    assert n['sEightStrictStored'] < n['sEightSuggestedStored'] < n['sEightPracStored']      # the text: a rule between the two standards
    nine = c[c['n'] != 10]
    assert list(nine['cell']) == ['meta/media16/meridian/geo'] and int(nine['n'].iloc[0]) == 9      # the table's caption and its mark
    # the abstract's statement on Meta data: the five medians as multiples of the true total
    for run, key in (('s8', ''), ('stored', 'Stored')):
        g = a[(a['statement'] == 'A') & (a['run'] == run)]
        assert len(g) == 5 and not g['too_few'].astype(bool).any() and (g['rule'] == 'practitioner').all()
        assert set(g['n']) <= {9, 10}                        # each of these medians is over 9 or 10 datasets, under the R-hat below 1.2 rule (the national profiles: 10, below); the abstract names the rule (D70; not between D59 and D70)
        n[f'sEightMetaTimes{key}Lo'], n[f'sEightMetaTimes{key}Hi'] = num(g['times_truth'].min(), 1), num(g['times_truth'].max(), 1)
        table = c.set_index('cell').loc[list(g['cell']), f"{S8_METRICS['bias']}_{run}"]
        assert np.allclose(table.to_numpy(), g['media_bias_median'].to_numpy(), rtol=1e-9, atol=1e-9)      # the table's subset gives the abstract's medians
    # the abstract's statement on national models: whose median is lowest, per profile
    b = a[(a['statement'] == 'B') & (a['rule'] == 'practitioner')]
    assert len(b) == 12 and not b['too_few'].astype(bool).any() and (b['n'] == 10).all()
    for run, key in (('s8', ''), ('stored', 'Stored')):
        g = b[b['run'] == run]
        google, pymclabs = g[g['cell'].str.startswith('google/')], g[g['cell'].str.startswith('pymclabs/')]
        n[f'sEightGoogleLowest{key}'] = int((google['lowest'] == 'meridian').sum())
        assert len(google) == 3 and len(pymclabs) == 3 and (pymclabs['lowest'] == 'pymc').all()      # the text: on all 3 PyMC Labs profiles under both
        assert (google['meridian_median'] < google['pymc_median']).all()                              # the text: below PyMC-Marketing's on all three, as before
        n[f'sEightNatGoogle{key}Lo'], n[f'sEightNatGoogle{key}Hi'] = num(google['meridian_median'].min(), 1), num(google['meridian_median'].max(), 1)
        n[f'sEightNatPymclabs{key}Lo'], n[f'sEightNatPymclabs{key}Hi'] = num(pymclabs['meridian_median'].min(), 1), num(pymclabs['meridian_median'].max(), 1)
    assert (n['sEightGoogleLowestStored'], n['sEightGoogleLowest']) == (2, 1)      # the abstract, by hand: "two of three Google profiles before refitting, one afterward"
    g = b[b['run'] == 's8']                                 # the text: above Robyn's on Google reference and geo16, and above both others' on PyMC Labs data
    assert set(g[g['meridian_median'] > g['robyn_median']]['cell']) == {'google/reference', 'google/geo16', 'pymclabs/reference', 'pymclabs/media16', 'pymclabs/geo16'}
    assert set(g[g['lowest'] == 'robyn']['cell']) == {'google/reference', 'google/geo16'}
    g = b[b['run'] == 'stored']                             # the text: before, above Robyn's on Google reference only
    assert set(g[g['meridian_median'] > g['robyn_median']]['cell']) == {'google/reference'}
    # the strict rule's paired comparisons, for profiles with at least four common datasets
    s = a[(a['statement'] == 'B') & (a['rule'] == 'strict') & (a['run'] == 's8') & ~a['too_few'].astype(bool)].set_index('cell')
    assert set(s.index) == {'google/reference', 'google/media16', 'pymclabs/media16', 'pymclabs/geo16'}      # the text: the four profiles
    assert (s.loc[['google/reference', 'google/media16'], 'meridian_lower_than_pymc'] == s.loc[['google/reference', 'google/media16'], 'n']).all()
    assert (s.loc[['pymclabs/media16', 'pymclabs/geo16'], 'meridian_lower_than_pymc'] == 0).all()
    n['sEightStrictGoogleN'] = int(s.loc[['google/reference', 'google/media16'], 'n'].sum())
    n['sEightStrictPymclabsN'] = int(s.loc[['pymclabs/media16', 'pymclabs/geo16'], 'n'].sum())
    # against Robyn, as fixed in advance (D50): the text names Google media16 and reference apart, 4 common datasets each
    assert int(s.loc['google/media16', 'n']) == 4 and int(s.loc['google/reference', 'n']) == 4 and int(s.loc['google/reference', 'meridian_lower_than_robyn']) == 0
    n['sEightStrictRobynMedia'] = int(s.loc['google/media16', 'meridian_lower_than_robyn'])
    n['sEightStrictRobynPymclabs'] = int(s.loc[['pymclabs/media16', 'pymclabs/geo16'], 'meridian_lower_than_robyn'].sum())
    st = a[(a['statement'] == 'B') & (a['rule'] == 'strict') & (a['run'] == 'stored')].set_index('cell')
    enough = st[~st['too_few'].astype(bool)]
    assert set(enough.index) == {'google/media16', 'pymclabs/media16', 'pymclabs/geo16'} and int(enough.loc['google/media16', 'n']) == 4
    n['sEightStrictRobynMediaStored'] = int(enough.loc['google/media16', 'meridian_lower_than_robyn'])
    n['sEightStrictPymclabsNStored'] = int(enough.loc[['pymclabs/media16', 'pymclabs/geo16'], 'n'].sum())
    n['sEightStrictRobynPymclabsStored'] = int(enough.loc[['pymclabs/media16', 'pymclabs/geo16'], 'meridian_lower_than_robyn'].sum())
    # the text: judging every evaluated fit adds one stored common dataset, on PyMC Labs' reference profile, to the frozen evaluation's
    frozen = lowest_error(d['acc'], NATIONAL)
    assert int(st['n'].sum()) == int(frozen['n'].sum()) + 1 and int(st.loc['pymclabs/reference', 'n']) == 1
    assert not ((frozen['family'] == 'pymclabs') & (frozen['profile'] == 'reference')).any()
    assert bool(st.loc['pymclabs/reference', 'too_few'])      # it has too few to be compared: no comparison changes
    # the national and per-product cells
    nat, geo = c[c['national']], c[~c['national']]
    assert len(nat) == 12 and (nat['media_share_est_diff'] < 0).all() and (nat['media_share_est_s8'] < nat['media_share_est_stored']).all()      # the text: the estimated share fell on every generator
    n['sEightShareNatLo'], n['sEightShareNatHi'] = num(nat['media_share_est_s8'].min(), 0), num(nat['media_share_est_s8'].max(), 0)
    other = nat[nat['family'] != 'meta']
    assert (other['train_contrib_err_media_diff'] > 0).all() and (other['train_contrib_err_media_s8'] > other['train_contrib_err_media_stored']).all()
    n['sEightOtherCells'] = len(other)
    meta = nat[nat['family'] == 'meta']
    # the text, of Meta's national models: the total came closer to the truth, the split across channels did not, and the plans lost more
    assert len(meta) == 4 and (meta['train_media_err_rel_s8'].abs() < meta['train_media_err_rel_stored'].abs()).all() and (meta['train_media_err_rel_diff'] < 0).all()
    assert (meta['train_misallocation_diff'] > 0).all() and meta['train_misallocation_s8'].min() > meta['train_misallocation_stored'].max()
    assert (meta['alloc_gain_realized_pct_diff'] < 0).all() and (meta['alloc_gain_realized_pct_s8'] < meta['alloc_gain_realized_pct_stored']).all()
    assert (meta['alloc_gain_realized_pct_s8'] < 0).all()
    allmeta = c[c['family'] == 'meta']
    assert (allmeta['train_contrib_err_media_s8'] > 100).all()      # the text: above the error of an estimate of zero in all of Meta's cells
    n['sEightMetaCells'] = len(allmeta)
    # Meta's national and per-product cells: where the total now is, by the number of channels
    near = meta[meta['profile'] != 'media16']
    assert len(near) == 3
    n['sEightMetaNearMax'] = num(near['train_media_err_rel_s8'].abs().max(), 0)
    media = meta[meta['profile'] == 'media16'].iloc[0]
    n['sEightMetaBiasMedia'], n['sEightMetaShareTrueMedia'] = num(media['train_media_err_rel_s8'], 0), num(media['media_share_true_s8'], 0)
    assert media['train_media_err_rel_s8'] > 100 > float(near['train_media_err_rel_s8'].abs().max()) * 10
    # the geographic cells on PyMC Labs data
    pl = geo[geo['family'] == 'pymclabs']
    assert len(pl) == 4
    n['sEightGeoPlContribMax'] = num(pl['train_contrib_err_media_diff'].abs().max(), 1)
    return n


def robyn_flag_gate(d: dict) -> tuple[list, dict]:
    """Robyn's own convergence flag applied, without refitting, as if it were an acceptance rule: per Robyn
    cell, the accepted fits, those its flag passes, and what that would leave of the strict national
    common subset (seeds on which every platform's national model is accepted)."""
    ev = d['ev']
    rb = ev[(ev['platform'] == 'robyn') & (ev['verdict'] == 'accepted')]
    nat = ev[(ev['verdict'] == 'accepted') & ev['configuration'].str.endswith('/national')]
    rows, tot = [], {'passed': 0, 'common': 0, 'common_passed': 0, 'passed_meta': 0}
    for prof in ('reference', 'media16', 'geo16'):
        for fam in FAM:
            g = rb[(rb['family'] == fam) & (rb['profile'] == prof)]
            if not len(g):
                continue
            passed = g[g['native_not_converged'] == False]
            sets = {p: set(h['dataset']) for p, h in nat[(nat['family'] == fam) & (nat['profile'] == prof)].groupby('platform')}
            common = set.intersection(*sets.values()) if len(sets) == 3 else set()
            tot['passed'] += len(passed); tot['common'] += len(common); tot['common_passed'] += len(common & set(passed['dataset']))
            if fam == 'meta':
                tot['passed_meta'] += len(passed)
            rows.append(' & '.join([f'{FAM[fam]} {PROF[prof]}', str(len(g)), str(len(passed)),
                                    ', '.join(str(int(x[-2:])) for x in sorted(passed['dataset'])) or '--',
                                    f'{len(common & set(passed["dataset"]))} / {len(common)}' if len(sets) == 3 else '--']))
    return rows, tot


def tab_robyn_flag(d: dict) -> dict:
    rows, tot = robyn_flag_gate(d)
    tabular('tab_robyn_flag.tex', 'lcclc', [r'Data & Accepted & Flag passed & Seeds & Common seeds passed'], rows)
    return {'nRobynFlagPassed': tot['passed'], 'nRobynFlagPassedMeta': tot['passed_meta'],
            'nCommonAllThree': tot['common'], 'nCommonRobynFlag': tot['common_passed']}


def tab_s5_bounds(d: dict) -> None:
    """S5: the frozen allocation step on the saved curves at narrower bounds, per generator (configurations pooled)."""
    t = d['s5b']
    if not len(t):
        return
    rows, last = [], None
    for f in FAM:
        for _, r in t[t['family'] == f].sort_values('lo', ascending=True).iterrows():
            if last is not None and f != last:
                rows.append(r'\midrule')
            rows.append(' & '.join([FAM[f] if f != last else '', f"{r['lo']:.1f} to {r['hi']:.1f}", str(int(r['fits'])), str(int(r['profiles'])),
                                    num(r['achievable'], 1), num(r['estimated'], 1), num(r['realized'], 1, True), num(r['regret'], 1),
                                    num(r['worse_pct'], 0), num(r['moved_share'], 1)]))
            last = f
    tabular('tab_s5_bounds.tex', 'llccrrrrrr',
            [r" & & & & \multicolumn{3}{c}{Gain, \% of the existing plan's revenue} & Regret & Worse & Moved",
             r'\cmidrule(lr){5-7}',
             r'Data & Bounds & Fits & Profiles & Achievable & Estimated & Realized & (\%) & (\% fits) & (\% budget)'], rows)


def tab_s5_ties(d: dict) -> pd.DataFrame:
    """S5: tied plans broken toward the existing plan against the frozen scan-order convention, for the
    configurations whose curves can tie (identically zero curves)."""
    t, cv = d['s5t'], d['s5c']
    if not len(t):
        return pd.DataFrame()
    zero = cv.groupby(['family', 'configuration'])['zero'].sum().rename('zero_curves').reset_index()
    t = t.merge(zero, on=['family', 'configuration'])
    t = t[t['zero_curves'] > 0]
    rows, last = [], None
    out = []
    for f in FAM:
        for c in CONFIGS['single'] + CONFIGS['product']:
            g = t[(t['family'] == f) & (t['configuration'] == c)]
            if g.empty:
                continue
            a, b = g[g['tie'] == 'first'].iloc[0], g[g['tie'] == 'nearest'].iloc[0]
            if last is not None and f != last:
                rows.append(r'\midrule')
            rows.append(' & '.join([FAM[f] if f != last else '', cfg(c), str(int(a['fits'])), str(int(a['zero_curves'])),
                                    num(a['realized'], 1, True), num(b['realized'], 1, True), num(a['regret'], 1), num(b['regret'], 1),
                                    num(a['worse_pct'], 0), num(b['worse_pct'], 0), num(a['moved_share'], 1), num(b['moved_share'], 1)]))
            out.append({'family': f, 'configuration': c, **{f'{k}_first': a[k] for k in ('realized', 'regret', 'worse_pct', 'moved_share')},
                        **{f'{k}_nearest': b[k] for k in ('realized', 'regret', 'worse_pct', 'moved_share')}, 'zero_curves': int(a['zero_curves']), 'fits': int(a['fits'])})
            last = f
    tabular('tab_s5_ties.tex', 'llcc' + 'rr' * 4,
            [r" & & & Zero & \multicolumn{2}{c}{Realized gain} & \multicolumn{2}{c}{Regret} & \multicolumn{2}{c}{Worse (\% fits)} & \multicolumn{2}{c}{Moved (\%)}",
             r'\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}\cmidrule(lr){11-12}',
             r'Data & Configuration & Fits & curves & First & Nearest & First & Nearest & First & Nearest & First & Nearest'], rows)
    return pd.DataFrame(out)


def tab_curvature(d: dict) -> pd.DataFrame:
    """The shape of every accepted fit's saved response curves over the allocation range, by generator and
    configuration, beside the true curves' shape."""
    t = d['s5s']
    if not len(t):
        return pd.DataFrame()
    rows, last = [], None
    for f in FAM:
        for c in CONFIGS['single'] + CONFIGS['product']:
            g = t[(t['family'] == f) & (t['configuration'] == c)]
            if g.empty:
                continue
            r = g.iloc[0]
            if last is not None and f != last:
                rows.append(r'\midrule')
            rows.append(' & '.join([FAM[f] if f != last else '', cfg(c), str(int(r['curves'])), str(int(r['zero'])),
                                    num(r['bend_median'], 2), f"{num(r['bend_p10'], 2)} to {num(r['bend_p90'], 2)}", num(r['truth_bend_median'], 2)]))
            last = f
    tabular('tab_curvature.tex', 'llccrcr',
            [r'Data & Configuration & Curves & Zero & Bend, median & 10th to 90th pct. & True bend, median'], rows)
    return t


def tab_within(d: dict) -> None:
    w = d['within']
    rows = []
    for _, r in w.iterrows():
        fam, prof, plat, mode = r['cell'].split('/')
        rows.append(' & '.join([f'{FAM[fam]} {PROF[prof]}', cfg(f'{plat}/{mode}'), str(int(r['strict'])), str(int(r['practitioner_only'])),
                                num(r['train_contrib_err_media_diff'], 1, True),
                                MERIDIAN_MAPE if plat == 'meridian' else num(r['test_mape_diff'], 1, True),
                                num(r['alloc_regret_pct_diff'], 1, True)]))
    tabular('tab_within.tex', 'llccrrr',
            [r'Data & Configuration & Strict & Only $\hat R<1.2$ & $\Delta$ contrib. & $\Delta$ MAPE & $\Delta$ regret'], rows)


def tab_meridian_mape(d: dict) -> None:
    """Meridian's test MAPE, reported only here (decisions.md D19), beside its training MAPE."""
    a = d['acc'][d['acc']['platform'] == 'meridian']
    rows, last = [], None
    for f in FAM:
        for prof in PROF:
            for c in CONFIGS['single'] + CONFIGS['product']:
                g = a[(a['family'] == f) & (a['profile'] == prof) & (a['configuration'] == c)]
                if g.empty:
                    continue
                if last is not None and f != last:
                    rows.append(r'\midrule')
                rows.append(' & '.join([FAM[f] if f != last else '', PROF[prof], cfg(c), str(len(g)),
                                        num(g['train_mape'].median(), 1), num(g['test_mape'].median(), 1),
                                        f"{num(g['test_mape'].min(), 1)}--{num(g['test_mape'].max(), 1)}" if len(g) > 1
                                        else num(g['test_mape'].min(), 1)]))
                last = f
    tabular('tab_meridian_mape.tex', 'lllcrrr',
            [r'Data & Profile & Configuration & Fits & Training MAPE & Test MAPE & Test MAPE range'], rows)


GEONAT_PAIRS = [('meridian/national', 'meridian/geo'), ('meridian/per_product', 'meridian/per_product_geo'),
                ('pymc/national', 'pymc/geo')]


def geo_vs_national(pf: pd.DataFrame) -> pd.DataFrame:
    """Each platform's geographic against its national model under the R-hat < 1.2 standard, paired by seed."""
    a = pf[pf['verdict'] == 'accepted']
    out = []
    for nat, geo in GEONAT_PAIRS:
        for p in PROF:
            for f in FAM:
                sel = (a['family'] == f) & (a['profile'] == p)
                g = a[sel & (a['configuration'] == geo)].set_index('dataset')['train_contrib_err_media']
                n = a[sel & (a['configuration'] == nat)].set_index('dataset')['train_contrib_err_media']
                common = g.index.intersection(n.index)
                if len(common) == 0:
                    continue
                diff = g.loc[common] - n.loc[common]
                out.append({'family': f, 'profile': p, 'platform': nat.split('/')[0], 'geo': geo, 'national': nat,
                            'n': len(common), 'geo_median': g.loc[common].median(), 'national_median': n.loc[common].median(),
                            'diff_median': diff.median(), 'geo_worse': int((diff > 0).sum())})
    return pd.DataFrame(out)


def tab_geonat(d: dict) -> pd.DataFrame:
    t = geo_vs_national(d['pf'])
    rows, last = [], None
    for _, r in t.iterrows():
        if last is not None and r['platform'] != last:
            rows.append(r'\midrule')
        rows.append(' & '.join([PLAT[r['platform']] if r['platform'] != last else '', f"{FAM[r['family']]} {PROF[r['profile']]}",
                                f"{MODE[r['geo'].split('/')[1]]} / {MODE[r['national'].split('/')[1]]}", str(int(r['n'])),
                                num(r['geo_median'], 1), num(r['national_median'], 1), num(r['diff_median'], 1, True),
                                f"{int(r['geo_worse'])}/{int(r['n'])}"]))
        last = r['platform']
    tabular('tab_geo_vs_national.tex', 'lllcrrrc',
            [r'Platform & Data & Models & $n$ & Geographic & National & $\Delta$ & Geo worse'], rows)
    return t


def _diagnostics(reason: str) -> tuple[str, str, str, str]:
    """Worst R-hat, smallest bulk and tail ESS and largest divergence count named in a rejection reason."""
    def pick(pattern, f):
        v = [float(x) for x in re.findall(pattern, reason)]
        return f(v) if v else None
    rh = pick(r'R-hat ([0-9.]+) >', max)
    bulk = pick(r'bulk ESS ([0-9]+) <', min)
    tail = pick(r'tail ESS ([0-9]+) <', min)
    div = pick(r'([0-9]+) divergent transitions', max)
    return (f'{rh:.3f}' if rh else '', f'{bulk:.0f}' if bulk is not None else '', f'{tail:.0f}' if tail is not None else '',
            f'{div:.0f}' if div is not None else '')


def tab_feasibility(d: dict) -> None:
    feas, pscr = d['feas'], d['pscr'].set_index('cell')
    group = r' & & & & & & \multicolumn{4}{c}{\shortstack{Strict-screen\\diagnostics}} \\' + '\n' + r'\cmidrule(lr){7-10}'
    head = (r'Data & Configuration & Strict & Pilots (min) & Eval. & $\hat R<1.2$ & $\hat R$ & Bulk ESS & Tail ESS & Div. \\')
    # the caption text is \feasibilitycaption, defined in open-source-mmm-study.tex beside the other captions
    lines = [r'\begin{longtable}{lllccl' + 'r' * 4 + '}', r'\caption{\feasibilitycaption}\label{tab:feasibility}\\',
             r'\toprule', group, head, r'\midrule', r'\endfirsthead', r'\toprule', group, head, r'\midrule',
             r'\endhead', r'\bottomrule', r'\endfoot']
    for _, r in feas.iterrows():
        diag = _diagnostics(str(r['screen_reason'])) if r['screen'] == 'rejected' else ('', '', '', '')
        ev = f"{int(r['eval_accepted'])}/{int(r['eval_attempted'])}" if r['eval_attempted'] else '--'
        strict = r['screen'] + (r'\textsuperscript{r}' if r['settings_variant'] == 'repair' else '')
        lines.append(' & '.join([f"{FAM[r['family']]} {PROF[r['profile']]}", cfg(r['configuration']), strict,
                                 tex_escape(r['pilot_min']), ev, pscr.loc[r['cell'], 'practitioner'], *diag])
                     + r' \\')
    lines.append(r'\end{longtable}')
    (OUT / 'tab_feasibility.tex').write_text('\n'.join(lines) + '\n')


# --------------------------------------------------------------------------------------------- figures

def _style() -> None:
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7,
                         'ytick.labelsize': 7, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42})


def _legends(ax, extra: list | None = None, platforms=PLAT) -> None:
    """Generator colours and platform markers (and any extra handles), outside the axes on the right."""
    from matplotlib.lines import Line2D
    fam = [Line2D([], [], ls='', marker='o', color=FAM_COLOR[f], label=FAM[f]) for f in FAM]
    plat = [Line2D([], [], ls='', marker=PLAT_MARK[p], mfc='none', mec='0.3', label=PLAT[p]) for p in platforms] + (extra or [])
    l1 = ax.legend(handles=fam, title='Generator', loc='upper left', bbox_to_anchor=(1.01, 1.0), frameon=False)
    ax.add_artist(l1)
    ax.legend(handles=plat, title='Platform', loc='upper left', bbox_to_anchor=(1.01, 0.5), frameon=False)


def fig_forecast_attr(d: dict) -> None:
    a = d['acc'][d['acc']['platform'] != 'meridian']      # Meridian's test MAPE is not comparable (D19)
    fig, ax = plt.subplots(figsize=(6.3, 3.3))
    for (f, p), g in a.groupby(['family', 'platform']):
        ax.scatter(g['test_mape'], g['train_contrib_err_media'], s=14, marker=PLAT_MARK[p], facecolors='none',
                   edgecolors=FAM_COLOR[f], linewidths=0.8, alpha=0.85)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.axhline(100, ls='--', lw=0.8, color='0.4')
    ax.set_xlabel('Held-out forecast error, test MAPE (%)')
    ax.set_ylabel('Contribution error (%)')
    from matplotlib.lines import Line2D
    _legends(ax, [Line2D([], [], ls='--', lw=0.8, color='0.4', label='No media effect\nestimated (100%)')],
             platforms=[p for p in PLAT if p != 'meridian'])
    fig.tight_layout()
    fig.savefig(OUT / 'fig_forecast_attr.pdf', metadata={'CreationDate': None})
    plt.close(fig)


def fig_bias(d: dict) -> None:
    a = d['acc']
    rng = np.random.default_rng(1)
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    xt, xl = [], []
    for i, p in enumerate(PLAT):
        for j, f in enumerate(FAM):
            g = a[(a['platform'] == p) & (a['family'] == f)]
            x = i * 4 + j
            ax.scatter(x + rng.uniform(-0.25, 0.25, len(g)), g['train_media_err_rel'], s=10, marker=PLAT_MARK[p],
                       facecolors='none', edgecolors=FAM_COLOR[f], linewidths=0.8)
            xt.append(x)
            xl.append(FAM[f].replace(' ', '\n'))      # 'PyMC Labs' would run into 'Google'
        ax.text(i * 4 + 1, 1.0, PLAT[p], transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=8)
    ax.set_yscale('symlog', linthresh=20)
    ticks = [-100, -50, -20, 0, 20, 50, 100, 200, 400]
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.set_ylim(-260, 600)
    ax.axhline(0, color='0.4', lw=0.8)
    ax.axhline(-100, color='0.4', lw=0.8, ls='--')
    ax.text(-0.5, -112, 'no media effect estimated (−100%)', fontsize=7, color='0.3', ha='left', va='top')
    ax.set_xticks(xt, xl, rotation=0)
    ax.set_ylabel('Media bias (% of true media effect)')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_bias.pdf', metadata={'CreationDate': None})
    plt.close(fig)


def fig_gains(d: dict) -> None:
    a = d['acc'][d['acc']['alloc_gain_realized_pct'].notna()]
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.5))
    for ax, f in zip(axes, FAM):
        g = a[a['family'] == f]
        for p, h in g.groupby('platform'):
            ax.scatter(h['alloc_gain_predicted_pct'], h['alloc_gain_realized_pct'], s=12, marker=PLAT_MARK[p], facecolors='none',
                       edgecolors=PLAT_COLOR[p], linewidths=0.8, label=PLAT[p])
        # axis limits follow each quantity's own range; the identity line is clipped to them
        ylo, yhi = min(g['alloc_gain_realized_pct'].min(), 0), g['alloc_gain_realized_pct'].max()
        xlo, xhi = min(g['alloc_gain_predicted_pct'].min(), 0), g['alloc_gain_predicted_pct'].max()
        ax.set_ylim(ylo - 0.08 * (yhi - ylo), yhi + 0.08 * (yhi - ylo))
        ax.set_xlim(xlo - 0.05 * (xhi - xlo), xhi + 0.05 * (xhi - xlo))
        ax.axline((0, 0), slope=1, color='0.5', lw=0.7, ls=':')
        ax.axhline(0, color='0.6', lw=0.6)
        achievable = by_profile(g, {'gain': lambda x: x['alloc_gain_true_pct'].median()})['gain']      # as in the text (D40, D42)
        ax.axhline(achievable, color='0.3', lw=0.8, ls='--')
        ax.set_title(f'{FAM[f]} (achievable {achievable:.1f}%)')
        ax.set_xlabel('Model-estimated gain (%)')
    axes[0].set_ylabel('Realized gain (%)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc='lower center', ncol=3)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / 'fig_gains.pdf', metadata={'CreationDate': None})
    plt.close(fig)


def fig_meridian_fit(d: dict) -> list:
    """Meridian's national fit and held-out prediction, one reference fit per generator: the accepted
    fit with the median test MAPE of its cell (the lower median when the count is even)."""
    sys.path.insert(0, str(ROOT))
    from osstudy.config import load as load_study
    study = load_study()
    weeks, windows = study.weeks(), np.array(study.window_of_week())
    shown = []
    fig, axes = plt.subplots(3, 1, figsize=(6.3, 4.8), sharex=True)
    for ax, f in zip(axes, ['meta', 'pymclabs', 'google']):
        g = d['acc'][(d['acc']['family'] == f) & (d['acc']['profile'] == 'reference')
                     & (d['acc']['platform'] == 'meridian')].sort_values(['test_mape', 'dataset'])
        r = g.iloc[(len(g) - 1) // 2]
        variant = '' if r['settings_variant'] == 'base' else f'__{r["settings_variant"]}'
        fit = json.loads((RES / 'fits' / 'eval' / f / 'reference' / f'{r["configuration"].replace("/", "__")}{variant}'
                          / f'{r["dataset"]}.json').read_text())
        rows = pd.DataFrame(fit['engine']['fitted'])
        rows['date'] = pd.to_datetime(rows['date'])
        fitted = rows.groupby('date')['fitted'].sum().reindex(weeks).to_numpy(float)
        actual = pd.read_csv(study.truth_dir / r['dataset'] / 'national-brand' / 'actual.csv', parse_dates=['date'])
        y = actual.set_index('date')['kpi'].reindex(weeks).to_numpy(float)
        test = windows == 'test'
        mape = 100 * np.mean(np.abs(fitted[test] / y[test] - 1))
        assert abs(mape - r['test_mape']) < 1e-6, (r['dataset'], mape, r['test_mape'])
        shown.append({'family': f, 'dataset': r['dataset'], 'configuration': r['configuration'], 'n': len(g),
                      'train_mape': r['train_mape'], 'test_mape': r['test_mape']})
        keep = windows != 'init'
        last_train = np.flatnonzero(windows == 'train')[-1]
        pred = np.where(test, fitted, np.nan)
        pred[last_train] = fitted[last_train]      # join the held-out line to the last training week
        ax.axvspan(weeks[last_train] + pd.Timedelta(days=3.5), weeks[-1] + pd.Timedelta(days=3.5), color='0.93', lw=0)
        ax.plot(weeks[keep], y[keep] / 1e6, color='0.15', lw=0.9, label='Observed outcome')
        ax.plot(weeks[keep], np.where(windows == 'train', fitted, np.nan)[keep] / 1e6, color=PLAT_COLOR['meridian'],
                lw=0.9, label='Training fit (posterior mean)')
        ax.plot(weeks[keep], pred[keep] / 1e6, color='#c44e52', lw=0.9, ls='--', label='Held-out prediction')
        ax.set_ylim(bottom=0)
        ax.set_ylabel('Outcome (millions)')
        ax.set_title(f'{FAM[f]} data, evaluation dataset {int(r["dataset"].split("-e")[-1])}, Meridian {MODE[r["configuration"].split("/")[1]]}: '
                     f'training MAPE {r["train_mape"]:.1f}%, test MAPE {r["test_mape"]:.1f}%', loc='left')
    axes[0].text(weeks[last_train + 2], axes[0].get_ylim()[1] * 0.95, 'held out', fontsize=7, va='top', color='0.35')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc='lower center', ncol=3)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / 'fig_meridian_fit.pdf', metadata={'CreationDate': None})
    plt.close(fig)
    return shown


# --------------------------------------------------------------------------------------------- numbers

def meta_collinearity(data_dir: Path) -> dict:
    """Why a Meta market's channels move together (the Generators section of the study design). (a) siMMMulator's step 2 draws one
    budget per campaign, Normal(mean, sd) floored at 0, and splits it in proportions drawn uniformly
    from each channel's range, the last channel taking the remainder; that rule is recomputed here with
    the guide's three channels and with the study's 8-channel layout (the adapter's weekly campaign
    mean and sd; 104 weekly campaigns; 200 draws), summarizing each draw's pairwise spend correlations.
    (b) The same statistics measured on the media inputs of the reference evaluation datasets' markets
    over the training weeks."""
    from osstudy.generators.meta import FREQUENCY, GUIDE, LAYOUT
    rng = np.random.default_rng(20261027)
    mean, sd = GUIDE['campaign_spend_mean'] * FREQUENCY, GUIDE['campaign_spend_std'] * FREQUENCY

    def rule(shares: list, widths: list, weeks: int = 104, draws: int = 200) -> tuple[float, float, float]:
        med, hi, lo = [], [], []
        for _ in range(draws):
            budget = np.maximum(rng.normal(mean, sd, weeks), 0)
            p = np.column_stack([rng.uniform(sh * (1 - w), sh * (1 + w), weeks) for sh, w in zip(shares[:-1], widths[:-1])])
            p = np.column_stack([p, 1 - p.sum(axis=1)])
            c = np.corrcoef((budget[:, None] * p).T)[np.triu_indices(len(shares), 1)]
            med.append(np.median(c)); hi.append(c.max()); lo.append(c.min())
        return float(np.median(med)), float(np.median(hi)), float(np.median(lo))

    kinds = GUIDE['kinds']
    guide = rule([k['share'] for k in kinds.values()], [k['width'] for k in kinds.values()])
    layout = LAYOUT[8]
    eight = rule([kinds[n]['share'] / layout.count(n) for n in layout], [kinds[n]['width'] for n in layout])
    med, hi = [], []
    for f in sorted(data_dir.glob('meta-reference-e*/geo-brand/observed.csv')):
        obs = pd.read_csv(f)
        obs = obs[obs['window'] == 'train']
        chans = json.loads((f.parent / 'columns.json').read_text())['channels']
        for _, g in obs.groupby('geography'):
            c = np.corrcoef(g[[f'm_{ch}' for ch in chans]].values.T)[np.triu_indices(len(chans), 1)]
            med.append(np.median(c)); hi.append(c.max())
    assert len(med) == 80, len(med)
    return {'metaCorrGuideMed': num(guide[0], 2), 'metaCorrGuideMax': num(guide[1], 2), 'metaCorrGuideMin': num(guide[2], 2),
            'metaCorrEightMed': num(eight[0], 2), 'metaCorrEightMax': num(eight[1], 2),
            'metaCorrDataMed': num(np.median(med), 2), 'metaCorrDataMax': num(np.median(hi), 2)}


def google_collinearity(data_dir: Path) -> dict:
    """Google's media inputs, measured as in meta_collinearity (b): pairwise correlations of each
    reference evaluation market's media over the training weeks (Limitations)."""
    med, hi = [], []
    for f in sorted(data_dir.glob('google-reference-e*/geo-brand/observed.csv')):
        obs = pd.read_csv(f)
        obs = obs[obs['window'] == 'train']
        chans = json.loads((f.parent / 'columns.json').read_text())['channels']
        for _, g in obs.groupby('geography'):
            c = np.corrcoef(g[[f'm_{ch}' for ch in chans]].values.T)[np.triu_indices(len(chans), 1)]
            med.append(np.median(c)); hi.append(c.max())
    assert len(med) == 80, len(med)
    m = np.median(med)
    m = 0.0 if abs(m) < 0.005 else m      # not printed as -0.00
    return {'googleCorrDataMed': num(m, 2), 'googleCorrDataMax': num(np.median(hi), 2),
            'googleCorrDataMaxAll': num(np.max(hi), 2)}


def reference_collinearity(data_dir: Path) -> dict:
    """Pairwise correlations of each reference evaluation market's media over the training weeks, per
    generator, measured as in meta_collinearity (b) and google_collinearity: the median over markets of
    the median pair and of the highest pair, the highest pair in any market and the lowest pair in any
    market. Not printed: numbers() checks with them what the Limitations say in words."""
    out = {}
    for fam in FAM:
        med, hi, lo = [], [], []
        for f in sorted(data_dir.glob(f'{fam}-reference-e*/geo-brand/observed.csv')):
            obs = pd.read_csv(f)
            obs = obs[obs['window'] == 'train']
            chans = json.loads((f.parent / 'columns.json').read_text())['channels']
            for _, g in obs.groupby('geography'):
                c = np.corrcoef(g[[f'm_{ch}' for ch in chans]].values.T)[np.triu_indices(len(chans), 1)]
                med.append(np.median(c)); hi.append(c.max()); lo.append(c.min())
        assert len(med) == 80, (fam, len(med))
        out[fam] = {'median': float(np.median(med)), 'highest': float(np.median(hi)), 'highest_any': float(np.max(hi)),
                    'lowest_any': float(np.min(lo))}
    return out


def meta_media_variance(truth_dir: Path) -> dict:
    """Media against the national outcome over the training weeks of Meta's reference evaluation datasets
    (Limitations), medians over the datasets: Var(media contribution) / Var(outcome) for the weekly
    levels, and the same ratio for the week-to-week changes (first differences)."""
    level, change = [], []
    for d in sorted(truth_dir.glob('meta-reference-e*')):
        kpi = pd.read_csv(d / 'national-brand' / 'actual.csv', parse_dates=['date'])
        kpi = kpi[kpi['window'] == 'train'].set_index('date')['kpi']
        media = pd.read_csv(d / 'raw' / 'contributions.csv', parse_dates=['date']).groupby('date')['contribution'].sum()
        media = media.reindex(kpi.index)
        level.append(media.var() / kpi.var())
        change.append(media.diff().var() / kpi.diff().var())
    assert len(level) == 10, len(level)
    return {'metaMediaVarPct': num(100 * np.median(level), 1), 'metaMediaDiffVarPct': num(100 * np.median(change), 0)}


def numbers(d: dict, alloc: pd.DataFrame, geonat: pd.DataFrame, shown: list) -> None:
    sys.path.insert(0, str(ROOT))
    from osstudy import results, sensitivity
    from osstudy.config import load as load_study
    study = load_study()
    ev, acc, feas, pf, pscr = d['ev'], d['acc'], d['feas'], d['pf'], d['pscr']
    n = {}
    n['nCells'] = len(feas)
    for k, v in feas['screen'].value_counts().items():
        n[{'admitted': 'nAdmitted', 'rejected': 'nRejected', 'costly': 'nCostly'}[k]] = v
    n['nAdmittedRepair'] = int(((feas['screen'] == 'admitted') & (feas['settings_variant'] == 'repair')).sum())
    n['nEvalFits'] = len(ev)
    n['nEvalAccepted'] = int((ev['verdict'] == 'accepted').sum())
    n['nEvalUnconverged'] = int((ev['verdict'] == 'unconverged').sum())
    rb = ev[ev['configuration'].str.startswith('robyn')]
    n['nRobynFits'] = int(rb['native_not_converged'].notna().sum())
    n['nRobynNotConverged'] = int(rb['native_not_converged'].fillna(False).astype(bool).sum())
    n['nFlagged'] = int(ev['runtime_flagged'].fillna(False).astype(bool).sum())
    n['maxCellRuntime'] = num(d['rt']['runtime_min_median'].max(), 1)
    n['peakMemory'] = num(d['rt']['peak_rss_gib_max'].max(), 1)
    used = results.ledger_hours(study)
    n['hoursFrozen'] = num(used['total'], 1)
    n['hoursFitAll'] = num(sensitivity._all_hours(study), 1)
    # forecast error against attribution error (accepted fits), within a cell across seeds; Meridian's test
    # MAPE is not comparable (decisions.md D19), so its cells are reported only in the appendix (suffix Mer)
    for sfx, a in (('', acc[acc['platform'] != 'meridian']), ('Mer', acc)):
        r = pd.Series({c: g['test_mape'].corr(g['train_contrib_err_media'], method='spearman')
                       for c, g in a.groupby('cell') if len(g) >= 6})
        n[f'rhoWithin{sfx}'], n[f'rhoWithinLo{sfx}'], n[f'rhoWithinHi{sfx}'] = num(r.median(), 2), num(r.quantile(.25), 2), num(r.quantile(.75), 2)
        n[f'nRhoCells{sfx}'] = len(r)
    for f in FAM:
        g = acc[acc['family'] == f]
        n[f'rhoRegret{f.capitalize()}'] = num(g['train_contrib_err_media'].corr(g['alloc_regret_pct'], method='spearman'), 2)
    # across the configurations fitted to one dataset (choosing between models on the same data), with
    # Meridian, as first computed (appendix)
    ds = []
    for _, g in acc.groupby('dataset'):
        if len(g) >= 3:
            ds.append({'family': g['family'].iloc[0], 'n': len(g),
                       'rho': g['test_mape'].corr(g['train_contrib_err_media'], method='spearman'),
                       'same': g.loc[g['test_mape'].idxmin(), 'configuration'] == g.loc[g['train_contrib_err_media'].idxmin(), 'configuration']})
    ds = pd.DataFrame(ds)
    n['nRhoDatasets'] = len(ds)
    n['rhoDataset'] = num(ds['rho'].median(), 2)
    for f in FAM:
        n[f'nRhoDatasets{f.capitalize()}'] = int((ds['family'] == f).sum())
        n[f'rhoDataset{f.capitalize()}'] = num(ds.loc[ds['family'] == f, 'rho'].median(), 2)
    n['bestSame'] = int(ds['same'].sum())
    n['bestChance'] = num((1 / ds['n']).sum(), 0)
    m = acc[acc['family'] == 'meta'].groupby('platform')['train_mape'].median()     # Limitations, Meta's fit
    n['metaTrainMapeLo'], n['metaTrainMapeHi'] = num(m.min(), 1), num(m.max(), 1)
    for r in shown:      # the fits in fig_meridian_fit
        n[f'merFig{r["family"].capitalize()}Accepted'] = r['n']
    # without Meridian, whose held-out time effect is constant (decisions.md D19; the body's statistics),
    # against a fixed rule that ignores forecasts
    def choice(a: pd.DataFrame, datasets) -> pd.DataFrame:
        rows = []
        for k in datasets:
            g = a[a['dataset'] == k]
            if len(g) >= 2:
                rows.append({'family': g['family'].iloc[0], 'n': len(g), 'configs': frozenset(g['configuration']),
                             'fc': g.loc[g['test_mape'].idxmin(), 'configuration'],
                             'best': g.loc[g['train_contrib_err_media'].idxmin(), 'configuration']})
        c = pd.DataFrame(rows).reset_index(drop=True)
        c['same'] = c['fc'] == c['best']
        return c

    def fixed_rule(c: pd.DataFrame) -> int:
        # leave one dataset out: pick the configuration with the highest share of lowest contribution
        # errors over the other datasets of the same generator where it was accepted
        hits = 0
        for i, row in c.iterrows():
            o = c[(c.index != i) & (c['family'] == row['family'])]
            rate = {k: (o['best'] == k).sum() / max(1, o['configs'].apply(lambda s: k in s).sum()) for k in sorted(row['configs'])}
            hits += max(rate, key=rate.get) == row['best']
        return int(hits)

    rho_sets = acc.groupby('dataset').filter(lambda g: len(g) >= 3)['dataset'].unique()
    nm = acc[acc['platform'] != 'meridian']
    n['bestFixed'] = fixed_rule(choice(acc, rho_sets))
    c = choice(nm, rho_sets)
    n['nNoMerSame'], n['noMerSame'] = len(c), int(c['same'].sum())
    n['noMerChance'], n['noMerFixed'] = num((1 / c['n']).sum(), 0), fixed_rule(c)
    c = choice(nm, nm['dataset'].unique())
    n['nNoMerAll'], n['noMerAllSame'] = len(c), int(c['same'].sum())
    n['noMerAllChance'], n['noMerAllFixed'] = num((1 / c['n']).sum(), 0), fixed_rule(c)
    n['nNoMerAllTwo'], n['noMerAllTwoSame'] = int((c['n'] == 2).sum()), int(c.loc[c['n'] == 2, 'same'].sum())
    for f in FAM:
        n[f'nNoMerAll{f.capitalize()}'] = int((c['family'] == f).sum())
        n[f'noMerAllSame{f.capitalize()}'] = int(c.loc[c['family'] == f, 'same'].sum())
    bias = bias_by_config(acc)
    n['coverageLo'], n['coverageHi'] = num(bias['coverage'].min(), 0), num(bias['coverage'].max(), 0)
    # Section 5.4 (decisions.md D51): the coverage column of the bias table. The text names the three highest
    # pairs, all on Google data, and gives the others as a count and a range.
    cov = bias[bias['coverage'].notna()].set_index(['family', 'configuration'])
    named = [('google', 'meridian/national'), ('google', 'meridian/per_product'), ('google', 'pymc/national')]
    rest = cov.drop(index=named)
    n['nCoveragePairs'], n['nCoverageRest'] = len(cov), len(rest)
    n['coverageRestLo'], n['coverageRestHi'] = num(rest['coverage'].min(), 0), num(rest['coverage'].max(), 0)
    n['coverageGoogleMerNat'], n['coverageGoogleMerProd'], n['coverageGooglePymcNat'] = (num(cov.loc[k, 'coverage'], 0) for k in named)
    n['nCoverageGoogleMerProd'] = int(cov.loc[named[1], 'fits'])
    assert rest['coverage'].max() < cov.loc[named, 'coverage'].min()      # the text: the others' range lies below the three it names
    # The table's coverage and width are means of the profiles' medians, not medians over the fits, and the text
    # gives them as the table's: the width for PyMC-Marketing's national model on Google data is not a statement
    # about each fit (some accepted fits are narrower).
    n['widthGooglePymcNat'] = num(cov.loc[named[2], 'width'], 0)
    pm = acc[(acc['family'] == 'google') & (acc['configuration'] == 'pymc/national')].groupby('profile')['train_width'].median()
    assert abs(pm.mean() - cov.loc[named[2], 'width']) < 1e-9             # the text: its profile medians for interval width averaged this
    big = bias[bias['bias'].abs() > 20]
    share = np.where(big['bias'] < 0, big['under'], 100 - big['under'])
    n['nBigBias'] = len(big)
    n['nBigBiasConsistent'] = int((share >= 92).sum())
    # allocation
    for f in FAM:
        g = acc[(acc['family'] == f) & acc['alloc_gain_true_pct'].notna()]
        # per generator, configurations pooled within each profile and the profiles weighted equally
        # (decisions.md D40), as in the first rows of the S5 bounds table
        eq = by_profile(g, {'gain': lambda x: x['alloc_gain_true_pct'].median(), 'regret': lambda x: x['alloc_regret_pct'].median(),
                            'regretExp': lambda x: x['alloc_exp_regret_pct'].median(), 'realized': lambda x: x['alloc_gain_realized_pct'].median()})
        for k, v in eq.items():
            n[f'{k}{f.capitalize()}'] = num(v, 1)
    assert n['regretGoogle'] == n['regretExpGoogle']  # Section 6.5 gives one rounded value for both responses.
    # the abstract's two allocation sentences give these by hand (decisions.md D69): the national plans' realized gain
    # on PyMC Labs data with what was achievable, and PyMC-Marketing's and Robyn's on Google data, as tab_alloc prints them
    ab = alloc_by(acc).set_index(['family', 'configuration'])
    nat = ab.loc['pymclabs'].loc[['meridian/national', 'pymc/national', 'robyn/national']]
    assert (num(nat['realized'].min()), num(nat['realized'].max())) == ('5.7', '9.1'), nat['realized']
    assert [num(v, 0) for v in nat['true']] == ['10'] * 3, nat['true']
    lost = ab.loc['google'].loc[['pymc/national', 'robyn/national'], 'realized']      # since D70 the two national figures, in this order
    assert [num(-v) for v in lost] == ['1.7', '3.1'], lost
    # geographic against national models of one platform, paired by seed (practitioner standard)
    if 'verdict_practitioner' in pf.columns:
        assert (pf['verdict'] == pf['verdict_practitioner']).all()
    n['nGeoNatPairs'] = len(geonat)
    n['nGeoNatImproved'] = int((geonat['diff_median'] < 0).sum())
    worse = geonat[geonat['diff_median'] > 0]
    # the text names this one exception; a change here needs a change there
    assert worse[['family', 'profile', 'platform']].values.tolist() == [['google', 'media16', 'meridian']], worse
    n['geoNatExcN'] = int(worse['n'].iloc[0])
    n['geoNatExcWorse'] = int(worse['geo_worse'].iloc[0])
    n['geoNatExcDelta'] = num(worse['diff_median'].iloc[0], 1, True)
    # practitioner standard
    pnat = d['pnat']
    ref = pnat[(pnat['family'] == 'google') & (pnat['profile'] == 'reference')].set_index('configuration')
    n['googleRefRobynError'] = num(ref.at['robyn/national', 'train_contrib_err_media_median'], 1)
    n['googleRefMeridianError'] = num(ref.at['meridian/national', 'train_contrib_err_media_median'], 1)
    for k, v in pscr['practitioner'].value_counts().items():
        n[{'admitted': 'pracAdmitted', 'rejected': 'pracRejected', 'costly': 'pracCostly'}[k]] = v
    n['pracFits'] = len(pf)
    n['pracAccepted'] = int((pf['verdict'] == 'accepted').sum())
    n['pracStrictAccepted'] = int(pf['strict_accepted'].sum())
    changed = pscr[pscr['strict'] != pscr['practitioner']]
    n['pracChanged'] = len(changed)
    n['pracNewAdmitted'] = int((changed['practitioner'] == 'admitted').sum())
    n['pracNewCostly'] = int((changed['practitioner'] == 'costly').sum())
    n['pracNewFits'] = int(n['pracNewAdmitted'] * 10)
    w = d['within']
    n['withinCells'] = len(w)
    n['withinWorse'] = int((w['train_contrib_err_media_diff'] > 0).sum())
    n['withinPenalty'] = num(w['train_contrib_err_media_diff'].median(), 1)
    nm = w[~w['cell'].str.contains('/meridian/')]
    n['withinMape'], n['withinMapeCells'] = num(nm['test_mape_diff'].median(), 1, True), len(nm)
    n['withinRegret'] = num(w['alloc_regret_pct_diff'].median(), 2)
    # S1 and S2
    s1 = d['s1'][d['s1']['stage'] == 'eval']
    n['sOneFits'] = len(s1)
    n['sOneSame'] = int((s1['verdict_frozen_policy'] == s1.merge(ev[['cell', 'dataset', 'settings_variant', 'verdict']],
                                                                   on=['cell', 'dataset', 'settings_variant'], how='left')['verdict'].values).sum())
    n['sOneFrozen'] = int((s1['verdict_frozen_policy'] == 'accepted').sum())
    n['sOneHarmonized'] = int((s1['verdict_harmonized'] == 'accepted').sum())
    s2 = d['s2']
    n['sTwoContribLo'] = num(s2['train_contrib_err_media_diff_median'].min(), 1)
    n['sTwoContribHi'] = num(s2['train_contrib_err_media_diff_median'].max(), 1)
    n['sTwoBiasMax'] = num(s2['train_media_err_rel_diff_median'].max(), 1)
    n['sTwoMapeMax'] = num(s2['test_mape_diff_median'].abs().max(), 2)
    n['sTwoRegretMax'] = num(s2['alloc_regret_pct_diff_median'].abs().max(), 2)
    n['sTwoAccFrozen'] = int(s2['accepted_frozen'].sum())
    n['sTwoAccSTwo'] = int(s2['accepted_s2'].sum())
    s3 = d['s3']
    n['sThreeFits'] = int(s3['fits'].sum())
    n['sThreePaired'] = int(s3['paired_seeds'].sum())
    n['sThreeAccFrozen'] = int(s3['accepted_frozen'].sum())
    n['sThreeAccSThree'] = int(s3['accepted_s3'].sum())
    # Meta reference is reported apart: its two paired seeds move by far more than any other cell.
    meta3 = s3[s3['cell'] == 'meta/reference/meridian/national'].iloc[0]
    nine = s3[s3['cell'] != 'meta/reference/meridian/national']
    n['sThreeNine'] = len(nine)
    n['sThreeContribLo'] = num(nine['train_contrib_err_media_diff_median'].min(), 1, True)
    n['sThreeContribHi'] = num(nine['train_contrib_err_media_diff_median'].max(), 1, True)
    n['sThreeBiasLo'] = num(nine['train_media_err_rel_diff_median'].min(), 1, True)
    n['sThreeBiasHi'] = num(nine['train_media_err_rel_diff_median'].max(), 1, True)
    n['sThreeMapeMax'] = num(s3['test_mape_diff_median'].abs().max(), 2)
    n['sThreeRegretMax'] = num(nine['alloc_regret_pct_diff_median'].abs().max(), 2)
    n['sThreeMetaPaired'] = int(meta3['paired_seeds'])
    n['sThreeMetaContribFrozen'] = num(meta3['train_contrib_err_media_frozen_median'], 0)
    n['sThreeMetaContribSThree'] = num(meta3['train_contrib_err_media_s3_median'], 0)
    n['sThreeMetaRegret'] = num(meta3['alloc_regret_pct_diff_median'], 2, True)
    # per-seed direction over the seeds accepted in both runs
    f3 = pd.read_csv(SEN / 's3_fits.csv')
    f3 = f3[f3['verdict_frozen_policy'] == 'accepted']
    both = f3.merge(d['acc'][['dataset', 'configuration', 'train_contrib_err_media', 'train_media_err_rel', 'test_mape']],
                    on=['dataset', 'configuration'], suffixes=('_s3', '_f'))
    assert len(both) == n['sThreePaired'], (len(both), n['sThreePaired'])
    n['sThreeMapeFitLo'] = num((both['test_mape_s3'] - both['test_mape_f']).min(), 2, True)
    n['sThreeMapeFitHi'] = num((both['test_mape_s3'] - both['test_mape_f']).max(), 2, True)
    n['sThreeBiasFellN'] = int((both['train_media_err_rel_s3'] < both['train_media_err_rel_f']).sum())
    n['sThreeContribRoseN'] = int((both['train_contrib_err_media_s3'] > both['train_contrib_err_media_f']).sum())
    metaboth = both[both['dataset'].str.startswith('meta-reference')]
    n['sThreeMetaSeedLo'] = num(metaboth['train_contrib_err_media_s3'].min(), 0)
    n['sThreeMetaSeedHi'] = num(metaboth['train_contrib_err_media_s3'].max(), 0)
    # Meridian's geographic models (geo or per-product geo) on PyMC Labs data
    geo3 = s3[s3['cell'].str.startswith('pymclabs') & s3['cell'].str.contains('/geo$|/per_product_geo$')]
    assert len(geo3) == 3, geo3['cell'].tolist()
    n['sThreeGeoPlContribLo'] = num(geo3['train_contrib_err_media_diff_median'].min(), 1, True)
    n['sThreeGeoPlContribHi'] = num(geo3['train_contrib_err_media_diff_median'].max(), 1, True)
    n['sThreeGeoPlFrozenLo'] = num(geo3['train_contrib_err_media_frozen_median'].min(), 1)
    n['sThreeGeoPlFrozenHi'] = num(geo3['train_contrib_err_media_frozen_median'].max(), 1)
    n['sThreeGeoPlSThreeLo'] = num(geo3['train_contrib_err_media_s3_median'].min(), 1)
    n['sThreeGeoPlSThreeHi'] = num(geo3['train_contrib_err_media_s3_median'].max(), 1)
    n.update(tab_robyn_flag(d))
    s4 = d['s4']
    if len(s4):
        n['sFourFits'] = int(s4['fits'].sum())
        n['sFourCells'] = len(s4)
        n['sFourPaired'] = int(s4['paired_seeds'].sum())
        n['sFourAccFrozen'] = int(s4['accepted_frozen'].sum())
        n['sFourAccSFour'] = int(s4['accepted_s4'].sum())
        n['sFourNotConvFrozen'] = int(s4['not_converged_frozen'].sum())
        n['sFourNotConvSFour'] = int(s4['not_converged_s4'].sum())
        n['sFourConvFrozen'] = int(s4['converged_frozen'].sum())
        n['sFourConvSFour'] = int(s4['converged_s4'].sum())
        n['sFourUnknown'] = int(s4['unknown_frozen'].sum() + s4['unknown_s4'].sum())
        n['sFourTimeouts'] = int(s4['timeouts_s4'].sum() + s4['other_status_s4'].sum())
        n['sFourContribLo'] = num(s4['train_contrib_err_media_diff_median'].min(), 1, True)
        n['sFourContribHi'] = num(s4['train_contrib_err_media_diff_median'].max(), 1, True)
        n['sFourBiasLo'] = num(s4['train_media_err_rel_diff_median'].min(), 1, True)
        n['sFourBiasHi'] = num(s4['train_media_err_rel_diff_median'].max(), 1, True)
        n['sFourMapeMax'] = num(s4['test_mape_diff_median'].abs().max(), 2)
        n['sFourRegretMax'] = num(s4['alloc_regret_pct_diff_median'].abs().max(), 2)
        f4 = pd.read_csv(SEN / 's4_fits.csv')
        f4 = f4[f4['status'] == 'ok']
        fz = ev[(ev['platform'] == 'robyn') & (ev['verdict'] == 'accepted')]
        both4 = f4.merge(fz[['dataset', 'configuration', 'train_contrib_err_media', 'train_media_err_rel', 'test_mape', 'alloc_regret_pct', 'runtime_timed_min', 'native_not_converged']],
                         on=['dataset', 'configuration'], suffixes=('_s4', '_f'))
        n['sFourContribFitLo'] = num((both4['train_contrib_err_media_s4'] - both4['train_contrib_err_media_f']).min(), 1, True)
        n['sFourContribFitHi'] = num((both4['train_contrib_err_media_s4'] - both4['train_contrib_err_media_f']).max(), 1, True)
        n['sFourContribFellN'] = int((both4['train_contrib_err_media_s4'] < both4['train_contrib_err_media_f']).sum())
        n['sFourBiasFellN'] = int((both4['train_media_err_rel_s4'].abs() < both4['train_media_err_rel_f'].abs()).sum())
        # runtimes: only fits timed on AC power in both runs (D13), as everywhere else in the paper
        timed4 = both4[both4['runtime_timed_min_s4'].notna() & both4['runtime_timed_min_f'].notna()]
        n['sFourTimedN'] = len(timed4)
        n['sFourRuntimeFrozen'] = num(timed4['runtime_timed_min_f'].median(), 1)
        n['sFourRuntimeSFour'] = num(timed4['runtime_timed_min_s4'].median(), 1)
        n['sFourRuntimeRatio'] = num(timed4['runtime_timed_min_s4'].median() / timed4['runtime_timed_min_f'].median(), 1)
        n['sFourRuntimeFitLo'] = num((timed4['runtime_timed_min_s4'] / timed4['runtime_timed_min_f']).min(), 1)
        n['sFourRuntimeFitHi'] = num((timed4['runtime_timed_min_s4'] / timed4['runtime_timed_min_f']).max(), 1)
        n['sFourFlagChangedN'] = int((both4['native_not_converged_s4'].astype(bool) != both4['native_not_converged_f'].astype(bool)).sum()) if 'native_not_converged_f' in both4 else 0
        # per-cell medians by family and the per-fit extremes the text quotes
        cell4 = {r['cell'].split('/')[0]: r for _, r in s4.iterrows()}
        for fam, tag in (('google', 'Google'), ('meta', 'Meta'), ('pymclabs', 'Pl')):
            n[f'sFour{tag}Contrib'] = num(cell4[fam]['train_contrib_err_media_diff_median'], 1, True)
            n[f'sFour{tag}Regret'] = num(cell4[fam]['alloc_regret_pct_diff_median'], 2, True)
            n[f'sFour{tag}Mape'] = num(cell4[fam]['test_mape_diff_median'], 2, True)
        n['sFourMapeLo'] = num(s4['test_mape_diff_median'].min(), 2, True)
        n['sFourMapeHi'] = num(s4['test_mape_diff_median'].max(), 2, True)
        n['sFourMapeFellN'] = int((both4['test_mape_s4'] < both4['test_mape_f']).sum())
        n['sFourContribRoseN'] = int((both4['train_contrib_err_media_s4'] > both4['train_contrib_err_media_f']).sum())
        worst = both4.loc[(both4['train_contrib_err_media_s4'] - both4['train_contrib_err_media_f']).idxmax()]
        n['sFourWorstFrozen'] = num(worst['train_contrib_err_media_f'], 1)
        n['sFourWorstSFour'] = num(worst['train_contrib_err_media_s4'], 1)
        n['sFourWorstBiasFrozen'] = num(worst['train_media_err_rel_f'], 1, True)
        n['sFourWorstBiasSFour'] = num(worst['train_media_err_rel_s4'], 1, True)
        n['sFourRegretFitLo'] = num((both4['alloc_regret_pct_s4'] - both4['alloc_regret_pct_f']).min(), 1, True)
        n['sFourRegretFitHi'] = num((both4['alloc_regret_pct_s4'] - both4['alloc_regret_pct_f']).max(), 1, True)
        n.update(robyn_convergence(f4))
    # interpolation alone: optimize each product's TRUE curves sampled on the model grid, value the plan
    # exactly, and compare with the exact best plan on the same budget grid (the appendix on the common budget optimizer)
    from osstudy import allocation as al
    spec = study.scoring_allocation
    g, bounds, units = al.grid(spec['model_grid']), tuple(spec['bounds']), int(spec['budget_units'])
    loss = []
    for ds in study.datasets('eval'):
        for tr in al.responses(study, ds).values():
            curves = np.array([np.asarray(tr.channel_value(ci, g), float) for ci in range(len(tr.channels))])
            m_i = al.optimize(g, curves, tr.spend, bounds, units)
            unit, ks = al._levels(tr.spend, bounds, units)
            m_e = al._best_plan(tr.spend, unit, ks, {c: tr.channel_value(c, k * unit / tr.spend[c]) for c, k in ks.items()}, units)
            r_i, r_e = (float(v) for v in tr.value(np.vstack([m_i, m_e])).sum(axis=1))
            loss.append(100 * (r_e - r_i) / r_e)
    n['interpProducts'] = len(loss)
    n['interpLossMax'] = num(max(loss), 3)
    n.update(meta_collinearity(study.data_dir))
    n.update(google_collinearity(study.data_dir))
    corr = reference_collinearity(study.data_dir)
    for key in ('median', 'highest', 'highest_any'):      # the Limitations: Meta's media inputs are the most correlated in the study
        assert corr['meta'][key] > max(corr['google'][key], corr['pymclabs'][key]), (key, corr)
    assert corr['meta']['lowest_any'] > 0                 # every pair of Meta's channels is positively correlated: its highest pair is its strongest
    assert abs(corr['google']['lowest_any']) < 0.35 and corr['google']['highest_any'] < 0.35      # the Limitations: Google's are almost uncorrelated
    n.update(meta_media_variance(study.truth_dir))
    lines = ['% Generated by paper/build_assets.py from results/oss_laptop_v1/. Do not edit.']
    for k, v in n.items():
        assert re.fullmatch('[A-Za-z]+', k), k
        lines.append(f'\\newcommand{{\\{k}}}{{{v}}}')
    (OUT / 'numbers.tex').write_text('\n'.join(lines) + '\n')


def numbers_s5(d: dict, ties: pd.DataFrame, curv: pd.DataFrame) -> None:
    """Counts and statistics of S5 and of the response-curve shapes, appended to numbers.tex."""
    n = {}
    b, cv, s5bc, diag = d['s5b'], d['s5c'], d['s5bc'], d['diag']
    if len(cv):
        pg = cv[cv['configuration'] == 'pymc/geo']
        n['nCurvesPymcGeo'] = len(pg)
        n['nCurvesPymcGeoLinear'] = int(((pg['bend'] - 1).abs() < 0.01).sum())
        n['nCurvesPymcGeoFits'] = pg.groupby(['dataset', 'settings_variant']).ngroups
        n['bendPymcGeoMax'] = num((pg['bend'] - 1).abs().max(), 4)
        n['chordPymcGeoMax'] = num(pg['chord_excess_pct'].abs().max(), 3)
        for cfg_key, name in (('pymc/national', 'PymcNational'), ('meridian/national', 'MeridianNational'), ('robyn/national', 'RobynNational')):
            g = cv[(cv['configuration'] == cfg_key) & ~cv['zero']]
            n[f'bend{name}Lo'], n[f'bend{name}Hi'] = num(g['bend'].quantile(.1), 2), num(g['bend'].quantile(.9), 2)
            n[f'bend{name}Min'], n[f'bend{name}Max'] = num(g['bend'].min(), 2), num(g['bend'].max(), 2)
        for f in FAM:
            g = cv[cv['family'] == f]
            n[f'truthBend{f.capitalize()}'] = num(g.drop_duplicates(['dataset', 'product', 'channel'])['truth_bend'].median(), 2)
        rb = cv[cv['configuration'].str.startswith('robyn')]
        n['nRobynCurves'], n['nRobynCurvesZero'] = len(rb), int(rb['zero'].sum())
        n['nCurvesAll'] = len(cv)
    bname = {5: 'Frozen', 7: 'Seven', 8: 'Eight', 9: 'Nine'}          # macro names cannot hold digits
    if len(b):
        for f in FAM:
            for _, r in b[b['family'] == f].iterrows():
                k = f'{f.capitalize()}B{bname[int(round(r["lo"] * 10))]}'
                n[f'sFiveWorse{k}'] = num(r['worse_pct'], 0)
                n[f'sFiveRealized{k}'] = num(r['realized'], 1, True)
                n[f'sFiveEstimated{k}'] = num(r['estimated'], 1)
                n[f'sFiveAchievable{k}'] = num(r['achievable'], 1)
                n[f'sFiveMoved{k}'] = num(r['moved_share'], 1)
                n[f'sFiveRatio{k}'] = num(r['estimated'] / r['achievable'], 1) if r['achievable'] else '--'
    if len(d['s5common']):
        for _, r in d['s5common'][d['s5common']['family'] == 'meta'].iterrows():
            k = f'MetaCommonB{bname[int(round(r["lo"] * 10))]}'
            n[f'sFiveFits{k}'], n[f'sFiveRealized{k}'], n[f'sFiveWorse{k}'] = int(r['fits']), num(r['realized'], 1, True), num(r['worse_pct'], 0)
            n[f'sFiveEstimated{k}'], n[f'sFiveAchievable{k}'] = num(r['estimated'], 1), num(r['achievable'], 1)
    if len(d['s5excl']):
        e = d['s5excl']
        n['sFiveExclusions'] = len(e)
        n['sFiveOracleFailures'] = e.drop_duplicates(['dataset', 'product', 'lo', 'hi']).shape[0]
        n['sFiveExclusionDatasets'] = e['dataset'].nunique()
        n['sFiveExclusionFamilies'] = ', '.join(FAM[f] for f in FAM if f in set(e['cell'].str.split('/').str[0]))
        n['sFiveExclusionBounds'] = ', '.join(f'{lo:.1f} to {hi:.1f}' for lo, hi in sorted(set(zip(e['lo'], e['hi']))))
    if len(s5bc):
        for cfg_key, name in (('robyn/national', 'Robyn'), ('pymc/national', 'PymcNational'), ('pymc/geo', 'PymcGeo'), ('meridian/national', 'Meridian')):
            for _, r in s5bc[(s5bc['family'] == 'google') & (s5bc['configuration'] == cfg_key)].iterrows():
                k = f'Google{name}B{bname[int(round(r["lo"] * 10))]}'
                n[f'sFiveWorse{k}'] = num(r['worse_pct'], 0)
                n[f'sFiveMoved{k}'] = num(r['moved_share'], 1)
                n[f'sFiveRealized{k}'] = num(r['realized'], 1, True)
    if len(ties):
        g = ties[ties['family'] == 'google'].iloc[0]
        n['sFiveTieRobynGoogleRealizedFirst'], n['sFiveTieRobynGoogleRealizedNearest'] = num(g['realized_first'], 1, True), num(g['realized_nearest'], 1, True)
        n['sFiveTieRobynGoogleWorseFirst'], n['sFiveTieRobynGoogleWorseNearest'] = num(g['worse_pct_first'], 0), num(g['worse_pct_nearest'], 0)
        n['sFiveTieRobynGoogleRegretFirst'], n['sFiveTieRobynGoogleRegretNearest'] = num(g['regret_first'], 1), num(g['regret_nearest'], 1)
        n['sFiveTieRobynGoogleZero'] = int(g['zero_curves'])
        dr = (ties['regret_nearest'] - ties['regret_first']).abs().max()
        n['sFiveTieRegretMaxChange'] = num(dr, 1)
        n['sFiveTieRealizedMaxChange'] = num((ties['realized_nearest'] - ties['realized_first']).abs().max(), 1)
        # per fit: how many Robyn fits change plan under the other convention, and by how much (realized gain, points)
        s5 = d['s5bc'] if False else pd.read_csv(SEN / 's5_alloc_fits.csv')
        r = s5[(s5['lo'] == 0.5) & (s5['configuration'].str.startswith('robyn'))]
        a = r[r['tie'] == 'first'].set_index('dataset'); bb = r[r['tie'] == 'nearest'].set_index('dataset')
        ch = (bb['alloc_gain_realized_pct'] - a['alloc_gain_realized_pct'])
        for f in FAM:
            x = ch[a['family'] == f]
            n[f'sFiveTieFitsChanged{f.capitalize()}'] = int((x.abs() > 1e-9).sum())
            n[f'sFiveTieFits{f.capitalize()}'] = len(x)
            n[f'sFiveTieFitMaxChange{f.capitalize()}'] = num(x.abs().max(), 1)
    if diag.get('variants'):
        v = diag['variants']
        def rng(name):
            l = v[name]['saturation_lam']
            return num(min(l['mean']), 2), num(max(l['mean']), 2)
        for name, key in (('study', 'Study'), ('per_geo_scaling', 'PerGeoScaling'), ('per_cell', 'PerCell'), ('shared', 'Shared'),
                          ('two_geos', 'TwoGeos'), ('national', 'National')):
            if name in v:
                n[f'diagLam{key}Lo'], n[f'diagLam{key}Hi'] = rng(name)
                n[f'diagLam{key}SdLo'], n[f'diagLam{key}SdHi'] = num(min(v[name]['saturation_lam']['sd']), 2), num(max(v[name]['saturation_lam']['sd']), 2)
        n['diagLamStudyUbMax'] = num(max(v['study']['saturation_lam']['eti89_ub']), 2) if 'study' in v else '--'
        if all(k in v for k in ('study', 'lam_near_3', 'lam_near_1')):
            s, t3, t1 = v['study']['in_sample'], v['lam_near_3']['in_sample'], v['lam_near_1']['in_sample']
            n['diagRmseStudy'] = num(s['rmse'] / 1000, 0)
            n['diagRmseChangeThreePct'] = num(100 * (t3['rmse'] - s['rmse']) / s['rmse'], 2, True)
            n['diagRmseChangeOnePct'] = num(100 * (t1['rmse'] - s['rmse']) / s['rmse'], 2, True)
            n['diagMapeStudy'], n['diagMapeThree'], n['diagMapeOne'] = num(s['mape_pct'], 2), num(t3['mape_pct'], 2), num(t1['mape_pct'], 2)
            if s['mean_log_likelihood_sum'] is not None and t3['mean_log_likelihood_sum'] is not None:
                n['diagLoglikDiffThree'] = num(s['mean_log_likelihood_sum'] - t3['mean_log_likelihood_sum'], 1)
                n['diagLoglikDiffOne'] = num(s['mean_log_likelihood_sum'] - t1['mean_log_likelihood_sum'], 1)
            n['diagObs'] = s['observations']
        n['diagRhatMax'] = num(max(x['convergence']['rhat_max'] for x in v.values()), 3)
        n['diagEssMin'] = num(min(x['convergence']['ess_bulk_min'] for x in v.values()), 0)
        n['diagDivergences'] = int(sum(x['convergence']['divergences'] for x in v.values()))
        n['diagSeconds'] = num(sum(x['seconds'] for x in v.values()) / 60, 0)
        n['diagVariants'] = len(v)
        n['diagDataset'] = tex_escape(diag.get('dataset', ''))
        for name, key in (('study', 'Geo'), ('national', 'National')):
            if name in v:
                n[f'diag{key}FrozenVariant'] = {'base': 'base settings', 'repair': 'repaired configuration, 2,000 kept draws'}.get(v[name].get('frozen_settings_variant'), '--')
                n[f'diag{key}FrozenVerdict'] = v[name].get('frozen_verdict', '--')
                n[f'diag{key}Draws'] = f"{int(v[name]['sampler']['draws']):,}"
        failing = [k for k, x in v.items() if x['convergence']['rhat_max'] > 1.01 or x['convergence']['ess_bulk_min'] < 400
                   or x['convergence']['ess_tail_min'] < 400 or x['convergence']['divergences'] > 0]   # the strict acceptance rule
        n['diagFailingVariants'] = len(failing)
        if 'per_geo_scaling' in v:
            n['diagPerGeoScalingRhat'] = num(v['per_geo_scaling']['convergence']['rhat_max'], 2)
            n['diagPerGeoScalingEss'] = num(v['per_geo_scaling']['convergence']['ess_bulk_min'], 0)
        n['diagDivergentVariants'] = ', '.join(k.replace('_', ' ') for k, x in v.items() if x['convergence']['divergences'] > 0) or 'none'
    if len(d['tmr']):      # scripts/true_marginal_returns.py: the true marginal returns at the existing plan (D21)
        t = d['tmr'].set_index('family')
        n['nMarginalDatasets'] = int(t['datasets'].sum())
        n['nMarginalDatasetProducts'] = int(t['dataset_products'].sum())
        for f in FAM:
            k = f.capitalize()
            n[f'margCv{k}'] = num(t.loc[f, 'marginal_cv_median'], 2)
            n[f'margCv{k}Lo'], n[f'margCv{k}Hi'] = num(t.loc[f, 'marginal_cv_p10'], 2), num(t.loc[f, 'marginal_cv_p90'], 2)
            n[f'margMaxMin{k}'] = num(t.loc[f, 'marginal_max_over_min_median'], 1)
            n[f'oracleAtBound{k}'] = num(100 * t.loc[f, 'oracle_at_bound_share_median'], 0)
            n[f'achievableTruth{k}'] = num(t.loc[f, 'achievable_pct_median'], 1)
    with open(OUT / 'numbers.tex', 'a') as f:
        for k, v in n.items():
            f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')


def lowest_error(ev: pd.DataFrame, members: list, verdict: str = 'verdict') -> pd.DataFrame:
    """Per family and profile with a common accepted subset of `members`: the common seeds and, per
    member, the seeds on which it has the lowest contribution error."""
    rows = []
    ok = ev[(ev[verdict] == 'accepted') & ev['configuration'].isin(members)]
    for (fam, prof), sub in ok.groupby(['family', 'profile'], sort=False):
        seeds = [set(sub.loc[sub['configuration'] == m, 'seed_index']) for m in members]
        common = sorted(set.intersection(*seeds)) if all(seeds) else []
        if not common:
            continue
        on = sub[sub['seed_index'].isin(common)].pivot(index='seed_index', columns='configuration', values='train_contrib_err_media')
        won = on.idxmin(axis=1).value_counts().to_dict()
        rows.append({'family': fam, 'profile': prof, 'n': len(common), **{m.split('/')[0]: int(won.get(m, 0)) for m in members}})
    return pd.DataFrame(rows)


def numbers_revision(d: dict, alloc: pd.DataFrame, spend: pd.DataFrame, planned: pd.DataFrame) -> None:
    """Counts of the revision's reporting (decisions.md D40), appended to numbers.tex."""
    n, f = {}, d['ifits']
    n['interFits'] = len(f)
    n['interStrict'], n['interAccepted'] = int(f['strict_accepted'].sum()), int((f['verdict'] == 'accepted').sum())
    n['interPrac'] = int((f['verdict_practitioner_rule'] == 'accepted').sum())
    n['interAdded'] = n['interAccepted'] - n['interStrict']
    strict = lowest_error(d['acc'], NATIONAL)                 # the frozen evaluation, as the national comparison table
    nat, geo = lowest_error(f, NATIONAL), lowest_error(f, ['meridian/geo', 'pymc/geo'])
    n['natCellsStrict'], n['natSeedsStrict'] = len(strict), int(strict['n'].sum())
    n['natCellsInter'], n['natSeedsInter'] = len(nat), int(nat['n'].sum())
    n['geoCellsInter'], n['geoSeedsInter'] = len(geo), int(geo['n'].sum())
    # Section 5.3 (decisions.md D52): the common seeds of the two comparisons under each convergence standard
    gmem = ['meridian/geo', 'pymc/geo']
    assert lowest_error(d['acc'], gmem).empty                 # the text: the strict standard leaves no geographic comparison
    pnat, pgeo = lowest_error(f, NATIONAL, 'verdict_practitioner_rule'), lowest_error(f, gmem, 'verdict_practitioner_rule')
    n['natSeedsPrac'], n['geoSeedsPrac'] = int(pnat['n'].sum()), int(pgeo['n'].sum())
    for tab, first, total in ((d['pnat'], NATIONAL[0], n['natSeedsPrac']), (d['pgeo'], gmem[0], n['geoSeedsPrac'])):
        assert int(tab.loc[tab['configuration'] == first, 'common_subset'].sum()) == total      # as the practitioner standard's two tables
    assert n['natSeedsStrict'] < n['natSeedsInter'] < n['natSeedsPrac'] and 0 < n['geoSeedsInter'] < n['geoSeedsPrac']
    for fam in ('pymclabs', 'google'):
        g = nat[nat['family'] == fam]
        k = fam.capitalize()
        n[f'interNatSeeds{k}'] = int(g['n'].sum())
        for plat, name in (('meridian', 'Meridian'), ('pymc', 'Pymc'), ('robyn', 'Robyn')):
            n[f'interNatLowest{k}{name}'] = int(g[plat].sum())
    assert 'meta' not in set(nat['family'])                   # the text says no Meta cell has all three platforms
    for fam in FAM:
        g = geo[geo['family'] == fam]
        k = fam.capitalize()
        n[f'interGeoSeeds{k}'], n[f'interGeoLowest{k}Meridian'], n[f'interGeoLowest{k}Pymc'] = int(g['n'].sum()), int(g['meridian'].sum()), int(g['pymc'].sum())
    n.update(numbers_stage2(d))
    n.update(numbers_second(d, alloc, spend, planned))
    with open(OUT / 'numbers.tex', 'a') as fh:
        for k, v in n.items():
            fh.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
    lowest_error(f, NATIONAL).assign(group='national').to_csv(OUT / 'intermediate_lowest_error.csv', index=False)


PS_CELLS = {'pymclabs/media16/meridian/national': 'Pymclabs', 'google/media16/meridian/national': 'Google',
            'meta/reference/meridian/national': 'Meta'}
PS_SETTINGS = {'m40_s20': 'Default', 'm20_s20': 'MeanLow', 'm60_s20': 'MeanHigh', 'm40_s10': 'Narrow', 'm40_s40': 'Wide'}


def numbers_prior_sensitivity(d: dict) -> dict:
    """Numbers of the prior sensitivity (decisions.md D38, D41): \\ps<Cell><Setting><Quantity> and totals."""
    t, f, o, n = d['psens'], d['psfits'], d['psorder'], {}
    if t.empty or o.empty:
        return n
    check = json.loads((RES / 'revision' / 'prior_baseline_verification.json').read_text())
    assert check['passed'] and not check['missing'] and check['largest_rel_dev'] == 0.0      # the text says "exactly"
    v = f[f['setting'] != 'frozen']
    n['priorSensFits'], n['priorSensBaselineFits'] = len(v), int((v['setting'] == PRIOR_ORDER[0]).sum())
    n['priorSensCellFits'] = int(v.groupby('setting').size().iloc[0])
    assert (v.groupby(['cell', 'setting']).size() == 10).all() and (v['status'] == 'ok').all()
    for s, key in PS_SETTINGS.items():
        n[f'priorSens{key}Accepted'] = int((v.loc[v['setting'] == s, 'verdict'] == 'accepted').sum())
    div = v[v['verdict'] != 'accepted']
    for s, key in (('m20_s20', 'MeanLow'), ('m40_s40', 'Wide')):
        g = div[div['setting'] == s]
        n[f'priorSens{key}Rejected'], n[f'priorSens{key}Divergent'] = len(g), int((g['divergences'] > 0).sum())
    for s, key in (('m20_s20', 'Down'), ('m60_s20', 'Up')):
        g = t[t['setting'] == s]['estimated_share_diff_median'].abs()
        n[f'priorSens{key}Lo'], n[f'priorSens{key}Hi'] = num(g.min(), 1), num(g.max(), 1)
    for s, key in PS_SETTINGS.items():
        if s != PRIOR_ORDER[0]:
            g = t[t['setting'] == s]
            n[f'priorSens{key}Pairs'] = int(g['accepted_pairs'].sum())
            if int(g['accepted_pairs'].sum()):
                med = g.loc[g['accepted_pairs'] > 0, 'estimated_share_diff_accepted_median'].abs()
                n[f'priorSens{key}PairsLo'], n[f'priorSens{key}PairsHi'] = num(med.min(), 1), num(med.max(), 1)
    n['priorSensMeanLowDivLo'], n['priorSensMeanLowDivHi'] = (num(t.loc[t['setting'] == 'm20_s20', 'divergences_median'].min(), 0),
                                                              num(t.loc[t['setting'] == 'm20_s20', 'divergences_median'].max(), 0))
    base = v[v['setting'] == PRIOR_ORDER[0]].set_index(['cell', 'dataset'])['estimated_share']
    for cell, ck in PS_CELLS.items():
        for s, sk in PS_SETTINGS.items():
            r = t[(t['cell'] == cell) & (t['setting'] == s)].iloc[0]
            k = f'ps{ck}{sk}'
            n[f'{k}Share'], n[f'{k}Bias'] = num(r['estimated_share_median'], 0), num(abs(r['train_media_err_median']), 1)
            n[f'{k}Err'], n[f'{k}ErrMedia'] = num(r['train_contrib_err_kpi_median'], 1), num(r['train_contrib_err_media_median'], 0)
            n[f'{k}Times'] = num(r['estimated_share_median'] / r['true_share'], 1)
            n[f'{k}Misalloc'], n[f'{k}Accepted'] = num(r['train_misallocation_median'], 1), int(r['accepted'])
            g = o[(o['cell'] == cell) & (o['setting'] == s)].set_index('other')
            n[f'{k}BelowZero'], n[f'{k}AboveZero'] = int(g['meridian_below_100'].iloc[0]), int(g['meridian_fits'].iloc[0] - g['meridian_below_100'].iloc[0])
            for other, ok in (('pymc/national', 'Pymc'), ('robyn/national', 'Robyn')):
                if int(g.loc[other, 'datasets']):
                    n[f'{k}Below{ok}'] = int(g.loc[other, 'meridian_lower'])
                    n[f'{k}Above{ok}'] = int(g.loc[other, 'datasets'] - g.loc[other, 'meridian_lower'])
            if s != PRIOR_ORDER[0]:
                n[f'{k}Pairs'] = int(r['accepted_pairs'])
                if int(r['accepted_pairs']):
                    n[f'{k}PairsLo'], n[f'{k}PairsHi'] = num(abs(r['estimated_share_diff_accepted_min']), 1), num(abs(r['estimated_share_diff_accepted_max']), 1)
                diff = v[(v['cell'] == cell) & (v['setting'] == s)].set_index(['cell', 'dataset'])['estimated_share'] - base
                diff = diff.dropna()
                n[f'{k}SameDirection'] = int((np.sign(diff) == np.sign(diff.median())).sum())
        n[f'ps{ck}True'] = num(t[t['cell'] == cell]['true_share'].iloc[0], 0)
        g = t[(t['cell'] == cell) & (t['setting'] != 'frozen')]
        n[f'ps{ck}MisallocLo'], n[f'ps{ck}MisallocHi'] = num(g['train_misallocation_median'].min(), 1), num(g['train_misallocation_median'].max(), 1)
        n[f'ps{ck}ErrLo'], n[f'ps{ck}ErrHi'] = num(g['train_contrib_err_kpi_median'].min(), 1), num(g['train_contrib_err_kpi_median'].max(), 1)
        for ok in ('Pymc', 'Robyn'):
            keys = [f'ps{ck}{sk}Above{ok}' for sk in PS_SETTINGS.values()]
            if all(x in n for x in keys):
                n[f'ps{ck}Above{ok}Min'], n[f'ps{ck}Below{ok}Min'] = min(n[x] for x in keys), min(n[x.replace('Above', 'Below')] for x in keys)
    return n


def numbers_stage2(d: dict) -> dict:
    """Numbers of the revision's fits (decisions.md D37 to D39) that the text quotes."""
    n = {}
    pp = d['ppred']
    if len(pp):
        mer, pym = pp[pp['platform'] == 'meridian'], pp[pp['platform'] == 'pymc']
        n['priorRuns'], n['priorDraws'] = len(pp), big(pp['draws'].iloc[0])
        n['priorMeridianMeanLo'], n['priorMeridianMeanHi'] = num(mer['prior_share_mean'].min(), 0), num(mer['prior_share_mean'].max(), 0)
        n['priorMeridianLow'], n['priorMeridianHigh'] = num(mer['prior_share_q05'].min(), 0), num(mer['prior_share_q95'].max(), 0)
        n['priorPymcTimesLo'], n['priorPymcTimesHi'] = num(pym['prior_share_mean'].min() / 100, 0), num(pym['prior_share_mean'].max() / 100, 0)
        for fam in FAM:
            g = pp[pp['family'] == fam]['true_share']
            n[f'trueShare{fam.capitalize()}Lo'], n[f'trueShare{fam.capitalize()}Hi'] = num(g.min(), 0), num(g.max(), 0)
    sf, sd, ss = d['seedfits'], d['seedsd'], d['seeds']
    if len(sf):
        kpi, mis = 'train_contrib_err_kpi', 'train_misallocation'
        n['seedFits'], n['seedNew'] = len(sf), int(((sf['fitting_seed'] > 1) | (sf['seed1_source'] == 'new')).sum())
        n['seedDatasets'], n['seedVaried'] = len(sd), int(sd['verdicts_differ'].sum())
        n['seedVariedMaxRange'] = num(sd.loc[sd['verdicts_differ'], f'{kpi}_range'].max(), 1)
        plat = ss['cell'].str.split('/').str[2]
        stuck = ss['cell'] == 'meta/reference/pymc/national'          # no seed mixed (the text reports it apart)
        for key, g in (('Meridian', ss[plat == 'meridian']), ('Pymc', ss[(plat == 'pymc') & ~stuck]), ('Robyn', ss[plat == 'robyn'])):
            n[f'seed{key}WithinLo'], n[f'seed{key}WithinHi'] = num(g[f'{kpi}_within_median_range'].min(), 1), num(g[f'{kpi}_within_median_range'].max(), 1)
            n[f'seed{key}BetweenLo'], n[f'seed{key}BetweenHi'] = num(g[f'{kpi}_between_range'].min(), 1), num(g[f'{kpi}_between_range'].max(), 1)
            n[f'seed{key}MisLo'], n[f'seed{key}MisHi'] = num(g[f'{mis}_within_median_range'].min(), 1), num(g[f'{mis}_within_median_range'].max(), 1)
        mixed = ss[(plat != 'robyn') & ~stuck]
        n['seedBayesWithinLo'], n['seedBayesWithinHi'] = num(mixed[f'{kpi}_within_median_range'].min(), 1), num(mixed[f'{kpi}_within_median_range'].max(), 1)
        g = sf[sf['cell'] == 'meta/reference/pymc/national']
        n['seedStuckRhatLo'], n['seedStuckRhatHi'] = num(g['rhat_max'].min(), 2), num(g['rhat_max'].max(), 2)
        n['seedStuckErrLo'], n['seedStuckErrHi'] = num(g[kpi].min(), 0), num(g[kpi].max(), 0)
        n['seedStuckAccepted'] = int((g['verdict'] == 'accepted').sum())
        share = d['ppred'][(d['ppred']['family'] == 'meta') & (d['ppred']['profile'] == 'reference')]['true_share'].iloc[0]
        truth = pd.read_csv(RES / 'revision' / 'prior_sensitivity_fits.csv').drop_duplicates('dataset').set_index('dataset')['true_share']
        est = g['train_media_err'] + g['dataset'].map(truth)        # estimated total media share, % of sales
        assert est.notna().all() and abs(share - truth[g['dataset'].iloc[0]]) < 1e-6
        n['seedStuckFits'], n['seedStuckOver'] = len(g), int((est > 100).sum())
        n['seedStuckShareLo'] = num(est.min(), 0)
        g = sd[sd['cell'] == 'meta/reference/robyn/national']
        wide = g.loc[g[f'{mis}_range'].idxmax()]
        n['seedRobynMetaMisLo'], n['seedRobynMetaMisHi'] = num(wide[f'{mis}_min'], 0), num(wide[f'{mis}_max'], 0)
        r = ss[ss['cell'] == 'meta/reference/robyn/national'].iloc[0]
        n['seedRobynMetaWithin'], n['seedRobynMetaBetween'] = num(r[f'{kpi}_within_median_range'], 1), num(r[f'{kpi}_between_range'], 1)
        n['seedRobynAccepted'] = int(ss.loc[plat == 'robyn', 'accepted'].sum())
        n['seedRobynFits'] = int(ss.loc[plat == 'robyn', 'fits'].sum())
    n.update(numbers_prior_sensitivity(d))
    # Meta data, accepted fits of the two configurations with fits on every profile: how often the total was
    # closer to the truth than an estimate of zero (|bias| < 100%), and the split across channels (the finding on Meta's generator)
    meta = d['acc'][d['acc']['family'] == 'meta']
    both = []
    for conf, key in (('pymc/geo', 'Pymc'), ('robyn/national', 'Robyn')):
        g = meta[meta['configuration'] == conf]
        assert g.groupby('profile').size().tolist() == [10, 10, 10], conf
        both.append(g)
        n[f'metaFits{key}'], n[f'metaCloser{key}'] = len(g), int((g['train_media_err_rel'].abs() < 100).sum())
        n[f'metaBelow{key}'] = int((g['train_contrib_err_media'] < 100).sum())
        mis, bias = g.groupby('profile')['train_misallocation'].median(), g.groupby('profile')['train_media_err_rel'].median()
        n[f'metaMis{key}Lo'], n[f'metaMis{key}Hi'] = num(mis.min(), 0), num(mis.max(), 0)
        n[f'metaBias{key}Lo'], n[f'metaBias{key}Hi'] = num(bias.min(), 0), num(bias.max(), 0)
    g = pd.concat(both)
    n['metaFitsBoth'], n['metaCloserBoth'] = len(g), int((g['train_media_err_rel'].abs() < 100).sum())
    mis = g.groupby(['configuration', 'profile'])['train_misallocation'].median()
    n['metaMisBothLo'], n['metaMisBothHi'] = num(mis.min(), 0), num(mis.max(), 0)
    mc = mc_error_rows(d)
    for _, r in mc.iterrows():
        k = f"mc{r['kind'].capitalize()}{r['platform'].capitalize()}"
        n[f'{k}Fits'], n[f'{k}SalesMedian'], n[f'{k}SalesMax'] = int(r['fits']), num(r['sales_median'], 2), num(r['sales_max'], 1)
        n[f'{k}MediaMedian'], n[f'{k}MediaMax'] = num(r['media_median'], 1), num(r['media_max'], 0)
    ap = d['mcapprox']
    if len(ap):
        worst = ap.loc[ap['approx_pts_sales'].idxmax()]
        assert worst['platform'] == 'pymc' and worst['train_contrib_err_media'] > 300      # the text describes this fit
        n['mcApproxWorstError'] = num(worst['train_contrib_err_media'], 0)
    ex = d['mcexact']
    if len(ex):
        acc = ex[ex['verdict'] == 'accepted']
        n['mcExactAll'], n['mcExactAccepted'] = len(ex), len(acc)
        n['mcExactBaseline'] = int((acc['tree'] == 'prior_m40_s20').sum())      # these reproduce frozen fits exactly (D38)
        for key, col in (('Totals', 'approx_over_exact_totals_ess'), ('Fit', 'approx_over_exact_fit_ess')):
            g = acc.dropna(subset=[f'{col}_median'])
            n[f'mcCheck{key}Fits'] = len(g)
            n[f'mcCheck{key}Median'], n[f'mcCheck{key}Lo'], n[f'mcCheck{key}Hi'] = (num(g[f'{col}_median'].median(), 1), num(g[f'{col}_min'].min(), 1),
                                                                                  num(g[f'{col}_max'].max(), 1))
    st = d['mcstored']
    if len(st):
        ev = d['ev'].copy()
        ev['fit'] = [f"{c.split('/', 2)[2]}{'' if v == 'base' else '+' + v}@{ds}" for c, v, ds in zip(ev['cell'], ev['settings_variant'], ev['dataset'])]
        m = st.merge(ev.loc[ev['verdict'] == 'accepted', ['fit']], on='fit')
        for key, g in (('Meridian', m[m['source'].str.startswith('S1')]), ('Pymc', m[m['source'].str.startswith('S6')])):
            n[f'mcStored{key}Fits'], n[f'mcStored{key}Rhat'] = len(g), num(g['totals_rhat_max'].max(), 3)
            n[f'mcStored{key}Ess'] = big(min(g['totals_ess_bulk_min'].min(), g['totals_ess_tail_min'].min()))
    h = d['revhours']
    if len(h):
        first = h[h['tree'].str.startswith('first revision')]      # the fits of D37 to D39; D44's hours are reported apart (numbers_second)
        n['revHours'] = num((first if len(first) else h[h['tree'] == 'total'])['hours'].iloc[0], 2)
    return n


def _key(configuration: str) -> str:
    return ''.join(w.capitalize() for w in configuration.replace('/', '_').split('_'))


PER_CAPITA = RES / 'exploration' / 'pymc_geo_per_capita'      # decisions.md D72: a tree of its own, with its own ledger


def per_capita_hours() -> float:
    """Machine-hours of the per-capita test of PyMC-Marketing's geographic model (decisions.md D72): every run on its own ledger."""
    ledger = [json.loads(line) for line in (PER_CAPITA / RES.name / 'ledger.jsonl').read_text().splitlines() if line.strip()]
    kinds = [e['kind'] for e in ledger]
    assert (kinds.count('development'), kinds.count('exploration'), len(ledger)) == (3, 10, 13), kinds      # the record: one development attempt, two verifications, ten refits
    return sum(e['seconds'] for e in ledger) / 3600.0


def numbers_per_capita(pm: dict) -> dict:
    """Numbers of the exploratory per-capita test (decisions.md D72, D73; Section 8.2, Appendix A item 32 and the record).
    pm: the numbers of the pooling test (D44). The test's own table repeats two of its settings, and has to agree with it."""
    from osstudy import sensitivity
    f = pd.read_csv(PER_CAPITA / 'fits.csv')
    s = json.loads((PER_CAPITA / 'summary.json').read_text())
    for setting, key in (('shared_shape', 'pmGoogleGeoShared'), ('per_cell', 'pmGoogleGeoPerGeo')):
        h = f[f['setting'] == setting]
        assert (len(h), int((h['verdict'] == 'accepted').sum())) == (pm[f'{key}Fits'], pm[f'{key}Accepted']), setting
        assert (num(h['bend_median'].median(), 2), num(h['train_contrib_err_media'].median(), 0), num(h['estimated_share'].median(), 0)) == (
            pm[f'{key}Bend'], pm[f'{key}ErrMedia'], pm[f'{key}Share']), setting
    g = f[f['setting'] == 'per_capita'].set_index('dataset')
    assert len(g) == 10 and (g['status'] == 'ok').all() and set(g['cell']) == {'google/reference/pymc/geo'} and sorted(g['seed_index']) == list(range(1, 11))
    assert s['reading'] == 'not supported' and s['verifications_passed'] == {'before': True, 'after': True}
    for when in ('before', 'after'):      # the two records themselves, and not the summary's word for them (D74)
        v = json.loads((PER_CAPITA / f'verify_option_off_{when}_the_fits.json').read_text())['verification']
        assert v['when'] == f'{when} the fits' and v['passed'] and v['comparison']['identical'] and v['fitted_equal'] and v['curves_equal'], when
    # every curve of the ten stored refits, by the statistic of the finding on straight-line curves
    bends = {}
    for key in g.index:
        resp = json.loads((PER_CAPITA / RES.name / 'fits/eval/google/reference/pymc__geo' / f'{key}.json').read_text())['engine']['response']
        grid = np.asarray(resp['grid'], float)
        idx = [int(np.flatnonzero(np.isclose(grid, m))[0]) for m in sensitivity.S5_MULTIPLIERS]
        bends[key] = sorted(sensitivity._curve_bend(np.asarray(c['values'], float)[idx]) for c in resp['curves'])
        assert len(bends[key]) == 8 and np.isclose(np.median(bends[key]), g.loc[key, 'bend_median'])
    k, n = 'pmGoogleGeoPerCapita', {}
    assert {num(b, 2) for b in g['bend_median']} == {'1.00'}      # the record: "The median bend was 1.00 in every refit"
    n[f'{k}Bend'], n[f'{k}BendLo'], n[f'{k}BendHi'] = '1.00', num(g['bend_median'].min(), 4), num(g['bend_median'].max(), 4)
    n[f'{k}MedianLo'], n[f'{k}MedianHi'] = num(g['bend_median'].min(), 3), num(g['bend_median'].max(), 3)      # Section 8.2: "between ... and ... in every refit"
    assert n[f'{k}MedianLo'] < n[f'{k}MedianHi'] == '1.000'
    acc, rest = g[g['verdict'] == 'accepted'], g[g['verdict'] != 'accepted']
    assert (len(acc), len(rest), pm['pmGoogleGeoSharedAccepted']) == (9, 1, 7)      # the text: "Nine refits met the strict convergence standard"; the record: "against seven"
    curves = [b for key in acc.index for b in bends[key]]
    n[f'{k}Curves'], n[f'{k}CurvesLo'], n[f'{k}CurvesHi'] = len(curves), num(min(curves), 3), num(max(curves), 3)
    assert n[f'{k}Curves'] == 72
    odd = bends[rest.index[0]]
    assert odd[0] < 0.95 and odd[1] > 0.99 and rest['rhat_max'].iloc[0] >= 1.2      # Section 8.2 and the record: one of its eight curves bent, and its chains disagreed
    assert (rest.index[0], int(rest['seed_index'].iloc[0])) == ('google-reference-e06', 6)      # the record: "the sixth evaluation dataset"
    n[f'{k}OneCurve'], n[f'{k}Rhat'] = num(odd[0], 2), num(rest['rhat_max'].iloc[0], 2)
    shared = f[f['setting'] == 'shared_shape'].set_index('dataset')
    miss = shared[shared['verdict'] != 'accepted']
    assert len(miss) == 3 and (g.loc[miss.index, 'verdict'] == 'accepted').all() and shared.loc[rest.index[0], 'verdict'] == 'accepted'
    assert (miss['rhat_max'] > 1.01).all() and int((miss['ess_tail_min'] < 400).sum()) == 1 and (miss['ess_bulk_min'] >= 400).all()      # the record: "one of them also short on tail ESS"
    n[f'{k}MissRhatLo'], n[f'{k}MissRhatHi'] = num(miss['rhat_max'].min(), 3), num(miss['rhat_max'].max(), 3)
    n[f'{k}ErrMedia'], n[f'{k}Share'] = num(g['train_contrib_err_media'].median(), 0), num(g['estimated_share'].median(), 0)
    assert n[f'{k}ErrMedia'] == pm['pmGoogleGeoSharedErrMedia']      # the text: "with and without the division"
    assert num(g['true_share'].median(), 0) == pm['pmGoogleGeoTrue'] and int((g['alloc_gain_realized_pct'] < 0).sum()) == 10      # the record: "all ten plans"
    n[f'{k}Minutes'], n[f'{k}Hours'] = num(per_capita_hours() * 60, 1), num(per_capita_hours(), 1)
    return n


OFF_LEDGER_MIN = 5 + 29 + 170 + 10      # the exploratory refits behind the findings on bias and on the straight-line curves, the 56 refits of Appendix A, item 19 (reported with the sensitivity analyses), and the later check of their draws (D66)
ALLOWANCE_USED_H = 65.5            # the frozen study and the sensitivity analyses S1 to S5 (D37)


def numbers_second(d: dict, alloc: pd.DataFrame, spend: pd.DataFrame, planned: pd.DataFrame) -> dict:
    """Numbers of the second revision's reporting from the stored results (decisions.md D43)."""
    n = {}
    rt = d['rejtot']
    r = rt[rt['verdict'] != 'accepted']
    ok = r['totals_meet_strict'].astype(bool)
    n['rejFits'], n['rejTotalsOk'], n['rejTotalsNot'] = len(r), int(ok.sum()), int((~ok).sum())
    n['rejTotalsOkNoDiv'] = int((ok & (r['divergences'] == 0)).sum())
    n['rejPymcFits'] = int(((d['ev']['platform'] == 'pymc') & (d['ev']['verdict'] != 'accepted')).sum())
    n['rejRhat'], n['rejEss'] = num(r['totals_rhat_max'].max(), 3), big(min(r['totals_ess_bulk_min'].min(), r['totals_ess_tail_min'].min()))
    failing = r['failing_variables'].fillna('').str.split(';').map(set)
    time = {'knot_values', 'mu_t'}
    n['rejTimeOnly'], n['rejTimeAny'] = int(failing.map(lambda s: bool(s & time) and s <= time).sum()), int(failing.map(lambda s: bool(s & time)).sum())
    n['rejDivOnly'] = int(failing.map(lambda s: not (s - {''})).sum())      # no monitored quantity fails: rejected on divergent transitions alone
    n['rejAlsoOther'] = n['rejFits'] - n['rejTimeOnly'] - n['rejDivOnly']
    assert (r.loc[failing.map(lambda s: not (s - {''})), 'divergences'] > 0).all()
    n['monitoredLo'], n['monitoredHi'] = int(rt['monitored_scalars_model_min'].min()), int(rt['monitored_scalars_model_max'].max())
    bad = r[~ok].set_index('cell')
    assert list(bad.index) == ['meta/reference/meridian/national', 'pymclabs/geo16/meridian/national']      # the text names these two
    m, q = bad.iloc[0], bad.iloc[1]
    n['rejMetaRhat'], n['rejMetaEss'] = num(m['totals_rhat_max'], 3), big(min(m['totals_ess_bulk_min'], m['totals_ess_tail_min']))
    assert q['totals_rhat_max'] <= 1.01
    n['rejPymclabsEss'] = big(min(q['totals_ess_bulk_min'], q['totals_ess_tail_min']))
    # the screen
    sc = d['sc']
    dev = sc[(sc['stage'] == 'dev') & (sc['platform'] != 'robyn') & (sc['settings_variant'] == 'base')]
    cells = dev.groupby('cell').agg(pilots=('dataset', 'size'), rejected=('verdict', lambda v: bool((v != 'accepted').any())))
    rej = cells[cells['rejected']]
    n['screenBayesCells'], n['screenBaseRejected'], n['screenOnePilot'] = len(cells), len(rej), int((rej['pilots'] == 1).sum())
    assert (cells.loc[~cells['rejected'], 'pilots'] == 2).all()
    share = d['ev'][d['ev']['platform'] != 'robyn'].groupby('cell')['verdict'].apply(lambda v: (v == 'accepted').mean())
    n['admittedBayes'], n['admittedHalf'] = len(share), int((share <= 0.5).sum())
    # the spend-share baseline
    base = d['ssbase'].groupby(['family', 'profile'])['spend_vs_truth'].median()
    for f in FAM:
        n[f'ssBase{f.capitalize()}Lo'], n[f'ssBase{f.capitalize()}Hi'] = num(base[f].min(), 0), num(base[f].max(), 0)
    for _, x in spend.iterrows():
        k = f"ss{x['family'].capitalize()}{_key(x['configuration'])}"
        n[f'{k}Truth'], n[f'{k}Spend'], n[f'{k}Base'] = num(x['split_vs_truth'], 1), num(x['split_vs_spend'], 1), num(x['spend_vs_truth'], 1)
        n[f'{k}Beats'], n[f'{k}Fits'] = int(x['beats']), int(x['fits'])
    rr = d['sssplit']
    rr = rr[(rr['verdict'] == 'accepted') & (rr['family'] == 'meta') & (rr['configuration'] == 'robyn/national') & (rr['profile'] == 'reference')]
    n['ssMetaRobynReferenceTruth'], n['ssMetaRobynReferenceBase'] = num(rr['split_vs_truth'].median(), 1), num(rr['spend_vs_truth'].median(), 1)
    n['ssMetaRobynReferenceBeats'], n['ssMetaRobynReferenceFits'] = int(rr['beats_spend_share'].sum()), len(rr)
    mm = d['sssplit']
    mm = mm[(mm['verdict'] == 'accepted') & (mm['family'] == 'meta') & (mm['configuration'] == 'meridian/national')]
    assert mm['profile'].nunique() == 1      # the text: all on one profile
    go = spend[(spend['family'] == 'google') & (spend['configuration'] != 'meridian/national')]
    n['ssGoogleOtherBeats'], n['ssGoogleOtherFits'] = int(go['beats'].sum()), int(go['fits'].sum())
    for f in FAM:      # the two forecast outcomes of the appendix table (Meridian's held-out forecast is not reported in the body, D19)
        g = planned[(planned['family'] == f) & ~planned['configuration'].str.startswith('meridian')]
        n[f'nrmse{f.capitalize()}Lo'], n[f'nrmse{f.capitalize()}Hi'] = num(g['test_nrmse'].min(), 1), num(g['test_nrmse'].max(), 1)
        gm = g.loc[g['configuration'] == 'pymc/geo', 'test_geo_mape']
        if len(gm):
            n[f'geoMape{f.capitalize()}'] = num(gm.iloc[0], 1)
    for f in ('google', 'meta'):      # the text: on these two generators no configuration's median split is closer to the truth than spend shares by a point
        g = spend[spend['family'] == f]
        assert (g['split_vs_truth'] > g['spend_vs_truth'] - 1).all(), f
    # the estimated gain against the model's own estimate
    for _, x in alloc.iterrows():
        n[f"own{x['family'].capitalize()}{_key(x['configuration'])}"] = num(x['estimated_own'], 1)
    for plat, name in (('meridian', 'Meridian'), ('pymc', 'Pymc'), ('robyn', 'Robyn')):
        g = alloc[alloc['configuration'].str.startswith(plat)]
        gap = g['estimated'] - g['realized']
        n[f'gainPairs{name}'], n[f'gainOver{name}'] = len(g), int((gap > 0).sum())
        if plat == 'meridian':
            n['gainOverMeridianLo'], n['gainOverMeridianHi'] = num(gap[gap > 0].min(), 1), num(gap[gap > 0].max(), 1)
    mg = alloc[alloc['configuration'].str.startswith('meridian') & alloc['family'].isin(['google', 'pymclabs'])]      # the finding on reallocation gains: Meridian outside Meta data, whose gap the text gives separately
    gap = mg['estimated'] - mg['realized']
    n['gainPairsMeridianGooglePymclabs'], n['gainOverMeridianGooglePymclabs'] = len(mg), int((gap > 0).sum())
    n['gainOverMeridianGooglePymclabsLo'], n['gainOverMeridianGooglePymclabsHi'] = num(gap[gap > 0].min(), 1), num(gap[gap > 0].max(), 1)
    assert gap.abs().max() < 2 and n['gainPairsMeridian'] == len(mg) + 1      # the text: close; one more configuration, on Meta data
    # Meridian's national model on Google media16: the paired seeds of the national table against all its accepted fits
    gn = d['nat'][(d['nat']['family'] == 'google') & (d['nat']['profile'] == 'media16') & (d['nat']['configuration'] == 'meridian/national')].iloc[0]
    gw = d['wf'][(d['wf']['family'] == 'google') & (d['wf']['profile'] == 'media16') & (d['wf']['platform'] == 'meridian')].iloc[0]
    assert gn['common_subset'] == 4 and gw['accepted'] == 9 and gw['workflow'] == 'meridian/national'      # the text: four paired seeds, nine accepted fits
    n['gmMeridianCommonErr'], n['gmMeridianAllErr'] = num(gn['train_contrib_err_media_median'], 0), num(gw['train_contrib_err_media_median'], 0)
    # Common-seed contribution errors quoted alongside the two main accuracy tables.
    for table, profile, config, name in (
        (d['nat'], 'media16', 'pymc/national', 'gmPymcErr'),
        (d['pgeo'], 'reference', 'meridian/geo', 'googleRefGeoMeridianErr'),
        (d['pgeo'], 'reference', 'pymc/geo', 'googleRefGeoPymcErr'),
    ):
        row = table.set_index(['family', 'profile', 'configuration']).loc[('google', profile, config)]
        for statistic, suffix in [('median', ''), ('min', 'Lo'), ('max', 'Hi')]:
            n[name + suffix] = num(row['train_contrib_err_media_' + statistic], 0)
    # Robyn's selection
    rs = d['robsel']
    assert rs['selection_rule'].nunique() == 1 and rs['selection_rule'].iloc[0] == 'top_sol with the lowest NRMSE'
    n['robynSelEval'] = int(rs.loc[(rs['tree'] == 'frozen') & (rs['stage'] == 'eval'), 'fits'].sum())
    n['robynSelRecords'], n['robynSelModels'] = int(rs['fits'].sum()), int(rs['models'].sum())
    rm = d['acc'][(d['acc']['family'] == 'meta') & (d['acc']['platform'] == 'robyn')]
    closer = rm[rm['train_media_err_rel'].abs() < 100]
    n['metaRobynCloserFits'], n['metaRobynUnderHalf'] = len(closer), int((closer['train_media_err_rel'] < -50).sum())
    # the findings on national models and on Meta's generator, and the fitting-seed analysis (the second revision's wording, approved by the owner on 2026-11-10)
    assert n['metaRobynCloserFits'] == int(((rm['train_media_err_rel'].abs() < 100)).sum())
    bb = bias_by_config(d['acc']).set_index(['family', 'configuration'])['bias']
    n['biasGoogleMeridianNational'], n['biasGoogleRobynNational'] = num(bb[('google', 'meridian/national')], 0), num(bb[('google', 'robyn/national')], 0)
    assert abs(bb[('google', 'meridian/national')] - bb[('google', 'robyn/national')]) < 5      # the text: about equal
    sm = d['seeds'][d['seeds']['cell'].str.contains('/meridian/')]
    n['seedMeridianAccepted'], n['seedMeridianFits'] = int(sm['accepted'].sum()), int(sm['fits'].sum())
    stuck = d['seeds'][d['seeds']['accepted'] == 0]      # the text names the one cell that did not converge; Meridian's Google cell has no accepted fit but stable estimates
    assert set(stuck['cell']) == {'meta/reference/pymc/national', 'google/reference/meridian/national'}
    for f in ('meta',):      # the text: averaged over the profiles, no platform's split on Meta data is closer to the truth than spend shares
        g = spend[spend['family'] == f]
        assert (g['split_vs_truth'] > g['spend_vs_truth']).all()
    # compute in one place
    h = d['revhours']
    total = float(h.loc[h['tree'] == 'total', 'hours'].iloc[0])
    second = h[h['tree'].str.startswith('second revision')]
    n['revTwoHours'] = num(second['hours'].iloc[0] if len(second) else 0.0, 2)
    n['revAllHours'] = num(total, 2)
    n['computeAllHours'] = num(ALLOWANCE_USED_H + total + OFF_LEDGER_MIN / 60 + s7_hours() + s8_hours() + per_capita_hours(), 1)      # with the ledgers of S7, S8 and the per-capita test (D49, D50, D72)
    n.update(numbers_pymc_sensitivity(d))
    n.update(numbers_per_capita(n))
    n.update(numbers_s7(d))
    n.update(numbers_s8(d))
    return n


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    _style()
    d = load()
    tab_screen(d)
    tab_runtime(d)
    tab_national(d)
    tab_paired(d)
    tab_workflow(d)
    tab_bias(d)
    alloc = tab_alloc(d)
    planned = tab_planned(d)
    spend = tab_spend_share(d)
    tab_prior_predictive(d)
    tab_seeds(d)
    tab_prior_sensitivity(d)
    tab_pymc_sensitivity(d)
    tab_mc_error(d)
    pooling_comparison(d)
    tab_meta(d)
    tab_prac(d)
    tab_s1(d)
    tab_s2(d)
    tab_s3(d)
    tab_s4(d)
    tab_s7(d)
    tab_s8(d)
    tab_s5_bounds(d)
    ties = tab_s5_ties(d)
    curv = tab_curvature(d)
    tab_within(d)
    tab_meridian_mape(d)
    geonat = tab_geonat(d)
    tab_feasibility(d)
    fig_forecast_attr(d)
    fig_bias(d)
    fig_gains(d)
    shown = fig_meridian_fit(d)
    numbers(d, alloc, geonat, shown)
    numbers_s5(d, ties, curv)
    numbers_revision(d, alloc, spend, planned)
    print('wrote', ', '.join(sorted(p.name for p in OUT.iterdir())))


if __name__ == '__main__':
    main()
