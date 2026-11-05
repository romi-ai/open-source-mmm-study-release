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
    for k, f in (('s5b', 's5_bounds.csv'), ('s5bc', 's5_bounds_by_configuration.csv'), ('s5t', 's5_ties.csv'),
                 ('s5s', 's5_curve_shape.csv'), ('s5c', 's5_curves.csv')):
        d[k] = pd.read_csv(SEN / f) if (SEN / f).exists() else pd.DataFrame()
    diags = sorted((SEN / 's5').glob('pymc_geo_saturation_google-reference-e04.json')) if (SEN / 's5').exists() else []
    d['diag'] = json.loads(diags[0].read_text()) if diags else {}
    d['s5common'] = pd.read_csv(SEN / 's5_bounds_common.csv') if (SEN / 's5_bounds_common.csv').exists() else pd.DataFrame()
    d['tmr'] = pd.read_csv(SEN / 'true_marginal_returns_summary.csv') if (SEN / 'true_marginal_returns_summary.csv').exists() else pd.DataFrame()
    d['s5excl'] = pd.read_csv(SEN / 's5_exclusions.csv') if (SEN / 's5_exclusions.csv').exists() else pd.DataFrame()
    for k in ('acc', 'pf'):
        d[k]['platform'] = d[k]['configuration'].str.split('/').str[0]
    return d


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


METRICS = [('train_contrib_err_media', 0, False), ('train_media_err_rel', 0, True), ('train_roi_mdape', 0, False),
           ('train_coverage', 0, False), ('test_mape', 1, False), ('alloc_regret_pct', 1, False)]
METRIC_HEAD = r'Contrib.\ err. & Media bias & ROI err. & Cover. & Test MAPE & Regret'
MAPE_MARK = r'\textsuperscript{f}'  # Meridian's test MAPE is not reported in the body (decisions.md D19)
MERIDIAN_MAPE = '--' + MAPE_MARK


def _metric_cells(r, platform: str) -> list[str]:
    cells = [num(r[f'{m}_median'], dd, sg) for m, dd, sg in METRICS]
    if platform == 'meridian':
        cells[[m for m, _, _ in METRICS].index('test_mape')] = MERIDIAN_MAPE
    return cells


def _accuracy_rows(t: pd.DataFrame, blocks: list) -> list:
    rows = []
    for fam, prof in blocks:
        g = t[(t['family'] == fam) & (t['profile'] == prof) & (t['common_subset'] > 0)]
        if g.empty:
            continue
        if rows:
            rows.append(r'\midrule')
        for i, (_, r) in enumerate(g.iterrows()):
            rows.append(' & '.join([f'{FAM[fam]} {PROF[prof]}' if i == 0 else '', cfg(r['configuration']),
                                    f"{int(r['accepted'])}/{int(r['attempted'])}", str(int(r['common_subset']))]
                                   + _metric_cells(r, r['configuration'].split('/')[0])))
    return rows


def tab_national(d: dict) -> None:
    blocks = [('pymclabs', 'media16'), ('pymclabs', 'geo16'), ('google', 'reference'), ('google', 'media16')]
    tabular('tab_national.tex', 'llcc' + 'r' * 6,
            [r'Data & Configuration & Acc. & $n$ & ' + METRIC_HEAD], _accuracy_rows(d['nat'], blocks))


def tab_prac(d: dict) -> None:
    blocks = [(f, p) for p in ('reference', 'media16', 'geo16') for f in FAM]
    tabular('tab_prac_geo.tex', 'llcc' + 'r' * 6, [r'Data & Configuration & Acc. & $n$ & ' + METRIC_HEAD],
            _accuracy_rows(d['pgeo'], blocks))
    tabular('tab_prac_national.tex', 'llcc' + 'r' * 6, [r'Data & Configuration & Acc. & $n$ & ' + METRIC_HEAD],
            _accuracy_rows(d['pnat'], blocks))


def tab_paired(d: dict) -> None:
    p = d['pair']
    p = p[p['metric'].isin(['train_contrib_err_media', 'test_mape']) & (p['seeds'] >= 4)]
    p = p[~((p['metric'] == 'test_mape') & (p['a'].str.startswith('meridian') | p['b'].str.startswith('meridian')))]
    rows, last = [], None
    for _, r in p.iterrows():
        block = (r['family'], r['profile'])
        if last is not None and block != last:
            rows.append(r'\midrule')
        rows.append(' & '.join([f'{FAM[r["family"]]} {PROF[r["profile"]]}' if block != last else '',
                                f"{PLAT[r['a'].split('/')[0]]} $-$ {PLAT[r['b'].split('/')[0]]}",
                                {'train_contrib_err_media': 'Contrib.\\ err.', 'test_mape': 'Test MAPE'}[r['metric']],
                                str(int(r['seeds'])), num(r['median_a_minus_b'], 1, True),
                                f"[{num(r['boot90_lo'], 1, True)}, {num(r['boot90_hi'], 1, True)}]",
                                f"{int(r['a_lower_in'])}/{int(r['seeds'])}"]))
        last = block
    tabular('tab_paired.tex', 'lllcrcc', [r'Data & $a - b$ & Metric & Seeds & Median & 90\% interval & $a$ lower'], rows)


def tab_workflow(d: dict) -> None:
    wf = d['wf']
    rows, last = [], None
    for _, r in wf.iterrows():
        block = (r['family'], r['profile'])
        if last is not None and block != last:
            rows.append(r'\midrule')
        lead = [f'{FAM[r["family"]]} {PROF[r["profile"]]}' if block != last else '', PLAT[r['platform']]]
        if pd.isna(r['workflow']):
            rows.append(' & '.join(lead + [r'\multicolumn{8}{l}{\textit{no admitted configuration}}']))
        else:
            rows.append(' & '.join(lead + [MODE[r['workflow'].split('/')[1]], f"{int(r['accepted'])}/{int(r['attempted'])}"]
                                   + _metric_cells(r, r['platform'])))
        last = block
    tabular('tab_workflow.tex', 'lllc' + 'r' * 6, [r'Data & Platform & Model & Acc. & ' + METRIC_HEAD], rows)


def bias_by_config(a: pd.DataFrame) -> pd.DataFrame:
    out = []
    for f in FAM:
        for c in CONFIGS['single'] + CONFIGS['product']:
            g = a[(a['family'] == f) & (a['configuration'] == c)]
            if g.empty:
                continue
            out.append({'family': f, 'configuration': c, 'fits': len(g), 'bias': g['train_media_err_rel'].median(),
                        'under': (g['train_media_err_rel'] < 0).mean() * 100,
                        'coverage': g['train_coverage'].median(), 'width': g['train_width'].median()})
    return pd.DataFrame(out)


def tab_bias(d: dict) -> pd.DataFrame:
    t = bias_by_config(d['acc'])
    rows, last = [], None
    for _, r in t.iterrows():
        if last is not None and r['family'] != last:
            rows.append(r'\midrule')
        rows.append(' & '.join([FAM[r['family']] if r['family'] != last else '', cfg(r['configuration']), str(int(r['fits'])),
                                num(r['bias'], 0, True), num(r['under'], 0), num(r['coverage'], 0), num(r['width'], 0)]))
        last = r['family']
    tabular('tab_bias.tex', 'llcrrrr', [r'Data & Configuration & Fits & Media bias & Under-stated (\%) & Coverage & Width'], rows)
    return t


def alloc_by(a: pd.DataFrame) -> pd.DataFrame:
    """Allocation outcome per generator and configuration (configurations of one platform are not pooled)."""
    out = []
    for f in FAM:
        for c in CONFIGS['single'] + CONFIGS['product']:
            g = a[(a['family'] == f) & (a['configuration'] == c) & a['alloc_gain_realized_pct'].notna()]
            if g.empty:
                continue
            out.append({'family': f, 'configuration': c, 'fits': len(g), 'true': g['alloc_gain_true_pct'].median(),
                        'estimated': g['alloc_gain_predicted_pct'].median(), 'realized': g['alloc_gain_realized_pct'].median(),
                        'regret': g['alloc_regret_pct'].median(), 'regret_exp': g['alloc_exp_regret_pct'].median(),
                        'worse': (g['alloc_gain_realized_pct'] < 0).mean() * 100})
    return pd.DataFrame(out)


def tab_alloc(d: dict) -> pd.DataFrame:
    t = alloc_by(d['acc'])
    rows, last = [], None
    for _, r in t.iterrows():
        if last is not None and r['family'] != last:
            rows.append(r'\midrule')
        rows.append(' & '.join([FAM[r['family']] if r['family'] != last else '', cfg(r['configuration']), str(int(r['fits'])),
                                num(r['true'], 1), num(r['estimated'], 1), num(r['realized'], 1, True),
                                num(r['regret'], 1), num(r['regret_exp'], 1), num(r['worse'], 0)]))
        last = r['family']
    tabular('tab_alloc.tex', 'llcrrrrrr',
            [r" & & & \multicolumn{3}{c}{Gain, \% of the existing plan's revenue} & \multicolumn{2}{c}{Regret, \% of the oracle's} & Worse",
             r'\cmidrule(lr){4-6}\cmidrule(lr){7-8}',
             r'Data & Configuration & Fits & Achievable & Estimated & Realized & Hindsight & Expected & (\% fits)'], rows)
    return t


def meta_table(d: dict) -> pd.DataFrame:
    pf = d['pf'][d['pf']['family'] == 'meta']
    cols = [('robyn/national', 'strict'), ('pymc/geo', 'strict'), ('meridian/national', 'practitioner'), ('meridian/geo', 'practitioner')]
    out = {}
    for c, std in cols:
        for prof in ('reference', 'media16', 'geo16'):
            g = pf[(pf['configuration'] == c) & (pf['profile'] == prof)]
            g = g[g['strict_accepted']] if std == 'strict' else g[g['verdict'] == 'accepted']
            out[(c, prof)] = {'n': len(g), **{m: g[m].median() if len(g) else np.nan for m, _, _ in METRICS}}
    return pd.DataFrame(out).T


def tab_meta(d: dict) -> None:
    t = meta_table(d)
    cols = ['robyn/national', 'pymc/geo', 'meridian/national', 'meridian/geo']
    names = {'train_contrib_err_media': 'Contribution error', 'train_roi_mdape': 'ROI error', 'train_media_err_rel': 'Media bias',
             'alloc_regret_pct': 'Allocation regret', 'test_mape': 'Test MAPE', 'n': 'Accepted fits'}
    rows = []
    for m, dd, sg in [('train_contrib_err_media', 0, False), ('train_roi_mdape', 0, False), ('train_media_err_rel', 0, True),
                      ('alloc_regret_pct', 1, False), ('test_mape', 1, False), ('n', 0, False)]:
        cells = []
        for c in cols:
            if m == 'test_mape' and c.startswith('meridian'):
                cells.append(MERIDIAN_MAPE)
                continue
            v = [t.loc[(c, p), m] for p in ('reference', 'media16', 'geo16')]
            cells.append(' / '.join('--' if (pd.isna(x) or (m == 'n' and x == 0)) else (str(int(x)) if m == 'n' else num(x, dd, sg)) for x in v))
        rows.append(' & '.join([names[m]] + cells))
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
            rows.append(' & '.join([FAM[f] if f != last else '', f"{r['lo']:.1f} to {r['hi']:.1f}", str(int(r['fits'])),
                                    num(r['achievable'], 1), num(r['estimated'], 1), num(r['realized'], 1, True), num(r['regret'], 1),
                                    num(r['worse_pct'], 0), num(r['moved_share'], 1)]))
            last = f
    tabular('tab_s5_bounds.tex', 'llcrrrrrr',
            [r" & & & \multicolumn{3}{c}{Gain, \% of the existing plan's revenue} & Regret & Worse & Moved",
             r'\cmidrule(lr){4-6}',
             r'Data & Bounds & Fits & Achievable & Estimated & Realized & (\%) & (\% fits) & (\% budget)'], rows)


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
            if len(g):
                ax.plot([x - 0.35, x + 0.35], [g['train_media_err_rel'].median()] * 2, color='k', lw=1.2)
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
        ax.axhline(g['alloc_gain_true_pct'].median(), color='0.3', lw=0.8, ls='--')
        ax.set_title(f'{FAM[f]} (achievable {g["alloc_gain_true_pct"].median():.1f}%)')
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
    """Why a Meta market's channels move together (Section 4.2). (a) siMMMulator's step 2 draws one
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
    big = bias[bias['bias'].abs() > 20]
    share = np.where(big['bias'] < 0, big['under'], 100 - big['under'])
    n['nBigBias'] = len(big)
    n['nBigBiasConsistent'] = int((share >= 92).sum())
    # allocation
    for f in FAM:
        g = acc[(acc['family'] == f) & acc['alloc_gain_true_pct'].notna()]
        n[f'gain{f.capitalize()}'] = num(g['alloc_gain_true_pct'].median(), 1)
        n[f'regret{f.capitalize()}'] = num(g['alloc_regret_pct'].median(), 1)
        n[f'regretExp{f.capitalize()}'] = num(g['alloc_exp_regret_pct'].median(), 1)
        n[f'realized{f.capitalize()}'] = num(g['alloc_gain_realized_pct'].median(), 1)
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
    # exactly, and compare with the exact best plan on the same budget grid (Appendix B)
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
    tab_meta(d)
    tab_prac(d)
    tab_s1(d)
    tab_s2(d)
    tab_s3(d)
    tab_s4(d)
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
    print('wrote', ', '.join(sorted(p.name for p in OUT.iterdir())))


if __name__ == '__main__':
    main()
