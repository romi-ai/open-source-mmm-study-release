"""Exploratory national attribution diagnosis; never overwrites frozen study results.

Run with .venv-oss-pymc/bin/python scripts/pymc_national_bias_diagnostic.py
[dataset|all] [comma-separated variants]. With no arguments it refits the `study`
variant on every dataset of the Google media16 common accepted subset (four seeds)
and the `positive_intercept` and `shrink_beta` variants on google-media16-e02, then
writes summary.csv over every stored run and reproduction_checks.json comparing each
`study` refit with its frozen fit. Uses the frozen fit's sampler settings. The two
alternatives change one prior each. The audit and the scoring read the generator
truth; the fitting step uses observed data only. These are sensitivity checks, not
validated replacements for the study specification.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from osstudy.engines import pymc as eng  # noqa: E402
from osstudy import bundle  # noqa: E402
from osstudy.config import load  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def summarize(x):
    x = np.asarray(x, float).ravel()
    return dict(mean=float(x.mean()), median=float(np.median(x)),
                lo=float(np.quantile(x, .05)), hi=float(np.quantile(x, .95)))


def audit_frozen():
    """Reconstruct the paper's common subset and its baseline/media decomposition."""
    study = load()
    score = pd.read_csv(study.results_dir / 'scorecard.csv')
    configurations = ['pymc/national', 'meridian/national', 'robyn/national']
    subset = score[(score.stage == 'eval') & (score.family == 'google') & (score.profile == 'media16')
                   & score.configuration.isin(configurations) & (score.verdict == 'accepted')]
    common = set.intersection(*[set(subset[subset.configuration == c].dataset) for c in configurations])
    rows = []
    for dataset in sorted(common):
        engine = json.loads((study.results_dir / 'fits/eval/google/media16/pymc__national__repair'
                             / f'{dataset}.json').read_text())['engine']
        obs = pd.read_csv(study.data_dir / dataset / 'national-brand/observed.csv').query('window == "train"')
        truth = pd.read_csv(study.truth_dir / dataset / 'national-brand/truth.csv').query('window == "train"')
        raw = pd.read_csv(study.truth_dir / dataset / 'raw/contributions.csv')
        weekly = raw[raw.date.isin(obs.date)].groupby(['date', 'channel']).contribution.sum().unstack()
        kpi = obs.kpi.sum()
        est = sum(r['contribution'] for r in engine['totals'] if r['window'] == 'train')
        fitted = sum(r['fitted'] for r in engine['fitted'] if r['window'] == 'train')
        media = obs.filter(regex='^m_')
        cor = media.corr().values[np.triu_indices(len(media.columns), 1)]
        metrics = subset[(subset.configuration == 'pymc/national') & (subset.dataset == dataset)].iloc[0]
        rows.append(dict(
            dataset=dataset, actual_kpi=float(kpi), true_media=float(truth.contribution.sum()), estimated_media=est,
            true_share_pct=float(100 * truth.contribution.sum() / kpi), estimated_share_pct=float(100 * est / kpi),
            baseline_share_pct=float(100 * (fitted - est) / kpi),
            bias_pct=float(metrics.train_media_err_rel), coverage_pct=float(metrics.train_coverage),
            interval_width_pct=float(metrics.train_width),
            true_total_media_temporal_cv=float(weekly.sum(axis=1).std() / weekly.sum(axis=1).mean()),
            true_channel_temporal_cv_median=float(np.median(weekly.std() / weekly.mean())),
            zero_media_observations=int((media == 0).sum().sum()), media_observations=int(media.size),
            median_abs_channel_correlation=float(np.median(abs(cor))),
            rhat_max=engine['diagnostics']['rhat_max'], divergences=engine['diagnostics']['divergences'],
            reconstruction_error=engine['diagnostics']['check_insample_deviation'],
            removal_error=engine['diagnostics']['check_removal_deviation']))
    return dict(rows=rows, median_bias_pct=float(np.median([r['bias_pct'] for r in rows])),
                median_channel_coverage_pct=float(np.median([r['coverage_pct'] for r in rows])),
                median_interval_width_pct=float(np.median([r['interval_width_pct'] for r in rows])))


def run(dataset, variant):
    from pymc_marketing.mmm.multidimensional import MMM
    from pymc_extras.prior import Prior

    study = load()
    frozen_path = (study.results_dir / 'fits/eval/google/media16/pymc__national__repair'
                   / f'{dataset}.json')
    frozen = json.loads(frozen_path.read_text())['engine']
    settings = frozen['settings'].copy()
    obs = bundle.load_observed(dataset, 'national-brand')
    train = obs.window('train').sort_values(['date', 'geography', 'product']).reset_index(drop=True)
    full = obs.window('train', 'test').sort_values(['date', 'geography', 'product']).reset_index(drop=True)
    channels = obs.channels
    controls = [c for c in obs.controls if train[obs.control(c)].nunique() > 1]
    stats = {c: (float(train[obs.control(c)].mean()), float(train[obs.control(c)].std())) for c in controls}
    first = pd.to_datetime(train.date).min()
    X = eng._frame(train, (), channels, controls, obs, first, stats, len(train))
    Xfull = eng._frame(full, (), channels, controls, obs, first, stats, len(train))
    y = pd.Series(train.kpi.to_numpy(float), name=eng.TARGET)
    adstock, saturation = eng._media_transforms(settings, ())
    config = {}
    if variant == 'positive_intercept':
        config['intercept'] = Prior('HalfNormal', sigma=2)
    elif variant == 'shrink_beta':
        # Reduce the per-channel amplitude scale by sqrt(number of channels).
        saturation.function_priors['beta'] = Prior('HalfNormal', sigma=2 / np.sqrt(len(channels)), dims='channel')
    elif variant != 'study':
        raise ValueError(variant)
    mmm = MMM(date_column=eng.DATE, channel_columns=channels, control_columns=controls + [eng.TREND],
              target_column=eng.TARGET, adstock=adstock, saturation=saturation,
              yearly_seasonality=int(settings['yearly_seasonality']), model_config=config)
    kwargs = {k: settings[k] for k in ('chains', 'tune', 'draws', 'target_accept', 'nuts_sampler')}
    kwargs.update(random_seed=settings['seed'], progressbar=False, cores=settings['chains'])
    start = time.monotonic()
    mmm.fit(X=X, y=y, **kwargs)
    post = mmm.idata['posterior']
    scale = float(np.asarray(mmm.scalers['_target']).max())
    c = post['channel_contribution'].transpose('chain', 'draw', 'date', 'channel').values * scale
    total = c.sum(axis=(2, 3))
    mu = post['mu'].transpose('chain', 'draw', 'date').values * scale
    baseline = mu.sum(axis=2) - total
    intercept = post['intercept_contribution'].values.reshape(total.shape) * scale * len(train)
    pp = mmm.sample_posterior_predictive(Xfull, extend_idata=False, combined=True, var_names=['mu'],
                                        progressbar=False, compile_kwargs={'mode': 'JAX'})
    # All generator truth stays outside the fitting step.
    actual = pd.read_csv(study.truth_dir / dataset / 'national-brand/actual.csv')
    truth = pd.read_csv(study.truth_dir / dataset / 'national-brand/truth.csv').query('window == "train"')
    t = truth.set_index('channel').loc[channels, 'contribution'].to_numpy()
    kpi = y.sum()
    channel_draws = c.sum(axis=2)
    lo, hi = np.quantile(channel_draws.reshape(-1, len(channels)), [.05, .95], axis=0)
    arrays = {v.name: post[v.name].transpose('chain', 'draw', ...).values for v in mmm.model.free_RVs}
    arrays.update(total_media=total, contribution_train=channel_draws)
    diag = eng._diag.summarize(arrays)
    test = actual.query('window == "test"').sort_values('date')
    predicted = pp['mu'].mean('sample').sel(date=pd.DatetimeIndex(test.date)).values * scale
    frozen_est = sum(r['contribution'] for r in frozen['totals'] if r['window'] == 'train')
    mean_c = c.mean(axis=(0, 1))
    return {
        'dataset': dataset, 'variant': variant, 'engine_version': eng.engine_version(),
        'frozen_engine_version': frozen['engine_version'], 'sampler': kwargs,
        'seconds': time.monotonic() - start,
        'priors': {k: str(v) for k, v in mmm.model_config.items()},
        'true_media_share_pct': float(100 * t.sum() / kpi),
        'media_share_pct': summarize(100 * total / kpi),
        'baseline_share_pct': summarize(100 * baseline / kpi),
        'intercept_share_pct': summarize(100 * intercept / kpi),
        'bias_pct': float(100 * (total.mean() / t.sum() - 1)),
        'frozen_bias_pct': float(100 * (frozen_est / t.sum() - 1)),
        'media_baseline_correlation': float(np.corrcoef(total.ravel(), baseline.ravel())[0, 1]),
        'media_intercept_correlation': float(np.corrcoef(total.ravel(), intercept.ravel())[0, 1]),
        'total_interval_covers_truth': bool(np.quantile(total, .05) <= t.sum() <= np.quantile(total, .95)),
        'channel_coverage_pct': float(100 * np.mean((lo <= t) & (t <= hi))),
        'train_mape_pct': float(100 * np.mean(np.abs(mu.mean(axis=(0, 1)) - y.to_numpy()) / y.to_numpy())),
        'test_mape_pct': float(100 * np.mean(np.abs(predicted - test.kpi.to_numpy()) / test.kpi.to_numpy())),
        'channel_summary': [dict(channel=ch, true=float(t[i]), estimate=float(channel_draws[:, :, i].mean()),
                                 lo=float(lo[i]), hi=float(hi[i]),
                                 temporal_cv=float(mean_c[:, i].std() / mean_c[:, i].mean()))
                            for i, ch in enumerate(channels)],
        'posterior_parameters': {v: [dict(channel=ch, **summarize(post[v].sel(channel=ch).values)) for ch in channels]
                                 for v in ('saturation_lam', 'saturation_beta', 'adstock_alpha')},
        'diagnostics': {k: diag[k] for k in ('rhat_max', 'ess_bulk_min', 'ess_tail_min', 'worst')},
        'divergences': int(mmm.idata['sample_stats']['diverging'].sum()),
    }


def summary_rows(out):
    """One row per stored run, in the order the runs were written."""
    rows = []
    for path in sorted(out.glob('google-*_*.json')):
        r = json.loads(path.read_text())
        rows.append(dict(
            dataset=r['dataset'], variant=r['variant'], true_media_share_pct=r['true_media_share_pct'],
            estimated_media_share_pct=r['media_share_pct']['mean'],
            total_media_lo_pct=r['media_share_pct']['lo'], total_media_hi_pct=r['media_share_pct']['hi'],
            bias_pct=r['bias_pct'], baseline_share_pct=r['baseline_share_pct']['mean'],
            media_baseline_correlation=r['media_baseline_correlation'],
            channel_coverage_pct=r['channel_coverage_pct'],
            total_interval_covers_truth=r['total_interval_covers_truth'],
            train_mape_pct=r['train_mape_pct'], test_mape_pct=r['test_mape_pct'],
            rhat_max=r['diagnostics']['rhat_max'], ess_bulk_min=r['diagnostics']['ess_bulk_min'],
            ess_tail_min=r['diagnostics']['ess_tail_min'], divergences=r['divergences']))
    return pd.DataFrame(rows)


def reproduction_checks(study, out):
    """Compare each `study` refit with the frozen fit it repeats."""
    checks = []
    for path in sorted(out.glob('google-*_study.json')):
        r = json.loads(path.read_text())
        frozen = json.loads((study.results_dir / 'fits/eval/google/media16/pymc__national__repair'
                             / f"{r['dataset']}.json").read_text())['engine']
        totals = {t['channel']: t for t in frozen['totals'] if t['window'] == 'train'}
        diffs = [abs(c[k] - totals[c['channel']][f]) / abs(totals[c['channel']][f])
                 for c in r['channel_summary'] for k, f in (('estimate', 'contribution'), ('lo', 'lo'), ('hi', 'hi'))]
        checks.append(dict(dataset=r['dataset'], channel_summary_max_relative_difference=float(max(diffs)),
                           versions_match=r['engine_version'] == r['frozen_engine_version'],
                           bias_difference_pct=r['bias_pct'] - r['frozen_bias_pct']))
    return checks


def main():
    warnings.filterwarnings('ignore', category=FutureWarning)
    study = load()
    out = study.results_dir / 'diagnostics/pymc_national_bias'
    out.mkdir(parents=True, exist_ok=True)
    audit = audit_frozen()
    (out / 'frozen_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    common = [r['dataset'] for r in audit['rows']]
    if len(sys.argv) > 1:
        datasets = common if sys.argv[1] == 'all' else [sys.argv[1]]
        variants = sys.argv[2].split(',') if len(sys.argv) > 2 else ['study']
        jobs = [(d, v) for d in datasets for v in variants]
    else:
        jobs = [(d, 'study') for d in common] + [('google-media16-e02', v) for v in ('positive_intercept', 'shrink_beta')]
    for dataset, variant in jobs:
        path = out / f'{dataset}_{variant}.json'
        if path.exists():
            print(f'Already exists: {path}', flush=True)
            continue
        print(f'Fitting {dataset} {variant}', flush=True)
        result = run(dataset, variant)
        path.write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps({k: result[k] for k in ('variant', 'seconds', 'bias_pct', 'media_share_pct',
                                                'total_interval_covers_truth', 'test_mape_pct', 'diagnostics')}), flush=True)
    summary_rows(out).to_csv(out / 'summary.csv', index=False)
    (out / 'reproduction_checks.json').write_text(json.dumps(reproduction_checks(study, out), indent=2) + '\n')


if __name__ == '__main__':
    main()
