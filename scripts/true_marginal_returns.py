"""The true marginal returns of the channels at the existing plan, per evaluation dataset and product.

Why the achievable reallocation gain is small on Google's data and large on Meta's (the paper's finding on
reallocation gains and the Generators paragraph of its Limitations): a plan is close to the best plan the bounds allow when
the channels' true marginal returns at the existing spend are nearly equal, and the optimum sits at the
bounds when the true response is nearly linear. For every evaluation dataset and product this computes,
from the true response alone (osstudy/allocation.py; no model fit is involved):

- the marginal return of each channel at the existing plan, the central difference of its true
  window value between 0.95x and 1.05x of its window spend, per unit of spend;
- their dispersion across the channels: the coefficient of variation (standard deviation over mean,
  unweighted) and the ratio of the largest to the smallest;
- the share of channels the frozen oracle's plan (0.5x to 1.5x bounds, 64,000 budget units, as
  scored) puts within 0.01 of a bound, and the oracle's achievable gain, % of the existing plan's
  true media revenue;
- the same dispersion of the channels' average returns (window value over window spend), for
  comparison.

Writes results/<version>/sensitivity/true_marginal_returns.csv (one row per dataset and product),
true_marginal_returns_channels.csv (one row per channel) and true_marginal_returns_summary.csv (median
and 10th to 90th percentile by generator over dataset-products), which paper/build_assets.py reads.
A post hoc check, chosen after the results were seen (decisions.md D21).

Run in the study environment:  .venv-oss/bin/python scripts/true_marginal_returns.py   (about two minutes)
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from osstudy.config import load, Dataset

H = 0.05            # half-width of the central difference, in multiples of the window spend
BOUND_TOL = 0.01    # a multiplier within this of a bound counts as at the bound


def one(ds_key: str) -> tuple[list, list]:
    from osstudy import allocation
    study = load()
    ds = Dataset.parse(ds_key)
    lo, hi = (float(b) for b in study.scoring_allocation['bounds'])
    oracles = allocation.oracles(study, ds)
    rows, channels = [], []
    for product, tr in allocation.responses(study, ds).items():
        m = np.array([1 - H, 1.0, 1 + H])
        V = np.stack([tr.channel_value(i, m) for i in range(len(tr.channels))])   # channels x 3
        marginal = (V[:, 2] - V[:, 0]) / (2 * H * tr.spend)
        average = V[:, 1] / tr.spend
        o = oracles[product]
        m_star = np.asarray(o['m'], float)
        at_bound = (np.abs(m_star - lo) < BOUND_TOL) | (np.abs(m_star - hi) < BOUND_TOL)
        base = dict(dataset=ds_key, family=ds.family, profile=ds.profile, product=product)
        rows.append({**base, 'channels': len(tr.channels),
                     'marginal_cv': float(marginal.std() / marginal.mean()),
                     'marginal_max_over_min': float(marginal.max() / marginal.min()) if marginal.min() > 0 else float('inf'),
                     'average_cv': float(average.std() / average.mean()),
                     'achievable_pct': 100 * (o['r'] - o['r1']) / o['r1'],
                     'oracle_at_bound_share': float(at_bound.mean()),
                     'oracle_mean_abs_move': float(np.abs(m_star - 1).mean())})
        for i, c in enumerate(tr.channels):
            channels.append({**base, 'channel': c, 'spend': float(tr.spend[i]), 'marginal_return': float(marginal[i]),
                             'average_return': float(average[i]), 'oracle_multiplier': float(m_star[i])})
    return rows, channels


def main() -> None:
    study = load()
    out = study.results_dir / 'sensitivity'
    out.mkdir(parents=True, exist_ok=True)
    keys = [ds.key for ds in study.datasets('eval')]
    rows, channels = [], []
    with ProcessPoolExecutor() as ex:
        for r, c in ex.map(one, keys):
            rows += r
            channels += c
    df = pd.DataFrame(rows)
    df.to_csv(out / 'true_marginal_returns.csv', index=False)
    pd.DataFrame(channels).to_csv(out / 'true_marginal_returns_channels.csv', index=False)
    stats = ['marginal_cv', 'marginal_max_over_min', 'average_cv', 'achievable_pct', 'oracle_at_bound_share', 'oracle_mean_abs_move']
    summary = []
    for family, g in df.groupby('family', sort=False):
        row = {'family': family, 'datasets': g['dataset'].nunique(), 'dataset_products': len(g)}
        for s in stats:
            row[f'{s}_median'] = g[s].median()
            row[f'{s}_p10'] = g[s].quantile(0.1)
            row[f'{s}_p90'] = g[s].quantile(0.9)
        summary.append(row)
    pd.DataFrame(summary).to_csv(out / 'true_marginal_returns_summary.csv', index=False)
    pd.set_option('display.width', 200)
    print(pd.DataFrame(summary).set_index('family')[[f'{s}_median' for s in stats]].round(3).to_string())
    print(f'wrote {out / "true_marginal_returns.csv"} ({len(df)} dataset-products over {df["dataset"].nunique()} datasets)')


if __name__ == '__main__':
    main()
