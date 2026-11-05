"""S6: convergence of the national totals of the accepted geographic PyMC-Marketing evaluation fits,
and the sampler's tree-depth saturation (decisions.md D30). Never writes under the frozen fits.

The frozen adapter (osstudy/engines/pymc.py, unchanged) monitors the free parameters and the
per-geography window contributions, not their sums over geographies, which are the national
totals the scorer uses; and it recorded no tree-depth saturation because the default sampler
(nutpie) reports it under another name. This script refits each accepted geographic evaluation
fit with the released adapter at the frozen settings and seed, in process, capturing the arrays the
adapter monitors and the sampler statistics, and reports per fit:

  reproduction   the refit against the frozen record: engine versions, adapter settings, free
                 parameters, scalar count, dims and dropped channels equal; the totals' and cells'
                 keys complete and unique with finite values; the contribution totals' largest
                 relative deviation (to the largest frozen total); and the largest |frozen - refit|
                 of every total and cell as a fraction of the frozen interval's half-width, a
                 descriptive agreement measure (no Monte Carlo standard error is computed).
                 `reproduced` requires all of the identity checks and a deviation under
                 AGREEMENT_HALF_WIDTHS. The released adapter differs from the frozen one by the
                 per-variable diagnostics added for the sensitivity analyses (decisions.md D16) and
                 the geographic model's draws differ with it, so the new diagnostics describe the
                 same model and sampler at the frozen settings and seed, not the frozen draws
  refit verdict  the refit judged on its own monitored quantities by the acceptance rules of the
                 freeze record (osstudy.results.verdict); the frozen verdict is never changed
  totals         rank-normalized split R-hat, bulk and tail ESS of every national total (sum over
                 geographies of a channel's window contribution), judged by the frozen acceptance
                 rules of the freeze record; a total with a non-finite draw fails, and exactly constant totals (dropped
                 channels) are counted, not judged, as in osstudy.engines._diag.summarize
  saturation     the sampler's maxdepth_reached count (nutpie) or tree_depth >= 10, when present

Outputs under results/<version>/sensitivity/s6/: <fit>.json per refit (the adapter's output plus
the check), and s6_pymc_geo_totals.csv (one row per fit) and s6_pymc_geo_totals_channels.csv (one
row per total) beside the other sensitivity summaries. Resumable: a fit with its JSON is skipped.

    .venv-oss-pymc/bin/python scripts/pymc_geo_totals_check.py [fit-key-substring ...]
    .venv-oss-pymc/bin/python scripts/pymc_geo_totals_check.py --recheck

--recheck recomputes the reproduction fields and the refit verdict of every stored refit from its
saved output and the frozen record, keeping the totals and saturation results, and rewrites the
summaries; no fit is rerun.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from osstudy import results  # noqa: E402
from osstudy.config import Cell, Dataset, Fit, load  # noqa: E402
from osstudy.engines import _diag  # noqa: E402
from osstudy.engines import pymc as eng  # noqa: E402

CONFIGURATION = 'pymc/geo'
MAX_DEPTH = 10
AGREEMENT_HALF_WIDTHS = 0.25     # a descriptive threshold on the largest deviation, not a Monte Carlo standard error
_TOTAL_KEY = ('product', 'channel', 'window')
_CELL_KEY = ('product', 'geography', 'channel', 'window')
_VALUES = ('contribution', 'lo', 'hi')


def reproduction(frozen: dict, refit: dict) -> dict:
    """The refit's output against the frozen record's (both the adapter's output): engine versions,
    adapter settings and model identity equal; totals and cells keyed completely and uniquely with
    finite values; the contribution totals' largest relative deviation (to the largest frozen
    total); the largest deviation of any total or cell in frozen interval half-widths."""
    out = {'engine_version_frozen': frozen.get('engine_version'), 'engine_version_refit': refit.get('engine_version'),
           'same_versions': frozen.get('engine_version') == refit.get('engine_version'),
           'same_settings': frozen.get('settings') == refit.get('settings')}
    fd, rd = frozen['diagnostics'], refit['diagnostics']
    out['rhat_max_frozen'], out['rhat_max_refit'] = fd['rhat_max'], rd['rhat_max']
    out['same_model'] = bool(fd['free_parameters'] == rd['free_parameters'] and fd['n_scalars'] == rd['n_scalars']
                             and fd['dims'] == rd['dims'] and fd['dropped_channels'] == rd['dropped_channels'])
    same_keys, finite, ratios = True, True, []
    rel = None
    for name, key in (('totals', _TOTAL_KEY), ('cells', _CELL_KEY)):
        a = {tuple(x.get(k) for k in key): x for x in frozen.get(name) or []}
        b = {tuple(x.get(k) for k in key): x for x in refit.get(name) or []}
        same_keys &= bool(a) and len(a) == len(frozen[name]) and len(b) == len(refit[name]) and a.keys() == b.keys()
        finite &= all(_finite(x.get(v)) for x in list(a.values()) + list(b.values()) for v in _VALUES)
        for k, x in a.items():
            if k in b and finite:
                half = (x['hi'] - x['lo']) / 2
                if half > 0:
                    ratios.append(abs(x['contribution'] - b[k]['contribution']) / half)
        if name == 'totals' and a and finite and a.keys() & b.keys():
            scale = max(abs(x['contribution']) for x in a.values()) or 1.0
            rel = max(abs(x['contribution'] - b[k]['contribution']) for k, x in a.items() if k in b) / scale
    out['same_keys'], out['finite_outputs'] = bool(same_keys), bool(finite)
    out['reproduction_max_rel_dev'] = float(rel) if rel is not None else None
    out['max_dev_in_half_widths'] = float(max(ratios)) if ratios else None
    out['agrees'] = bool(ratios and max(ratios) < AGREEMENT_HALF_WIDTHS)
    out['reproduced'] = bool(out['same_versions'] and out['same_settings'] and out['same_model'] and out['same_keys']
                             and out['finite_outputs'] and out['agrees'])
    return out


def _finite(v) -> bool:
    try:
        return bool(np.isfinite(float(v)))
    except (TypeError, ValueError):
        return False


def frozen_acceptance(study) -> dict:
    """The acceptance rules of the freeze record, which the checks use; the study's current rules
    must equal them (a changed configuration must not relabel a stored refit)."""
    frozen = json.loads((study.results_dir / 'freeze.json').read_text())['acceptance']
    if frozen != study.acceptance:
        raise RuntimeError(f'the acceptance rules in the configuration differ from the freeze record: {study.acceptance} != {frozen}')
    return frozen


def refit_verdict(acceptance: dict, engine: dict) -> dict:
    """The refit judged on its own monitored quantities by the supplied (frozen) acceptance rules."""
    v, why = results.verdict(SimpleNamespace(acceptance=acceptance), {'run': {'status': 'ok'}, 'engine': engine})
    return {'refit_verdict': v, 'refit_verdict_detail': why}


def totals_check(fit_key: str, arrays: dict, channels: list, rules: dict) -> tuple[list, dict]:
    """The national totals (sum over geographies of each channel's window contribution, per chain and
    draw, from the (chain, draw, geo, channel) arrays the adapter monitors) judged by the frozen
    acceptance rules. A total with a non-finite draw fails; an exactly constant total is counted, not
    judged. Returns one row per total and the per-fit summary."""
    rows = []
    for w in ('train', 'test'):
        tot = np.asarray(arrays[f'contribution_{w}'], float).sum(axis=2)
        for ci, ch in enumerate(channels):
            x = tot[:, :, ci]
            finite = bool(np.isfinite(x).all())
            const = bool(finite and np.ptp(x) == 0)
            judge = finite and not const
            rows.append({'fit': fit_key, 'window': w, 'channel': ch, 'finite': finite, 'constant': const,
                         'rhat': float(_diag.rhat(x)) if judge else None,
                         'ess_bulk': float(_diag.ess_bulk(x)) if judge else None,
                         'ess_tail': float(_diag.ess_tail(x)) if judge else None})
    judged = [x for x in rows if x['finite'] and not x['constant']]
    out = dict(totals=len(rows), totals_constant=sum(x['constant'] for x in rows),
               totals_rhat_max=max((x['rhat'] for x in judged), default=None),
               totals_ess_bulk_min=min((x['ess_bulk'] for x in judged), default=None),
               totals_ess_tail_min=min((x['ess_tail'] for x in judged), default=None),
               totals_finite=all(x['finite'] for x in rows) and all(np.isfinite([x['rhat'], x['ess_bulk'], x['ess_tail']]).all() for x in judged))
    out['totals_pass'] = bool(out['totals_finite'] and judged and out['totals_rhat_max'] <= rules['rhat_max']
                              and out['totals_ess_bulk_min'] >= rules['ess_bulk_min'] and out['totals_ess_tail_min'] >= rules['ess_tail_min'])
    return rows, out


def saturation(stats: dict) -> tuple[str | None, int | None]:
    """(statistic used, number of draws at the maximum tree depth): nutpie's maxdepth_reached, else
    a tree_depth or depth statistic at MAX_DEPTH, else unknown."""
    if 'maxdepth_reached' in stats:
        return 'maxdepth_reached', int(np.asarray(stats['maxdepth_reached']).sum())
    for name in ('tree_depth', 'depth'):
        if name in stats:
            return name, int((np.asarray(stats[name]) >= MAX_DEPTH).sum())
    return None, None


def _frozen_record(study, fit: Fit) -> dict:
    cell = fit.cell
    return json.loads((study.results_dir / 'fits' / 'eval' / cell.family / cell.profile
                       / (cell.configuration.replace('/', '__') + ('' if fit.variant == 'base' else f'__{fit.variant}'))
                       / f'{fit.dataset.key}.json').read_text())


def _fits(study) -> list:
    frozen = json.loads((study.results_dir / 'freeze.json').read_text())
    variants = frozen['roster']['variants']
    sc = pd.read_csv(study.results_dir / 'scorecard.csv')
    rows = sc[(sc['stage'] == 'eval') & (sc['verdict'] == 'accepted') & (sc['configuration'] == CONFIGURATION)]
    out = []
    for _, r in rows.sort_values(['family', 'profile', 'dataset']).iterrows():
        cell = Cell.parse(r['cell'])
        out.append(Fit(cell, Dataset.parse(r['dataset']), variants.get(cell.key, 'base')))
    return out


def _target(out_dir: Path, fit: Fit) -> Path:
    return out_dir / f'{fit.key.replace("/", "__")}.json'


def main(only: list) -> None:
    study = load()
    out_dir = study.results_dir / 'sensitivity' / 's6'
    out_dir.mkdir(parents=True, exist_ok=True)
    acceptance = frozen_acceptance(study)
    rules = acceptance['bayesian']
    captured = {}

    real_summarize = _diag.summarize

    def capture_summarize(arrays):
        captured['arrays'] = {k: np.asarray(v) for k, v in arrays.items() if k.startswith('contribution_')}
        return real_summarize(arrays)
    _diag.summarize = capture_summarize
    from pymc_marketing.mmm.multidimensional import MMM
    real_fit = MMM.fit

    def capture_fit(self, *a, **k):
        r = real_fit(self, *a, **k)
        captured['stats'] = {k_: np.asarray(v) for k_, v in self.idata['sample_stats'].data_vars.items()}
        return r
    MMM.fit = capture_fit

    for fit in _fits(study):
        cell = fit.cell
        if only and not any(o in fit.key for o in only):
            continue
        target = _target(out_dir, fit)
        if target.exists():
            print(f'{fit.key}: done', flush=True)
            continue
        rec = _frozen_record(study, fit)
        variant = study.variant_settings('pymc', fit.variant)
        if variant:
            os.environ['OSSTUDY_SET'] = json.dumps(variant)
        else:
            os.environ.pop('OSSTUDY_SET', None)
        os.environ['OSSTUDY_CHAINS'] = str(study.engine_settings('pymc').get('chains', 4))
        captured.clear()
        t0 = time.monotonic()
        tmp = out_dir / f'{target.stem}.engine.json'
        eng.run(cell.configuration, fit.dataset.key, str(tmp))
        elapsed = time.monotonic() - t0
        engine = json.loads(tmp.read_text())
        tmp.unlink()
        check = {'fit': fit.key, 'cell': cell.key, 'dataset': fit.dataset.key, 'settings_variant': fit.variant,
                 'status': engine.get('status'), 'refit_min': round(elapsed / 60, 2),
                 'engine_version_frozen': rec['engine']['engine_version'], 'engine_version_refit': engine.get('engine_version'),
                 'same_versions': rec['engine']['engine_version'] == engine.get('engine_version')}
        if engine.get('status') == 'ok':
            check.update(reproduction(rec['engine'], engine))
            check.update(refit_verdict(acceptance, engine))
            channels = [x['channel'] for x in engine['totals'] if x['window'] == 'train' and x['channel'] not in engine['diagnostics']['dropped_channels']]
            rows, summary = totals_check(fit.key, captured['arrays'], channels, rules)
            check.update(summary)
            stats = captured.get('stats', {})
            check['sample_stats'] = sorted(stats)
            check['saturation_source'], check['tree_depth_saturated'] = saturation(stats)
            check['channels'] = rows
        target.write_text(json.dumps({'check': check, 'engine': engine}, indent=1, default=float))
        print(_line(check), flush=True)
    summarize(study, out_dir)


def recheck() -> None:
    """Recompute the reproduction fields and the refit verdict of every stored refit from its saved
    output and the frozen record; the totals, saturation and timing results are kept."""
    study = load()
    out_dir = study.results_dir / 'sensitivity' / 's6'
    acceptance = frozen_acceptance(study)
    for fit in _fits(study):
        target = _target(out_dir, fit)
        if not target.exists():
            continue
        stored = json.loads(target.read_text())
        check, engine = stored['check'], stored['engine']
        if engine.get('status') == 'ok':
            check.update(reproduction(_frozen_record(study, fit)['engine'], engine))
            check.update(refit_verdict(acceptance, engine))
            check.pop('bitwise', None)
            check.pop('within_mc_error', None)
            for row in check.get('channels', []):       # rows from the first run: a judged row had finite draws
                row.setdefault('finite', bool(row['constant'] or (row['rhat'] is not None and np.isfinite(row['rhat']))))
        target.write_text(json.dumps({'check': check, 'engine': engine}, indent=1, default=float))
        print(_line(check), flush=True)
    summarize(study, out_dir)


def _line(check: dict) -> str:
    return (f'{check["fit"]}: {check["status"]} in {check["refit_min"]} min; reproduced {check.get("reproduced")} '
            f'(rel dev {check.get("reproduction_max_rel_dev") or float("nan"):.1e}, {check.get("max_dev_in_half_widths") or float("nan"):.3f} half-widths); '
            f'refit verdict {check.get("refit_verdict")}; totals R-hat max {check.get("totals_rhat_max")}, '
            f'ESS min {check.get("totals_ess_bulk_min")}/{check.get("totals_ess_tail_min")}, pass {check.get("totals_pass")}; '
            f'saturated {check.get("tree_depth_saturated")} ({check.get("saturation_source")})')


def summarize(study, out_dir: Path) -> None:
    checks = [json.loads(p.read_text())['check'] for p in sorted(out_dir.glob('*.json'))]
    if not checks:
        return
    per_fit = pd.DataFrame([{k: v for k, v in c.items() if k not in ('channels', 'sample_stats')} for c in checks])
    per_fit.to_csv(study.results_dir / 'sensitivity' / 's6_pymc_geo_totals.csv', index=False)
    pd.DataFrame([x for c in checks for x in c.get('channels', [])]).to_csv(
        study.results_dir / 'sensitivity' / 's6_pymc_geo_totals_channels.csv', index=False)
    ok = per_fit[per_fit['status'] == 'ok']
    print(f'{len(per_fit)} refits, {len(ok)} completed; reproduced {int(ok["reproduced"].sum())} '
          f'(largest relative deviation of a total {ok["reproduction_max_rel_dev"].max():.1e}, largest deviation {ok["max_dev_in_half_widths"].max():.3f} half-widths); '
          f'refits accepted on their own diagnostics {int((ok["refit_verdict"] == "accepted").sum())}; '
          f'totals pass {int(ok["totals_pass"].sum())}; saturated draws > 0 in {int((ok["tree_depth_saturated"].fillna(0) > 0).sum())}; '
          f'machine-minutes {ok["refit_min"].sum():.0f}')


if __name__ == '__main__':
    if sys.argv[1:] == ['--recheck']:
        recheck()
    else:
        main(sys.argv[1:])
