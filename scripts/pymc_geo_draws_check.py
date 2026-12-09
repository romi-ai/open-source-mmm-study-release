"""Why a refit of PyMC-Marketing's geographic model does not repeat the frozen draws
(decisions.md D66; the paper's Appendix A, item 19). Never writes under the frozen fits.

S6 (scripts/pymc_geo_totals_check.py) refitted the 56 accepted geographic evaluation fits at their
frozen settings and seeds. None repeated the frozen draws, though national refits do. This script
fits one dataset several times, each time in a fresh process started as the study's runner starts
a fit (python -m osstudy.engines.pymc), and changes two things only:

  the hash seed   Python's PYTHONHASHSEED. The study never set it, so every process drew its own.
  the adapter     the released files, or the four frozen files that make up PyMC-Marketing's
                  fingerprint (frozen_adapters/), put in place of the released ones in a temporary
                  copy of the package; the copy's fingerprint is checked against the freeze record.

  the cache       PyTensor keeps the code it compiles for Numba in a cache in the user's home
                  directory, shared by everything run on the machine (numba__cache, with
                  numba__fastmath on). A run uses that shared cache, or a new empty directory, or
                  the directory an earlier run of this script filled, or no cache.

Runs (RUNS below): the geographic model with the released adapter at hash seed 0, twice, and at
hash seed 1; the geographic model with the frozen adapter at hash seed 0; the national model, at
the repaired setting its cell was admitted at, with the released adapter at hash seeds 0 and 1;
then, at hash seed 0 with the released adapter, the geographic model with a new empty cache, with
that cache as the run before left it, and with the cache off, and the national model with a new
empty cache; and the geographic model with a copy of the shared cache reduced to its state before
the frozen fit began (every index file, and the compiled files written before the frozen record's
start time; approximate, since a file rewritten later is lost). The shared cache is never emptied
or changed by the runs that do not use it.

Two outputs agree exactly when every contribution total and every cell (mean and both interval
ends) is equal as stored. Each run is compared with every other run of its configuration, with
the frozen record, and (geographic runs) with the S6 refit of the same fit.

Outputs under results/<version>/sensitivity/: s6_draws/<run>.json (the adapter's output and the
run's own record) and s6_draws_check.json (the runs and the comparisons). Resumable: a run with a
completed output is not fitted again.

    .venv-oss/bin/python scripts/pymc_geo_draws_check.py
    .venv-oss/bin/python scripts/pymc_geo_draws_check.py --recheck

--recheck recomputes the comparisons from the stored outputs; no fit is run.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from osstudy import results  # noqa: E402
from osstudy.config import ENVS, child_env, load  # noqa: E402

DATASET = 'google-reference-e02'
FAMILY, PROFILE = 'google', 'reference'
# run -> (configuration, settings variant, adapter, hash seed, cache: shared | new | again | off | asof)
RUNS = {
    'geo_released_hash0_a': ('pymc/geo', 'base', 'released', '0', 'shared'),
    'geo_released_hash0_b': ('pymc/geo', 'base', 'released', '0', 'shared'),
    'geo_released_hash1': ('pymc/geo', 'base', 'released', '1', 'shared'),
    'geo_frozen_hash0': ('pymc/geo', 'base', 'frozen', '0', 'shared'),
    'national_released_hash0': ('pymc/national', 'repair', 'released', '0', 'shared'),
    'national_released_hash1': ('pymc/national', 'repair', 'released', '1', 'shared'),
    'geo_cache_new': ('pymc/geo', 'base', 'released', '0', 'new'),
    'geo_cache_again': ('pymc/geo', 'base', 'released', '0', 'again'),
    'geo_cache_off': ('pymc/geo', 'base', 'released', '0', 'off'),
    'national_cache_new': ('pymc/national', 'repair', 'released', '0', 'new'),
    'geo_cache_asof_frozen': ('pymc/geo', 'base', 'released', '0', 'asof'),
}
SHARED_CACHE = Path.home() / '.pytensor' / 'numba'      # PyTensor's default: base_compiledir / numba
CACHE_DIR = Path(tempfile.gettempdir()) / 'osstudy_s6_draws_cache'      # the directory of the runs with their own cache
FROZEN_FILES = ('bundle.py', 'engines/pymc.py', 'engines/_common.py', 'engines/_diag.py')     # the files of results.adapter_hash('pymc')
DEADLINE_S = 30 * 60        # the study's deadline per fit
_KEYS = {'totals': ('product', 'channel', 'window'), 'cells': ('product', 'geography', 'channel', 'window')}
_VALUES = ('contribution', 'lo', 'hi')


def compare(a: dict, b: dict) -> dict:
    """Two adapter outputs. `identical`: the same totals and cells, keyed alike, with every value
    exactly equal. `max_rel_dev`: the largest difference of a contribution total, relative to a's
    largest total. `max_dev_in_half_widths`: the largest difference of a total or cell in units of
    a's interval half-width (the measure S6 reports against the frozen record)."""
    identical, n, rel, ratios = True, 0, None, []
    for name, key in _KEYS.items():
        x = {tuple(r.get(k) for k in key): r for r in a.get(name) or []}
        y = {tuple(r.get(k) for k in key): r for r in b.get(name) or []}
        if not x or x.keys() != y.keys() or len(x) != len(a[name]) or len(y) != len(b[name]):
            return {'identical': False, 'same_keys': False, 'values': 0, 'max_rel_dev': None, 'max_dev_in_half_widths': None}
        for k, r in x.items():
            for v in _VALUES:
                n += 1
                identical &= r[v] == y[k][v]
            half = (r['hi'] - r['lo']) / 2
            if half > 0:
                ratios.append(abs(r['contribution'] - y[k]['contribution']) / half)
        if name == 'totals':
            scale = max(abs(r['contribution']) for r in x.values()) or 1.0
            rel = max(abs(r['contribution'] - y[k]['contribution']) for k, r in x.items()) / scale
    return {'identical': bool(identical), 'same_keys': True, 'values': n, 'max_rel_dev': float(rel),
            'max_dev_in_half_widths': float(max(ratios)) if ratios else None}


def frozen_package(tmp: Path) -> Path:
    """A copy of the package under `tmp` with the frozen adapter files in place of the released ones."""
    shutil.copytree(ROOT / 'osstudy', tmp / 'osstudy', ignore=shutil.ignore_patterns('__pycache__', 'viewer_static'))
    for rel in FROZEN_FILES:
        shutil.copyfile(ROOT / 'frozen_adapters' / rel, tmp / 'osstudy' / rel)
    return tmp


def frozen_record(study, configuration: str, variant: str) -> dict:
    name = configuration.replace('/', '__') + ('' if variant == 'base' else f'__{variant}')
    return json.loads((study.results_dir / 'fits' / 'eval' / FAMILY / PROFILE / name / f'{DATASET}.json').read_text())


def fit(study, run: str, target: Path) -> None:
    configuration, variant, adapter, hash_seed, cache = RUNS[run]
    flags = 'cxx='        # the adapter's own setting when PYTENSOR_FLAGS is unset
    if cache == 'new':
        shutil.rmtree(CACHE_DIR, ignore_errors=True)
        CACHE_DIR.mkdir(parents=True)
    if cache == 'asof':
        from datetime import datetime
        start = datetime.fromisoformat(frozen_record(study, configuration, variant)['run']['started_at']).timestamp()
        shutil.rmtree(CACHE_DIR, ignore_errors=True)
        (CACHE_DIR / 'numba').mkdir(parents=True)
        for f in SHARED_CACHE.iterdir():
            if f.is_file() and (f.suffix == '.nbi' or f.stat().st_mtime < start):
                shutil.copy2(f, CACHE_DIR / 'numba' / f.name)      # with its times
    if cache in ('new', 'again', 'asof'):
        if cache == 'again' and not any(CACHE_DIR.rglob('*.nbi')):
            raise RuntimeError('the run that fills the cache has to come first')
        flags += f',base_compiledir={CACHE_DIR}'
    if cache == 'off':
        flags += ',numba__cache=False'
    overrides = study.variant_settings('pymc', variant)
    chains = study.engine_settings('pymc').get('chains')
    with tempfile.TemporaryDirectory() as tmp:
        package = frozen_package(Path(tmp)) if adapter == 'frozen' else ROOT
        fingerprint = results.adapter_hash('pymc', package / 'osstudy')
        if adapter == 'frozen' and fingerprint != frozen_record(study, configuration, variant)['provenance']['adapter_sha256']:
            raise RuntimeError('the frozen adapter files do not reproduce the fingerprint of the frozen record')
        output = Path(tmp) / 'engine_output.json'
        env = child_env(OSSTUDY_CONFIG=study.path, PYTHONHASHSEED=hash_seed, **({'OSSTUDY_CHAINS': chains} if chains is not None else {}),
                        **({'OSSTUDY_SET': json.dumps(overrides)} if overrides else {}))
        env['PYTHONPATH'] = str(package)
        files_before = len(list(CACHE_DIR.rglob('*.nb?'))) if cache == 'asof' else None
        if cache != 'shared':
            env['PYTENSOR_FLAGS'] = flags
        t0 = time.monotonic()
        proc = subprocess.run([str(ENVS['pymc']), '-m', 'osstudy.engines.pymc', configuration, DATASET, str(output)], cwd=package, env=env,
                              capture_output=True, text=True, timeout=DEADLINE_S)
        minutes = (time.monotonic() - t0) / 60
        engine = json.loads(output.read_text()) if output.exists() else {'status': 'failed', 'error': proc.stderr[-2000:]}
    record = {'run': run, 'dataset': DATASET, 'configuration': configuration, 'settings_variant': variant, 'adapter': adapter,
              'adapter_sha256': fingerprint, 'hash_seed': hash_seed, 'cache': cache, 'minutes': round(minutes, 3), 'returncode': proc.returncode,
              'cache_files_after': len(list(CACHE_DIR.rglob('*.nb?'))) if cache in ('new', 'again', 'asof') else None,
              **({'cache_files_before': files_before} if cache == 'asof' else {})}
    target.write_text(json.dumps({'check': record, 'engine': engine}, indent=1))


def summarize(study, out_dir: Path) -> dict:
    stored = {run: json.loads((out_dir / f'{run}.json').read_text()) for run in RUNS if (out_dir / f'{run}.json').exists()}
    ok = {run: d['engine'] for run, d in stored.items() if d['engine'].get('status') == 'ok'}
    runs = {run: {**d['check'], 'status': d['engine'].get('status'), 'engine_version': d['engine'].get('engine_version'),
                  'rhat_max': (d['engine'].get('diagnostics') or {}).get('rhat_max')} for run, d in stored.items()}
    between = [{'a': a, 'b': b, **compare(ok[a], ok[b])} for i, a in enumerate(ok) for b in list(ok)[i + 1:] if RUNS[a][0] == RUNS[b][0]]
    against_frozen, against_s6 = {}, {}
    for run, engine in ok.items():
        configuration, variant = RUNS[run][:2]
        frozen = frozen_record(study, configuration, variant)['engine']
        against_frozen[run] = {'same_versions': frozen.get('engine_version') == engine.get('engine_version'),
                               'same_settings': frozen.get('settings') == engine.get('settings'), **compare(frozen, engine)}
        s6 = study.results_dir / 'sensitivity' / 's6' / f"{configuration.replace('/', '__')}@{DATASET}.json"
        if configuration == 'pymc/geo' and s6.exists():
            against_s6[run] = compare(json.loads(s6.read_text())['engine'], engine)
    summary = {'dataset': DATASET, 'runs': runs, 'minutes_total': round(sum(r['minutes'] for r in runs.values()), 2),
               'between_runs': between, 'against_frozen_record': against_frozen, 'against_s6_refit': against_s6}
    (study.results_dir / 'sensitivity' / 's6_draws_check.json').write_text(json.dumps(summary, indent=1))
    return summary


def main(recheck: bool) -> None:
    study = load()
    out_dir = study.results_dir / 'sensitivity' / 's6_draws'
    out_dir.mkdir(parents=True, exist_ok=True)
    for run in RUNS if not recheck else ():
        target = out_dir / f'{run}.json'
        if target.exists() and json.loads(target.read_text())['engine'].get('status') == 'ok':
            print(f'{run}: stored')
            continue
        fit(study, run, target)
        d = json.loads(target.read_text())
        print(f"{run}: {d['engine'].get('status')} in {d['check']['minutes']:.2f} min", flush=True)
    summary = summarize(study, out_dir)
    for c in summary['between_runs']:
        print(f"{c['a']} vs {c['b']}: {'identical' if c['identical'] else 'different'} (largest relative deviation of a total {c['max_rel_dev']:.3g})")
    for name in ('against_frozen_record', 'against_s6_refit'):
        for run, c in summary[name].items():
            print(f"{name}, {run}: {'identical' if c['identical'] else 'different'} (largest relative deviation of a total {c['max_rel_dev']:.3g})")
    print(f"machine time: {summary['minutes_total']} minutes")


if __name__ == '__main__':
    main('--recheck' in sys.argv[1:])
