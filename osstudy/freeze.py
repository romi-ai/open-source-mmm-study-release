"""Freeze, environment locks and the evaluation run (protocol sections 6, 7 and 9).

`write_locks`   envs/<version>/: pip freeze of every environment, the R session and package
                versions, the pinned sources and patches, the machine.
`write_freeze`  results/<version>/freeze.json: before any evaluation seed is generated, the engine
                settings as each adapter runs them (base and repaired), package versions, acceptance
                rules, the evaluation seeds, the effective screen decisions and the evaluation roster
                with its forecast and each cell's settings variant. Refused until every cell is
                screened and every repair-eligible cell has its repair decision. Written once; a
                second call refuses to overwrite it.
`settings_drift` what the adapters would run with now against the freeze record (settings, repaired
                settings, engine versions, adapter code); `run_evaluation` refuses to dispatch on any
                difference, so an environment flag or a code change cannot pass the configuration hash.
`verify_fits`   every stored fit record of a stage against the freeze: recorded effective settings,
                engine version, adapter code and roster variant.
`run_evaluation` fits the roster's cells on the evaluation datasets at their frozen settings variant,
                one at a time, seed by seed within each profile block so an interruption leaves whole
                seeds; failed fits stay failed; a fit is not started unless its full deadline fits
                the remaining budget; a dataset that failed its audit is recorded as excluded and
                not fitted (`record_excluded`, decisions.md D12).
"""
from __future__ import annotations

import json
import subprocess

from . import results, runner, screen
from .config import ENVS, R_LIB, ROOT, THIRD_PARTY, Cell, Dataset, Fit, Study, child_env


def _run(cmd: list, **kw) -> str:
    """A lock command's output; a command that fails leaves no lock behind."""
    proc = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if proc.returncode != 0:
        raise RuntimeError(f'lock command failed ({proc.returncode}): {" ".join(str(c) for c in cmd[:3])} ...: {proc.stderr[-500:]}')
    return proc.stdout


def write_locks(study: Study) -> list:
    d = ROOT / 'envs' / study.version
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for name, python in ENVS.items():
        frz = _run([str(python), '-m', 'pip', 'freeze'])
        ver = _run([str(python), '-V']).strip()
        p = d / f'{name}.lock.txt'
        p.write_text(f'# {ver}; environment {python.parent.parent.name}\n{frz}')
        out.append(p)
    r = _run(['Rscript', '-e', (
        '.libPaths(c(file.path(Sys.getenv("OSSTUDY_R_LIB"), "patched"), Sys.getenv("OSSTUDY_R_LIB"), .libPaths()));'
        'cat(R.version.string, "\\n");'
        'for (p in c("Robyn", "prophet", "siMMMulator", "msm", "dplyr", "data.table", "jsonlite", "reticulate", "nloptr", "glmnet", "lares", "rstan", "doParallel", "foreach"))'
        ' cat(p, tryCatch(as.character(packageVersion(p)), error = function(e) "not installed"), "\\n")')],
        env=child_env(OSSTUDY_R_LIB=R_LIB))
    p = d / 'r.lock.txt'
    p.write_text(r)
    out.append(p)
    sources = {}
    for repo in ('mmm-param-recovery', 'meridian', 'siMMMulator'):
        sources[repo] = _run(['git', '-C', str(THIRD_PARTY / repo), 'rev-parse', 'HEAD']).strip()
    patches = sorted(q.name for q in (ROOT / 'osstudy' / 'generators' / 'patches').glob('*.patch'))
    p = d / 'sources.json'
    p.write_text(json.dumps({'pinned_commits': sources, 'patches': patches,
                             'patch_sha256': {q: results.sha256_files(ROOT / 'osstudy' / 'generators' / 'patches' / q) for q in patches},
                             'machine': runner.hardware(), 'power': runner.power_source(), 'recorded_at': results.now()}, indent=1))
    out.append(p)
    return out


def adapter_settings(study: Study) -> dict:
    """The settings every configuration runs with, as its adapter records them; under `repair`, the
    settings of the repaired configuration where the platform has one."""
    out = {}
    for conf in study.configurations:
        platform = conf.split('/')[0]
        python = ENVS[runner.ENGINE_ENV[platform]]
        code = f'import json; from osstudy.engines.{platform} import settings_for, engine_version; print(json.dumps({{"settings": settings_for("{conf}"), "engine_version": engine_version()}}))'

        def read(**env):
            proc = subprocess.run([str(python), '-c', code], capture_output=True, text=True, cwd=ROOT, env=child_env(OSSTUDY_CONFIG=study.path, **env))
            if proc.returncode != 0:
                raise RuntimeError(f'{conf}: cannot read adapter settings: {proc.stderr[-500:]}')
            return json.loads(proc.stdout.strip().splitlines()[-1])
        out[conf] = read()
        out[conf]['adapter_sha256'] = results.adapter_hash(platform)
        repair = study.variant_settings(platform, screen.REPAIR)
        if repair:
            out[conf]['repair'] = read(OSSTUDY_SET=json.dumps(repair))['settings']
    return out


def freeze_path(study: Study):
    return study.results_dir / 'freeze.json'


def write_freeze(study: Study) -> dict:
    p = freeze_path(study)
    if p.exists():
        raise SystemExit(f'{p} exists: the study is frozen. A change after the freeze is a protocol revision, not a rerun.')
    screened = screen.read_screen(study)
    missing = [c.key for c in study.cells() if c.key not in screened or screened[c.key].get('decision') == 'pending']
    if missing:
        raise SystemExit(f'{len(missing)} cells have no screening decision yet (first: {missing[0]}); run `screen`')
    repairs = screen.read_repair(study)
    unrepaired = [k for k, d in screened.items() if screen.repair_eligible(study, d)
                  and (k not in repairs or repairs[k].get('decision') == 'pending')]
    if unrepaired:
        raise SystemExit(f'{len(unrepaired)} cells eligible for the repaired configuration have no repair decision yet '
                         f'(first: {unrepaired[0]}); run `repair`')
    decisions = screen.effective_decisions(study)
    roster = screen.forecast_roster(study)
    write_locks(study)
    freeze = {
        'frozen_at': results.now(), 'version': study.version,
        'commit': results._git('rev-parse', '--short', 'HEAD'),
        'dirty': bool(results._git('status', '--porcelain', '--', 'osstudy', 'configs')),
        'config_sha256': results.sha256_files(study.path),
        'configurations': adapter_settings(study), 'acceptance': study.acceptance, 'execution': study.execution,
        'scoring': study.raw['scoring'],
        'evaluation_seeds': {ds.key: study.dataset_seed(ds) for ds in study.datasets('eval')},
        'screen': {k: {kk: v[kk] for kk in ('decision', 'category', 'reason', 'settings_variant', 'screen_decision', 'repair_decision')
                       if kk in v} for k, v in decisions.items()},
        'repair': {'rule': 'protocol section 7: one documented repaired configuration per cell rejected as unconverged, '
                           'same development datasets and acceptance rules (decisions.md D10)',
                   'settings': study.repair_settings},
        'unconfigured': study.raw.get('unconfigured', {}),
        'roster': roster,
    }
    results.write_json(p, freeze)
    results.write_json(screen.roster_path(study), roster)
    return freeze


SETTINGS_KEYS = ('settings', 'repair', 'engine_version', 'adapter_sha256')


def _effective(settings: dict) -> dict:
    """An adapter's settings without the fields that only describe how they were reached."""
    return {k: v for k, v in settings.items() if k not in ('development_overrides', 'quick')}


def settings_drift(study: Study, frozen: dict, current: dict | None = None) -> list:
    """What differs between the settings every configuration would run with now (as the adapters
    report them: `adapter_settings`, or `current`) and the freeze record: settings, repaired
    settings, engine versions and adapter code. Empty when the evaluation would run as frozen."""
    current = adapter_settings(study) if current is None else current
    out = []
    for conf, fz in frozen['configurations'].items():
        now = current.get(conf)
        if now is None:
            out.append(f'{conf}: no adapter settings')
            continue
        for key in SETTINGS_KEYS:
            a, b = fz.get(key), now.get(key)
            if key in ('settings', 'repair') and a is not None and b is not None:
                a, b = _effective(a), _effective(b)
                diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
                if diff:
                    out.append(f'{conf}: {key} differ in {diff}: frozen {[a.get(k) for k in diff]}, now {[b.get(k) for k in diff]}')
            elif a != b:
                out.append(f'{conf}: {key} frozen {a!r}, now {b!r}')
    return out


def verify_fits(study: Study, stage: str = 'eval') -> dict:
    """Every fit record of a stage against the freeze: the adapter's recorded effective settings
    equal the frozen settings of the fit's variant, the engine version and the adapter code hash
    equal the frozen ones, the cell is on the roster and the variant is the roster's. A record
    without adapter settings (a fit that did not finish) is counted, its provenance and roster
    checked, and its missing settings reported. Returns the counts and the mismatches."""
    frozen = json.loads(freeze_path(study).read_text())
    roster, variants = set(frozen['roster']['cells']), frozen['roster'].get('variants', {})
    fits, without_settings, mismatches = 0, 0, []
    for p in sorted((study.results_dir / 'fits' / stage).glob('**/*.json')):
        rec = json.loads(p.read_text())
        run, eng = rec['run'], rec.get('engine') or {}
        fits += 1
        name, cell, variant = run['fit'], run['cell'], run.get('settings_variant', 'base')
        fz = frozen['configurations'].get(cell.split('/', 2)[2])
        if fz is None:
            mismatches.append(f'{name}: configuration not in the freeze')
            continue
        if (rec.get('provenance') or {}).get('adapter_sha256') != fz['adapter_sha256'][:16]:
            mismatches.append(f'{name}: adapter code {(rec.get("provenance") or {}).get("adapter_sha256")}')
        if stage == 'eval':
            if cell not in roster:
                mismatches.append(f'{name}: cell not on the roster')
            elif variants.get(cell, 'base') != variant:
                mismatches.append(f'{name}: variant {variant!r}, the roster says {variants.get(cell, "base")!r}')
        if 'settings' not in eng:
            without_settings += 1
            mismatches.append(f'{name}: no adapter settings recorded (status {run.get("status")!r})')
            continue
        expected = fz.get('repair') if variant != 'base' else fz.get('settings')
        if expected is None:
            mismatches.append(f'{name}: the freeze has no {variant!r} settings for its configuration')
            continue
        a, b = _effective(expected), _effective(eng['settings'])
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        if diff:
            mismatches.append(f'{name}: settings differ in {diff}')
        if eng['settings'].get('quick'):
            mismatches.append(f'{name}: quick mode')
        if eng.get('engine_version') != fz.get('engine_version'):
            mismatches.append(f'{name}: engine version {eng.get("engine_version")!r}')
    return {'stage': stage, 'fits': fits, 'without_settings': without_settings, 'mismatches': mismatches}


def excluded_path(study: Study):
    return study.results_dir / 'excluded_datasets.json'


def record_excluded(study: Study) -> dict:
    """Evaluation datasets that were generated and FAILED their audit: they are not fitted (protocol
    section 3: a generator's validation failure is recorded as a generator limitation, not
    substituted), for every cell that uses them, so the replicates of a family and profile drop
    alike for every platform. Written to results/<version>/excluded_datasets.json. A dataset that
    was not generated at all is not excluded: evaluation refuses to run without it."""
    out = {}
    for ds in study.datasets('eval'):
        p = study.truth_dir / ds.key / 'audit.json'
        if p.exists():
            bad = [f for f in json.loads(p.read_text())['findings'] if not f['ok']]
            if bad:
                out[ds.key] = '; '.join(f"{f['check']}: {f['detail']}" for f in bad)
    results.write_json(excluded_path(study), {'recorded_at': results.now(), 'datasets': out})
    return out


def run_evaluation(study: Study, log=print) -> None:
    p = freeze_path(study)
    if not p.exists():
        raise SystemExit('not frozen: run `freeze` first')
    frozen = json.loads(p.read_text())
    if frozen['config_sha256'] != results.sha256_files(study.path):
        raise SystemExit('the configuration changed since the freeze; evaluation refuses to run on unfrozen settings')
    drift = settings_drift(study, frozen)
    if drift:
        raise SystemExit('the settings the adapters would run with differ from the freeze; evaluation refuses to run on '
                         'unfrozen settings:\n  ' + '\n  '.join(drift))
    cells = [Cell.parse(k) for k in frozen['roster']['cells']]
    variants = frozen['roster'].get('variants', {})
    n_eval = int(study.raw['stages']['eval'])
    excluded = record_excluded(study)
    for key, why in excluded.items():
        log(f'{key}: failed its audit and is not fitted ({why}); a generator limitation, decisions.md D12')
    for profile in study.raw['screen_order']['profiles']:
        block = [c for c in cells if c.profile == profile]
        for k in range(1, n_eval + 1):
            for cell in block:
                fit = Fit(cell, Dataset(cell.family, cell.profile, 'eval', k), variants.get(cell.key, 'base'))
                if fit.dataset.key in excluded:
                    continue
                existing = results.read(study, fit)
                if existing is not None and existing['run']['status'] != 'void_sleep':
                    continue
                ok, why = screen.dataset_admitted(study, fit.dataset)
                if not ok:
                    raise SystemExit(f'evaluate: {why}; run `generate --stage eval`')
                for _ in range(1 + screen.MAX_SLEEP_REATTEMPTS):
                    ok, why = results.budget_allows(study, 'eval')
                    if not ok:
                        log(f'STOPPED: {why}. Remaining fits are budget-limited; incomplete blocks are labelled in the report.')
                        return
                    runner.wait_for_quiet(log)
                    res = runner.run_fit(fit, study)
                    v, reason = results.verdict(study, res)
                    log(f'{fit.key}: {v} in {res["run"]["runtime_s"] / 60:.2f} min' + (f' ({str(reason)[:140]})' if v != 'accepted' else ''))
                    if res['run']['status'] != 'void_sleep':
                        break
    log('evaluation complete: every roster fit has a result')
