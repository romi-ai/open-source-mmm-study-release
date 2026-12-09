"""Command line of the oss_laptop_v1 study:  python -m osstudy <command>   (driver environment)

    generate --stage dev|eval [--family F] [--profile P] [--force]
                              run each dataset's generator adapter in its own environment, write the
                              observed and truth bundles, audit them (osstudy/audit.py); a dataset
                              with a failed check is not fitted. Evaluation datasets are generated
                              only after `freeze`.
    audit                     the audit findings of every generated dataset
    fit <cell> <dataset> [--development] [--note TEXT] [--set k=v ...]
                              one fit under the execution rules. --development: an adapter or settings
                              development attempt (logged, counted in the development allowance, not
                              stored as the fit's result).
    screen [--only TEXT ...]  the development screen (osstudy/screen.py), resumable
    repair [--only TEXT ...]  the one repaired configuration of every cell the screen rejected as
                              unconverged (osstudy/screen.py), resumable; after the screen
    status                    budget ledger, screen and repair decisions, evaluation coverage
    freeze                    freeze settings, seeds and the evaluation roster (results/<version>/freeze.json)
    evaluate                  fit the roster's cells on the evaluation datasets, resumable
    score                     results/<version>/scorecard.csv and the summary tables
    report                    the report tables and figures (results/<version>/report/)
    lock                      write the environment locks (envs/<version>/)
    sensitivity s1-eval|s1-screen|s2-eval|s3-eval|s4-eval|practitioner|report [--seeds N]
                              the sensitivity analyses of decisions.md D16 (osstudy/sensitivity.py), in their
                              own results trees; the frozen results are never touched (s4-eval: Robyn
                              reference fits with 10,000 iterations per trial, seeds 1 to N)
    revision run|status|prior-check|prior-baseline|verify-baseline|prior-predictive|seeds|prior-variants|pymc|pymc-verify
    revision dev --cell CELL --dataset DATASET [--variant V] [--set k=v ...] [--quick]
                              the analyses of the revision after the referee review (decisions.md D37 to
                              D39, osstudy/revision.py), in their own results trees under their own
                              10-hour cap; `run` does everything in the recorded order and is resumable
                              (the tables: scripts/revision_report.py)
    s8 status|checks|first-pass|run|summarize
    s8 dev --cell CELL --dataset DATASET [--variant V] [--set k=v ...] [--quick]
                              the rerun of Meridian with the settings suggested in the pre-publication review
                              of its configuration (decisions.md D50, osstudy/s8.py), in
                              its own results trees under its own 105-hour cap. `checks`: the short-chain
                              verification fits of D50's checks 2 and 3. `first-pass`: e01 of every cell, then
                              the check of those records, and stop. `run`: all 210 fits in the recorded order,
                              resumable; it does not start before the checks have passed, and stops if the
                              first pass fails its check. `summarize`: the four summaries of D50 (osstudy/s8_summary.py).
                              `checks`, `first-pass` and `run` stamp their fits with the commit, and start only where
                              the commit identifies the code: at the top of its own Git repository (s8_repository_problem)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from . import audit, bundle, results, screen
from .config import ENVS, R_LIB, ROOT, Cell, Dataset, Fit, load


def _timed(study, kind, **fields):
    class T:
        def __enter__(self):
            self.t = time.monotonic()
            return self

        def __exit__(self, *exc):
            results.ledger_add(study, kind, time.monotonic() - self.t, **fields)
    return T()


def cmd_generate(args):
    study = load()
    if args.stage == 'eval' and not (study.results_dir / 'freeze.json').exists():
        sys.exit('evaluation datasets are generated only after `freeze` (protocol section 6)')
    failed = 0
    for ds in study.datasets(args.stage, args.family, args.profile):
        apath = study.truth_dir / ds.key / 'audit.json'
        if apath.exists() and not args.force:
            print(f'{ds.key}: already generated and audited')
            continue
        with _timed(study, 'generation', dataset=ds.key):
            proc = audit.generate_raw(ds, study)
            if proc.returncode != 0:
                print(f'{ds.key}: GENERATION FAILED\n{(proc.stdout + proc.stderr)[-2000:]}')
                failed += 1
                continue
            bundle.write_bundles(ds, study)
        with _timed(study, 'audit', dataset=ds.key):
            findings = audit.audit_dataset(ds, study)
        results.write_json(apath, {'dataset': ds.key, 'audited_at': results.now(), 'findings': findings})
        bad = [f for f in findings if not f['ok']]
        failed += bool(bad)
        print(f'{ds.key}: {len(findings) - len(bad)} checks ok' + (f', FAILED: {[(f["check"], f["detail"]) for f in bad]}' if bad else ''),
              flush=True)
    seeds = audit.audit_seeds(study)
    print(f"seeds: {'ok' if seeds['ok'] else 'FAILED'} ({seeds['detail']})")
    if failed or not seeds['ok']:
        sys.exit(1)


def cmd_audit(args):
    study = load()
    for stage in ('dev', 'eval'):
        for ds in study.datasets(stage):
            p = study.truth_dir / ds.key / 'audit.json'
            if not p.exists():
                continue
            for f in json.loads(p.read_text())['findings']:
                print(f"{ds.key:28s} {'ok  ' if f['ok'] else 'FAIL'} {f['check']:14s} {f['detail']}")


def cmd_fit(args):
    from . import runner
    study = load()
    fit = Fit(Cell.parse(args.cell), Dataset.parse(args.dataset))
    ok, why = screen.dataset_admitted(study, fit.dataset)
    if not ok:
        sys.exit(why)
    ok, why = results.budget_allows(study, fit.dataset.stage)
    if not ok:
        sys.exit(why)
    extra = {'OSSTUDY_SET': json.dumps(dict(kv.split('=', 1) for kv in args.set))} if args.set else None
    res = runner.run_fit(fit, study, kind='development' if args.development else 'fit', note=args.note, extra_env=extra,
                         store=not args.development)
    v, why = results.verdict(study, res)
    r = res['run']
    print(f"{fit.key}: {v} in {r['runtime_s'] / 60:.2f} min, peak {r['peak_rss_gib']:.2f} GiB, {r['cpu_cores_used']} cores, "
          f"attempt {r['attempt_id']}" + (f"\n  {why}" if why else ''))
    if res.get('engine'):
        print('  timing', res['engine'].get('timing_s'))


def cmd_screen(args):
    screen.run_screen(only=args.only)
    cmd_status(args)


def cmd_repair(args):
    screen.run_repair(only=args.only)
    cmd_status(args)


def cmd_status(args):
    study = load()
    h = results.ledger_hours(study)
    al = study.execution['allowance_h']
    print(f"machine-hours used: total {h['total']:.2f} of {al['total']}; development fits {h['development']:.2f} of {al['development']}; "
          f"evaluation fits {h['evaluation']:.2f}; generation, audits, scoring {h['non_fitting']:.2f} (reserve {al['reserve_non_fitting']})")
    decisions = screen.read_screen(study)
    repairs = screen.read_repair(study)
    counts = {}
    for cell in study.cells():
        d = decisions.get(cell.key, {}).get('decision', 'not screened')
        counts[d] = counts.get(d, 0) + 1
    print('screen:', ', '.join(f'{v} {k}' for k, v in counts.items()))
    eligible = [k for k, d in decisions.items() if screen.repair_eligible(study, d)]
    if eligible:
        rc = {}
        for k in eligible:
            r = repairs.get(k, {}).get('decision', 'not yet tried')
            rc[r] = rc.get(r, 0) + 1
        print(f'repair ({len(eligible)} eligible cells, settings {study.repair_settings}):', ', '.join(f'{v} {k}' for k, v in rc.items()))
    for cell in study.cells():
        for tag, d in (('', decisions.get(cell.key)), ('  repair', repairs.get(cell.key))):
            if d:
                rt = ' / '.join(f"{e['runtime_min']:.1f}" for e in d['evidence'])
                print(f"  {cell.key + tag:45s} {d['decision']:15s} {rt:>12s} min  {d['reason'][:110]}")


def cmd_freeze(args):
    from .freeze import write_freeze
    print(json.dumps(write_freeze(load()), indent=1)[:3000])


def cmd_evaluate(args):
    from .freeze import run_evaluation
    run_evaluation(load())


def cmd_score(args):
    from .scoring import write_scorecard
    for p in write_scorecard(load()):
        print(f'wrote {p}')


def cmd_report(args):
    from .report import build
    for p in build(load()):
        print(f'wrote {p}')


def cmd_sensitivity(args):
    from . import sensitivity
    if args.analysis == 's1-eval':
        sensitivity.run_eval('s1')
    elif args.analysis == 's2-eval':
        sensitivity.run_eval('s2', {'OSSTUDY_MERIDIAN_KPI_SCALING': 'training'})
    elif args.analysis == 's3-eval':
        sensitivity.run_eval('s3', {'OSSTUDY_MERIDIAN_MEDIA_HISTORY': 'training'})
    elif args.analysis == 's4-eval':
        sensitivity.run_eval('s4', {'OSSTUDY_SET': json.dumps({'iterations': 10000})}, platform='robyn',
                             profiles=('reference',), seeds=args.seeds)
    elif args.analysis == 's1-screen':
        sensitivity.run_screen()
    elif args.analysis == 'practitioner':
        sensitivity.run_practitioner()
    elif args.analysis == 's5-alloc':
        for p in sensitivity.run_s5():
            print(f'wrote {p}')
    else:
        for p in sensitivity.report():
            print(f'wrote {p}')


def cmd_revision(args):
    from . import revision
    log = lambda m: print(m, flush=True)
    if args.analysis == 'dev':
        if not args.cell or not args.dataset:
            sys.exit('revision dev needs --cell and --dataset')
        settings = {}
        for kv in args.set:
            k, _, v = kv.partition('=')
            try:
                settings[k] = json.loads(v)
            except json.JSONDecodeError:
                settings[k] = v
        res = revision.run_dev(args.cell, args.dataset, args.variant, settings, args.quick, log)
        if res is not None:
            print(json.dumps({k: res['run'][k] for k in ('status', 'error', 'runtime_s', 'attempt_id')}, indent=1))
    else:
        {'run': revision.run_all, 'status': revision.status, 'prior-check': revision.run_prior_check,
         'prior-baseline': lambda log: revision.run_prior_setting(revision.BASELINE, log), 'verify-baseline': revision.verify_baseline,
         'prior-predictive': revision.run_prior_predictive, 'seeds': revision.run_seeds,
         'prior-variants': revision.run_prior_variants, 'pymc': revision.run_pymc, 'pymc-verify': revision.run_pymc_verify}[args.analysis](log)


def s8_repository_problem(root=ROOT):
    """Why the commit git reports would not identify the code in `root`, or None. S8 stamps a formal fit
    with the commit of the repository that holds the code's folder, and counts the repository as clean when
    git reports no change in osstudy/ and configs/ (osstudy.s8.git_state). For a copy of the code kept
    inside another repository and ignored there, git answers with that repository's commit and reports no
    change, and it reports none for an ignored file either. So the folder must be the top of its own
    repository, and git must track every file in osstudy/ and configs/ (bytecode aside). Where git does not
    answer at all, S8's own check stops the command (s8.environment_problems), and this returns None."""
    def git(*args):
        try:
            out = subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None
    top = git('rev-parse', '--show-toplevel')
    if top is None:
        return None
    if Path(top).resolve() != Path(root).resolve():
        return (f'the code is in {root}, inside the Git repository at {top}; the commit git reports is that '
                "repository's, which need not track this code. Run a formal S8 command from a clone of the study's repository")
    others, tracked = git('ls-files', '--others', '--', 'osstudy', 'configs'), git('ls-files', '--', 'osstudy', 'configs')
    if others is None or not tracked:
        return 'git tracks nothing in osstudy/ or configs/ in this repository: the commit would not identify the code of a formal fit'
    unknown = [f for f in others.splitlines() if '__pycache__' not in f.split('/') and not f.endswith('.DS_Store')]
    if unknown:
        return (f'git does not track {len(unknown)} files in osstudy/ or configs/, e.g. {unknown[:3]}: '
                'the commit would not identify the code and the configuration of a formal fit')
    return None


def cmd_s8(args):
    from . import s8
    log = lambda m: print(m, flush=True)
    if args.analysis in ('checks', 'first-pass', 'run'):         # the formal commands: their fits are stamped with the commit
        problem = s8_repository_problem()
        if problem:
            sys.exit(f's8 {args.analysis} did not start: {problem}')
    if args.analysis == 'dev':
        if not args.cell or not args.dataset:
            sys.exit('s8 dev needs --cell and --dataset')
        settings = {}
        for kv in args.set:
            k, _, v = kv.partition('=')
            try:
                settings[k] = json.loads(v)
            except json.JSONDecodeError:
                settings[k] = v
        res = s8.run_dev(args.cell, args.dataset, args.variant, settings, args.quick, log)
        if res is not None:
            print(json.dumps({k: res['run'][k] for k in ('status', 'error', 'runtime_s', 'attempt_id')}, indent=1))
    elif args.analysis == 'status':
        s8.status(log)
        problem = s8_repository_problem()
        if problem:
            log(f'a formal command would not start: {problem}')
    elif args.analysis == 'checks':
        record = s8.run_checks(log)
        sys.exit(0 if record is not None and record['ok'] else 1)
    elif args.analysis == 'summarize':
        from . import s8_summary
        for p in s8_summary.summarize(log):
            print(f'wrote {p}')
    else:
        sys.exit(0 if s8.run_eval(log, first_pass_only=args.analysis == 'first-pass') else 1)


def cmd_lock(args):
    from .freeze import write_locks
    for p in write_locks(load()):
        print(f'wrote {p}')


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m osstudy', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    g = sub.add_parser('generate')
    g.add_argument('--stage', choices=('dev', 'eval'), required=True)
    g.add_argument('--family')
    g.add_argument('--profile')
    g.add_argument('--force', action='store_true')
    sub.add_parser('audit')
    f = sub.add_parser('fit')
    f.add_argument('cell')
    f.add_argument('dataset')
    f.add_argument('--development', action='store_true')
    f.add_argument('--note')
    f.add_argument('--set', action='append', default=[], help='override an engine setting for a development attempt, k=v')
    for name in ('screen', 'repair'):
        s = sub.add_parser(name)
        s.add_argument('--only', nargs='*')
    for name in ('status', 'freeze', 'evaluate', 'score', 'report', 'lock'):
        sub.add_parser(name)
    sv = sub.add_parser('sensitivity')
    sv.add_argument('analysis', choices=('s1-eval', 's1-screen', 's2-eval', 's3-eval', 's4-eval', 'practitioner', 's5-alloc', 'report'))
    sv.add_argument('--seeds', type=int, default=None, help='s4-eval: evaluation seeds 1 to N (default: all ten)')
    rv = sub.add_parser('revision')
    rv.add_argument('analysis', choices=('run', 'status', 'prior-check', 'prior-baseline', 'verify-baseline', 'prior-predictive', 'seeds',
                                         'prior-variants', 'pymc', 'pymc-verify', 'dev'))
    rv.add_argument('--cell')
    rv.add_argument('--dataset')
    rv.add_argument('--variant', default='base')
    rv.add_argument('--set', action='append', default=[], help='dev: an adapter setting, k=v (v as JSON)')
    rv.add_argument('--quick', action='store_true', help='dev: the adapters\' short-chain mode')
    s8p = sub.add_parser('s8')
    s8p.add_argument('analysis', choices=('status', 'checks', 'first-pass', 'run', 'summarize', 'dev'))
    s8p.add_argument('--cell')
    s8p.add_argument('--dataset')
    s8p.add_argument('--variant', default='base')
    s8p.add_argument('--set', action='append', default=[], help='dev: an adapter setting, k=v (v as JSON)')
    s8p.add_argument('--quick', action='store_true', help='dev: the adapters\' short-chain mode')
    args = ap.parse_args(argv)
    {'generate': cmd_generate, 'audit': cmd_audit, 'fit': cmd_fit, 'screen': cmd_screen, 'repair': cmd_repair, 'status': cmd_status,
     'freeze': cmd_freeze, 'evaluate': cmd_evaluate, 'score': cmd_score, 'report': cmd_report, 'lock': cmd_lock,
     'sensitivity': cmd_sensitivity, 'revision': cmd_revision, 's8': cmd_s8}[args.cmd](args)


if __name__ == '__main__':
    main()
