"""Read-only audit of the stored fit records' inputs to the scorer (decisions.md D27).

For every completed record under results/<version>/fits (development and evaluation), per window:
the fitted values' (product, geography, date) keys equal the actual bundle's and are unique; the
totals' (product, channel) and the cells' (product, geography, channel) keys equal the truth's.
Also, from the records themselves: evaluation cells with records of more than one settings variant,
and each roster cell's accepted records of the roster's variant against the planned count. The
archived scorecard and coverage CSVs are checked too, labelled as such (they are summaries written
earlier, not the records). Writes results/<version>/scoring_input_audit.csv (one row per record) and
prints the summary. Nothing under results/ is rewritten apart from that file.

    .venv-oss/bin/python scripts/scoring_input_audit.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from osstudy.config import Cell, Dataset, load  # noqa: E402

study = load()
rows, records = [], []
for p in sorted((study.results_dir / 'fits').glob('**/*.json')):
    rec = json.loads(p.read_text())
    run, eng = rec['run'], rec.get('engine') or {}
    records.append({'fit': run['fit'], 'cell': run['cell'], 'stage': run['stage'], 'status': run['status'],
                    'settings_variant': run.get('settings_variant', 'base')})
    if run['status'] != 'ok' or 'totals' not in eng:
        continue
    cell, ds = Cell.parse(run['cell']), Dataset.parse(run['dataset'])
    view = study.view_of(cell.configuration)
    d = study.truth_dir / ds.key / view
    tru, act = pd.read_csv(d / 'truth.csv'), pd.read_csv(d / 'actual.csv')
    fitted, totals, cells = (pd.DataFrame(eng[k]) for k in ('fitted', 'totals', 'cells'))
    row = {'fit': run['fit'], 'stage': run['stage'], 'view': view}
    for w in ('train', 'test'):
        a, fw, tw = act[act['window'] == w], fitted[fitted['window'] == w], tru[tru['window'] == w]
        key = ['product', 'geography', 'date']
        ka, kf = set(map(tuple, a[key].to_numpy())), set(map(tuple, fw[key].to_numpy()))
        row[f'{w}_pred_missing'], row[f'{w}_pred_unexpected'] = len(ka - kf), len(kf - ka)
        row[f'{w}_pred_duplicates'] = int(fw.duplicated(key).sum())
        kt = set(map(tuple, tw[['product', 'geography', 'channel']].to_numpy()))
        kc = set(map(tuple, cells[cells['window'] == w][['product', 'geography', 'channel']].to_numpy()))
        ktn = set(map(tuple, tw[['product', 'channel']].drop_duplicates().to_numpy()))
        ktt = set(map(tuple, totals[totals['window'] == w][['product', 'channel']].to_numpy()))
        row[f'{w}_cell_key_mismatches'], row[f'{w}_total_key_mismatches'] = len(kt ^ kc), len(ktn ^ ktt)
    rows.append(row)
out = pd.DataFrame(rows)
out.to_csv(study.results_dir / 'scoring_input_audit.csv', index=False)
checks = [c for c in out.columns if c.endswith(('_missing', '_unexpected', '_duplicates', '_mismatches'))]
print(f'{len(out)} completed records ({int((out["view"].str.startswith("geo-")).sum())} geographic views); '
      f'records with any key problem: {int((out[checks] > 0).any(axis=1).sum())}')
# from the records: variants per evaluation cell, and the roster's variant against the planned count
recs = pd.DataFrame(records)
ev = recs[recs['stage'] == 'eval']
mixed = ev.groupby('cell')['settings_variant'].nunique()
print('records: evaluation cells with more than one settings variant:', int((mixed > 1).sum()), 'of', len(mixed))
roster = json.loads((study.results_dir / 'roster.json').read_text())
variants, n_eval = roster.get('variants', {}), int(study.raw['stages']['eval'])
over = [(c, int(n)) for c, n in ev[ev.apply(lambda r: r['settings_variant'] == variants.get(r['cell'], 'base'), axis=1)]
        .groupby('cell').size().items() if n > n_eval]
other = int((ev.apply(lambda r: r['settings_variant'] != variants.get(r['cell'], 'base'), axis=1)).sum())
print(f'records: roster cells with more records of the roster\'s variant than planned ({n_eval}): {len(over)}; '
      f'records of another variant: {other}')
# archived summaries (written earlier; a summary can be older than the records)
sc = pd.read_csv(study.results_dir / 'scorecard.csv')
ev_sc = sc[sc['stage'] == 'eval']
print('archived scorecard.csv: evaluation cells with more than one settings variant:',
      int((ev_sc.groupby('cell')['settings_variant'].nunique() > 1).sum()), 'of', ev_sc['cell'].nunique(),
      '| rows:', len(sc), 'vs records:', len(recs))
cov = pd.read_csv(study.results_dir / 'coverage.csv')
print('archived coverage.csv: rows with accepted above planned or negative unattempted:',
      int(((cov['eval_unattempted'] < 0) | (cov['eval_accepted'] > cov['eval_planned'])).sum()))
