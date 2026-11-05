"""The independent reference for the allocation truth (osstudy/allocation.py check_interventions,
docs/oss_laptop_v1/decisions.md D11), run in a generator's own environment with the generator's
upstream transform code:

    python -m osstudy.generators.reference <payload.json> <out.json>

For every product, plan and channel it rebuilds the WHOLE media series of every geography with the
window weeks multiplied by the plan's multiplier (and, for the subtraction, at zero), the weeks
before the window as observed or, for the carryover check, at zero, and recomputes the response
from scratch:

    pymclabs   pymc-marketing's geometric_adstock (normalize=False) and hill_function, the functions
               mmm_data_generator applies (mmm_data_generator.transforms.apply_transform), on media
               divided by the OBSERVED series maximum (upstream divides by the maximum of whatever
               series it generates; the counterfactual holds the realized one fixed)
    google     Meridian's MediaTransformer built on the OBSERVED impressions (population scaling and
               the median of the non-zero values, fixed by construction) applied to the modified
               impressions, then Meridian's AdstockTransformer and HillTransformer, as the notebook's
               cells 21 and 36 do in osstudy/generators/google.py

Output: [{product, prior: observed | zero, plan, channel, value}], value the window KPI with the
plan minus the window KPI with the window media at zero, summed over geographies.
"""
from __future__ import annotations

import json
import os
import sys

os.environ.setdefault('PYTENSOR_FLAGS', 'cxx=')

import numpy as np


def _variants(media, window, plan):
    """(prior, on, off) media arrays (geo, time, channel)."""
    for prior in ('observed', 'zero'):
        base = media.copy() if prior == 'observed' else np.where(window[None, :, None], media, 0.0)
        on, off = base.copy(), base.copy()
        on[:, window, :] = media[:, window, :] * plan[None, None, :]
        off[:, window, :] = 0.0
        outside = ~window
        if prior == 'observed' and not (np.array_equal(on[:, outside], media[:, outside]) and np.array_equal(off[:, outside], media[:, outside])):
            raise RuntimeError('media outside the window changed')
        yield prior, on, off


def _pymclabs(entry, window, plans):
    from pymc_marketing.mmm import transformers
    media = np.asarray(entry['media'], float)                      # (geo, time, channel)
    n_geo, n_time, n_ch = media.shape
    xmax = np.asarray(entry['series_max'], float)                  # (geo, channel), the observed maxima
    alpha, l_max = np.asarray(entry['alpha'], float), np.asarray(entry['l_max'], int)
    slope, kappa, coef = (np.asarray(entry[k], float) for k in ('slope', 'kappa', 'coef'))

    def response(m):                                               # (geo, time, channel) -> same, KPI
        out = np.zeros_like(m)
        for lm in sorted(set(l_max.tolist())):
            cols = np.flatnonzero(l_max == lm)
            x = (m[:, :, cols] / xmax[:, None, cols]).transpose(1, 0, 2).reshape(n_time, -1)    # (time, geo x channel)
            a_par = np.tile(alpha[cols], n_geo)
            a = transformers.geometric_adstock(x, alpha=a_par, l_max=int(lm), normalize=False, axis=0).eval()
            h = transformers.hill_function(a, slope=np.tile(slope[cols], n_geo), kappa=np.tile(kappa[cols], n_geo)).eval()
            out[:, :, cols] = np.asarray(h).reshape(n_time, n_geo, len(cols)).transpose(1, 0, 2) * coef[cols]
        return out
    for k, plan in enumerate(plans):
        for prior, on, off in _variants(media, window, np.asarray(plan, float)):
            diff = (response(on) - response(off))[:, window, :].sum(axis=(0, 1))
            yield prior, k, diff


def _google(entry, window, plans):
    from meridian import backend
    from meridian.model import adstock_hill, transformers
    t = backend.to_tensor
    media = np.asarray(entry['media'], float)
    pop = np.asarray(entry['population'], float)
    mt = transformers.MediaTransformer(media=t(media), population=t(pop))       # fixed on the observed impressions
    hill = adstock_hill.HillTransformer(ec=t(np.asarray(entry['ec'], float)), slope=t(np.asarray(entry['slope'], float)))
    adstock = adstock_hill.AdstockTransformer(alpha=t(np.asarray(entry['alpha'], float)), max_lag=int(entry['max_lag']),
                                              n_times_output=media.shape[1])
    factor = (float(entry['size']) * np.asarray(entry['beta_gm'], float)[:, None, :] * pop[:, None, None]
              * np.asarray(entry['unit_value'], float)[:, :, None])

    def response(m):
        return np.asarray(hill.forward(adstock.forward(mt.forward(t(m)))), dtype=np.float64) * factor
    for k, plan in enumerate(plans):
        for prior, on, off in _variants(media, window, np.asarray(plan, float)):
            diff = (response(on) - response(off))[:, window, :].sum(axis=(0, 1))
            yield prior, k, diff


def main(argv=None):
    src, dst = (argv or sys.argv[1:])[:2]
    payload = json.loads(open(src).read())
    window = np.asarray(payload['window'], bool)
    run = {'pymclabs': _pymclabs, 'google': _google}[payload['family']]
    out = []
    for product, entry in payload['products'].items():
        for prior, k, diff in run(entry, window, payload['plans'][product]):
            out += [{'product': product, 'prior': prior, 'plan': k, 'channel': c, 'value': float(v)}
                    for c, v in zip(payload['channels'], diff)]
    with open(dst, 'w') as f:
        json.dump(out, f)


if __name__ == '__main__':
    main()
