"""Convergence diagnostics, one implementation for both Bayesian platforms (their environments
carry different ArviZ versions): rank-normalised split R-hat and bulk and tail effective sample
size as defined by Vehtari, Gelman, Simpson, Carpenter and Buerkner (2021), following ArviZ's
reference implementation (tests/oss compares the two on the same draws).

Every function takes draws shaped (chain, draw). `summarize` takes a mapping of named arrays
shaped (chain, draw, ...) and reports the worst value over every scalar element.
"""
from __future__ import annotations

import numpy as np
from scipy import fft, stats


def _split(x: np.ndarray) -> np.ndarray:
    half = x.shape[1] // 2
    return np.concatenate([x[:, :half], x[:, -half:]], axis=0)


def _z_scale(x: np.ndarray) -> np.ndarray:
    rank = stats.rankdata(x, method='average', axis=None).reshape(x.shape)
    return stats.norm.ppf((rank - 0.375) / (x.size + 0.25))


def _rhat_plain(x: np.ndarray) -> float:
    n = x.shape[1]
    within = x.var(axis=1, ddof=1).mean()
    between = n * x.mean(axis=1).var(ddof=1)
    if within == 0:
        return float('nan')
    return float(np.sqrt(((n - 1) / n * within + between / n) / within))


def rhat(x: np.ndarray) -> float:
    """Rank-normalised split R-hat: the larger of the bulk and the folded (tail) statistic."""
    x = np.asarray(x, float)
    s = _split(x)
    bulk = _rhat_plain(_z_scale(s))
    folded = _rhat_plain(_z_scale(np.abs(s - np.median(s))))
    return float(np.nanmax([bulk, folded])) if not (np.isnan(bulk) and np.isnan(folded)) else float('nan')


def _autocov(x: np.ndarray) -> np.ndarray:
    n = x.shape[-1]
    m = fft.next_fast_len(2 * n)
    centred = x - x.mean(axis=-1, keepdims=True)
    f = fft.fft(centred, n=m, axis=-1)
    acov = fft.ifft(f * np.conjugate(f), axis=-1).real[..., :n]
    return acov / n


def _ess(x: np.ndarray) -> float:
    """ESS of (chain, draw) draws by Geyer's initial monotone sequence over the chain-mean autocovariance."""
    n_chain, n_draw = x.shape
    if n_draw < 4 or np.ptp(x) == 0 or not np.isfinite(x).all():
        return float('nan')
    acov = _autocov(x)
    chain_mean = x.mean(axis=1)
    mean_var = acov[:, 0].mean() * n_draw / (n_draw - 1.0)
    var_plus = mean_var * (n_draw - 1.0) / n_draw
    if n_chain > 1:
        var_plus += chain_mean.var(ddof=1)
    rho = np.zeros(n_draw)
    t = 0
    rho_even = 1.0
    rho[0] = rho_even
    rho_odd = 1.0 - (mean_var - acov[:, 1].mean()) / var_plus
    rho[1] = rho_odd
    t = 1
    while t < n_draw - 3 and (rho_even + rho_odd) > 0.0:
        rho_even = 1.0 - (mean_var - acov[:, t + 1].mean()) / var_plus
        rho_odd = 1.0 - (mean_var - acov[:, t + 2].mean()) / var_plus
        if rho_even + rho_odd >= 0:
            rho[t + 1] = rho_even
            rho[t + 2] = rho_odd
        t += 2
    max_t = t - 2
    if rho_even > 0:                      # improve the estimate for antithetic chains
        rho[max_t + 1] = rho_even
    t = 1
    while t <= max_t - 2:                 # Geyer's initial monotone sequence
        if rho[t + 1] + rho[t + 2] > rho[t - 1] + rho[t]:
            rho[t + 1] = (rho[t - 1] + rho[t]) / 2.0
            rho[t + 2] = rho[t + 1]
        t += 2
    tau = -1.0 + 2.0 * rho[:max_t + 1].sum() + rho[max_t + 1]
    tau = max(tau, 1.0 / np.log10(n_chain * n_draw))
    return float(n_chain * n_draw / tau)


def ess_bulk(x: np.ndarray) -> float:
    return _ess(_z_scale(_split(np.asarray(x, float))))


def ess_tail(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    lo, hi = np.quantile(x, [0.05, 0.95])
    s = _split(x)
    return float(np.nanmin([_ess((s <= lo).astype(float)), _ess((s >= hi).astype(float))]))


def summarize(arrays: dict) -> dict:
    """Worst R-hat and smallest bulk and tail ESS over every scalar element of every named array
    (chain, draw, ...). Elements that do not vary (a constant, a fixed parameter) carry no
    diagnostic and are counted; an element with a non-finite draw fails the summary (`finite`
    False). Returns the worst values, the element they occur at and the counts."""
    out = {'rhat_max': None, 'ess_bulk_min': None, 'ess_tail_min': None, 'n_scalars': 0, 'n_constant': 0,
           'finite': True, 'worst': {}, 'per_variable': {}}
    for name, a in arrays.items():
        a = np.asarray(a, float)
        flat = a.reshape(a.shape[0], a.shape[1], -1)
        var = {'rhat_max': None, 'ess_bulk_min': None, 'ess_tail_min': None, 'n_scalars': 0, 'n_constant': 0, 'finite': True}
        for k in range(flat.shape[2]):
            x = flat[:, :, k]
            if not np.isfinite(x).all():
                out['finite'] = var['finite'] = False
                continue
            if np.ptp(x) == 0:
                out['n_constant'] += 1
                var['n_constant'] += 1
                continue
            out['n_scalars'] += 1
            var['n_scalars'] += 1
            for key, value, worse in (('rhat_max', rhat(x), max), ('ess_bulk_min', ess_bulk(x), min), ('ess_tail_min', ess_tail(x), min)):
                if np.isnan(value):
                    out['finite'] = var['finite'] = False
                    continue
                if out[key] is None or worse(value, out[key]) == value and value != out[key]:
                    out[key] = value
                    out['worst'][key] = f'{name}[{k}]'
                if var[key] is None or worse(value, var[key]) == value:
                    var[key] = value
        out['per_variable'][name] = var      # the same summary per named array (a policy that monitors a subset reads it)
    return out
