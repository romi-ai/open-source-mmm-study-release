"""S8, check 1 (docs/oss_laptop_v1/decisions.md D50): what the Meridian adapter builds, without sampling.
Run in the Meridian environment by tests/oss/test_s8.py:

    <meridian env python> tests/oss/s8_model_checks.py <configuration> <dataset>

For one configuration and development dataset it builds three models and prints one JSON object:
the model of the adapter as frozen (frozen_adapters/), the model of the current adapter with every
new setting off, and the model with S8's settings on. Sampling is replaced by a stop, so each
adapter runs its own code up to the call of sample_posterior and nothing is fitted.
"""
import importlib.util
import json
import os
import sys
import warnings

warnings.filterwarnings('ignore')
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np

from osstudy import bundle
from osstudy.config import ROOT, load
from osstudy.engines import _common
from osstudy.engines import meridian as current

S8 = {'kpi_type': 'revenue', 'media_prior_type': 'contribution', 'fit_window': 'training'}


class Stopped(Exception):
    pass


def frozen_adapter():
    """The adapter file as frozen, imported beside the current package so that its relative imports
    (the shared helpers, the bundle reader, the configuration) resolve."""
    spec = importlib.util.spec_from_file_location('osstudy.engines._frozen_meridian', ROOT / 'frozen_adapters' / 'engines' / 'meridian.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def build(adapter, configuration: str, dataset: str, overrides: dict | None = None):
    """The model `adapter` hands to the sampler, and the settings it ran with."""
    from meridian.model import model as mmodel
    if overrides:
        os.environ['OSSTUDY_SET'] = json.dumps(overrides)
    else:
        os.environ.pop('OSSTUDY_SET', None)
    settings = adapter.settings_for(configuration)
    obs = bundle.load_observed(dataset, adapter.MODES[configuration.split('/')[1]])
    original = mmodel.Meridian.sample_posterior

    def stop(self, *args, **kwargs):
        raise Stopped(self, kwargs)
    mmodel.Meridian.sample_posterior = stop
    try:
        adapter._fit_one(obs, obs.products[0], settings, _common.Timer())
    except Stopped as e:
        return e.args[0], settings, obs, e.args[1]
    finally:
        mmodel.Meridian.sample_posterior = original
        os.environ.pop('OSSTUDY_SET', None)
    raise RuntimeError('the adapter returned without calling the sampler')


def describe(mmm) -> dict:
    """Everything that defines the model handed to the sampler."""
    d, sp = mmm.input_data, mmm.model_spec
    hold = getattr(sp, 'holdout_id', None)
    kt = mmm.kpi_transformer
    return {
        'kpi_type': d.kpi_type, 'time': [str(t) for t in d.time.values], 'media_time': [str(t) for t in d.media_time.values],
        'geos': [str(g) for g in d.geo.values], 'channels': [str(c) for c in d.media_channel.values],
        'kpi': np.asarray(d.kpi.values, float), 'media': np.asarray(d.media.values, float), 'spend': np.asarray(d.media_spend.values, float),
        'controls': None if d.controls is None else np.asarray(d.controls.values, float),
        'population': np.asarray(d.population.values, float),
        'revenue_per_kpi': None if d.revenue_per_kpi is None else np.asarray(d.revenue_per_kpi.values, float),
        'max_lag': int(sp.max_lag), 'knots': sp.knots if isinstance(sp.knots, int) else [int(k) for k in sp.knots],
        'holdout_id': None if hold is None else np.asarray(hold, bool), 'media_prior_type': sp.media_prior_type,
        'roi_m': current._roi_m_parameters(mmm),
        'kpi_mean': float(np.asarray(kt.population_scaled_mean)), 'kpi_sd': float(np.asarray(kt.population_scaled_stdev)),
    }


def same(a: dict, b: dict) -> dict:
    """Field by field, whether two descriptions are equal (arrays bit for bit)."""
    out = {}
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
            out[k] = bool(x is not None and y is not None and np.asarray(x).shape == np.asarray(y).shape and np.array_equal(x, y))
        else:
            out[k] = bool(x == y)
    return out


def beta_parameters(mmm) -> dict:
    d = mmm.prior_broadcast.contribution_m
    d = getattr(d, 'distribution', d)
    return {'distribution': type(d).__name__, 'concentration1': np.unique(np.asarray(d.concentration1, float)).tolist(),
            'concentration0': np.unique(np.asarray(d.concentration0, float)).tolist()}


def window_inputs(mmm, obs, settings: dict) -> dict:
    """Whether the 34-week call builds its inputs on this model, for the window-plan response and
    for the test window's contributions, and what a call without revenue_per_kpi does."""
    from meridian.analysis import analyzer as manalyzer
    from meridian.analysis import tensors
    builder = tensors.DataTensorsBuilder(manalyzer.Analyzer(mmm).model_context)
    active = [str(c) for c in mmm.input_data.media_channel.values]
    st = {'window': current._window(obs, obs.products[0], active, int(settings['max_lag']), settings.get('kpi_type', 'non_revenue'))}
    test = st['window']['dates'][int(settings['max_lag']):]
    common = dict(non_media_baseline_values=None, selected_geos=None, selected_times=test, by_reach=True, include_non_paid_channels=False)
    out = {'weeks': len(st['window']['dates']), 'test_weeks': len(test), 'media_shape': list(st['window']['media'].shape),
           'revenue_per_kpi_passed': st['window']['revenue']}
    for name, kw in (('response', dict(scaling_factor=1.5, media_selected_times=test, is_baseline=False)),
                     ('response_baseline', dict(scaling_factor=0.0, media_selected_times=test, is_baseline=True)),
                     ('contribution', dict(scaling_factor=1.0, media_selected_times=None, is_baseline=False))):
        try:
            res = builder.build_counterfactual_inputs(new_data=current._window_tensors(st), **common, **kw)
            out[name] = {'built': True, 'media_shape': list(np.asarray(res.tensors.media).shape),
                         'selected_media_weeks': int(np.sum(res.media_selected_times_mask)) if res.media_selected_times_mask is not None else None}
        except Exception as e:      # noqa: BLE001 - reported
            out[name] = {'built': False, 'error': f'{type(e).__name__}: {e}'[:300]}
    try:      # the same call without revenue_per_kpi, which a revenue model refuses
        bare = {'window': {**st['window'], 'revenue': False}}
        builder.build_counterfactual_inputs(new_data=current._window_tensors(bare), **common, scaling_factor=1.5, media_selected_times=test, is_baseline=False)
        out['without_revenue_per_kpi'] = {'built': True}
    except Exception as e:      # noqa: BLE001 - reported
        out['without_revenue_per_kpi'] = {'built': False, 'error': f'{type(e).__name__}: {e}'[:300]}
    return out


def main(configuration: str, dataset: str) -> dict:
    study = load()
    frozen, _, obs, frozen_kw = build(frozen_adapter(), configuration, dataset)
    default, default_settings, _, default_kw = build(current, configuration, dataset)
    s8, s8_settings, _, s8_kw = build(current, configuration, dataset, S8)
    f, d, n = describe(frozen), describe(default), describe(s8)
    n_init, n_train = study.calendar['init_weeks'], study.calendar['train_weeks']
    frame = obs.frame[(obs.frame['product'] == obs.products[0]) & (obs.frame['window'] == 'train')]
    per_capita = (frame.pivot(index='geography', columns='date', values='kpi').sort_index().to_numpy(float)
                  / (frame.groupby('geography')['population'].first().sort_index().to_numpy(float)[:, None] if obs.has_population else 1.0))
    return {
        'configuration': configuration, 'dataset': dataset,
        'default_equals_frozen': same(f, d), 'sampler_arguments_equal': bool(repr(sorted(frozen_kw.items())) == repr(sorted(default_kw.items()))),
        'default': {'kpi_type': d['kpi_type'], 'weeks': len(d['time']), 'holdout_weeks': int(d['holdout_id'].reshape(-1, len(d['time']))[0].sum()),
                    'media_prior_type': d['media_prior_type'], 'settings_s8': current._s8(default_settings)},
        's8': {'kpi_type': n['kpi_type'], 'media_prior_type': n['media_prior_type'], 'contribution_m': beta_parameters(s8),
               'weeks': len(n['time']), 'media_weeks': len(n['media_time']), 'holdout_id_is_none': n['holdout_id'] is None,
               'time_is_the_training_weeks': n['time'] == f['time'][:n_train],
               'media_is_the_frozen_media_without_the_test_weeks': bool(np.array_equal(n['media'], f['media'][:, :n_init + n_train])),
               'kpi_is_the_frozen_training_kpi': bool(np.array_equal(n['kpi'], f['kpi'][:, :n_train])),
               'spend_is_the_frozen_training_spend': bool(np.array_equal(n['spend'], f['spend'][:, :n_train])),
               'controls_are_the_frozen_training_controls': bool((n['controls'] is None and f['controls'] is None)
                                                                 or np.array_equal(n['controls'], f['controls'][:, :n_train])),
               'revenue_per_kpi_is_ones': bool(n['revenue_per_kpi'] is not None and np.all(n['revenue_per_kpi'] == 1.0)),
               'knots': n['knots'], 'knots_equal_frozen': n['knots'] == f['knots'], 'max_lag': n['max_lag'],
               'kpi_mean': n['kpi_mean'], 'kpi_sd': n['kpi_sd'], 'training_mean': float(per_capita.mean()), 'training_sd': float(per_capita.std()),
               'sampler_arguments_equal_frozen': bool(repr(sorted(frozen_kw.items())) == repr(sorted(s8_kw.items()))),
               'precision': current._require_64_bit(), 'holdout_setting': s8_settings['holdout'], 'settings_s8': current._s8(s8_settings)},
        'window_inputs': {'s8': window_inputs(s8, obs, s8_settings), 'frozen_settings': window_inputs(default, obs, default_settings)},
    }


if __name__ == '__main__':
    print(json.dumps(main(sys.argv[1], sys.argv[2]), default=_common._json))
