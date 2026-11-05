"""The study definition (configs/oss_laptop_v1.yaml): families, profiles, configurations, cells,
seeds and paths. Everything else reads the study through `load()`.

The configuration is selected explicitly: OSSTUDY_CONFIG names the file (default
configs/oss_laptop_v1.yaml) and every child process inherits it (`child_env`). All paths derive
from study.version, keeping every dataset and result within the selected study namespace.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / 'configs' / 'oss_laptop_v1.yaml'
DATASET_RE = re.compile(r'^(?P<family>[a-z]+)-(?P<profile>[a-z0-9]+)-(?P<stage>[de])(?P<index>\d{2})$')
STAGES = {'d': 'dev', 'e': 'eval'}
VIEWS = ('geo-brand', 'national-brand', 'geo-product', 'national-product')
PLATFORMS = ('meridian', 'pymc', 'robyn')
WINDOWS = ('train', 'test')
VARIANTS = ('base', 'repair')    # settings variants: the frozen engines.<platform>, and the repaired configuration
AMENDABLE = {'allocation': {'oracle_units', 'expected_response'}}   # scoring keys a <config>.amendments.yaml may set

# interpreters and libraries of the isolated environments (docs/oss_laptop_v1/decisions.md, D2)
ENVS = {
    'driver': ROOT / '.venv-oss' / 'bin' / 'python',
    'meridian': ROOT / '.venv-oss-meridian' / 'bin' / 'python',
    'pymc': ROOT / '.venv-oss-pymc' / 'bin' / 'python',
    'gen-pymc': ROOT / '.venv-oss-gen-pymc' / 'bin' / 'python',
    'gen-google': ROOT / '.venv-oss-gen-google' / 'bin' / 'python',
}
R_LIB = ROOT / '.r-lib-oss'
THIRD_PARTY = ROOT / 'third_party'


@dataclass(frozen=True)
class Dataset:
    family: str
    profile: str
    stage: str      # 'dev' | 'eval'
    index: int      # 1-based

    @property
    def key(self) -> str:
        return f'{self.family}-{self.profile}-{self.stage[0]}{self.index:02d}'

    @classmethod
    def parse(cls, key: str) -> 'Dataset':
        m = DATASET_RE.match(key)
        if not m:
            raise ValueError(f'not a dataset key: {key!r} (expected e.g. pymclabs-reference-d01)')
        return cls(m['family'], m['profile'], STAGES[m['stage']], int(m['index']))


@dataclass(frozen=True)
class Cell:
    """One screening unit: generator family x size profile x fitted configuration."""
    family: str
    profile: str
    configuration: str      # <platform>/<mode>

    @property
    def key(self) -> str:
        return f'{self.family}/{self.profile}/{self.configuration}'

    @property
    def platform(self) -> str:
        return self.configuration.split('/')[0]

    @property
    def mode(self) -> str:
        return self.configuration.split('/')[1]

    @classmethod
    def parse(cls, key: str) -> 'Cell':
        family, profile, platform, mode = key.split('/')
        return cls(family, profile, f'{platform}/{mode}')


@dataclass(frozen=True)
class Fit:
    """One fit: a cell on one dataset, at one settings variant (VARIANTS)."""
    cell: Cell
    dataset: Dataset
    variant: str = 'base'

    @property
    def key(self) -> str:
        conf = self.cell.configuration + ('' if self.variant == 'base' else f'+{self.variant}')
        return f'{conf}@{self.dataset.key}'


@dataclass(frozen=True)
class Study:
    raw: dict
    path: Path

    # ------------------------------------------------------------------ identity and paths
    @property
    def version(self) -> str:
        return self.raw['study']['version']

    @property
    def data_dir(self) -> Path:
        """Observed bundles: what engines may read."""
        return location('OSSTUDY_DATA') / self.version

    @property
    def truth_dir(self) -> Path:
        """Scorer-only truth bundles, outside the tree the engines read."""
        return location('OSSTUDY_TRUTH') / self.version

    @property
    def results_dir(self) -> Path:
        return location('OSSTUDY_RESULTS') / self.version

    # ------------------------------------------------------------------ calendar
    @property
    def calendar(self) -> dict:
        return dict(self.raw['calendar'])

    @property
    def n_weeks(self) -> int:
        c = self.calendar
        return c['init_weeks'] + c['train_weeks'] + c['test_weeks']

    def weeks(self):
        import pandas as pd
        return pd.date_range(self.calendar['start_date'], periods=self.n_weeks, freq='7D')

    def window_of_week(self) -> list:
        c = self.calendar
        return ['init'] * c['init_weeks'] + ['train'] * c['train_weeks'] + ['test'] * c['test_weeks']

    # ------------------------------------------------------------------ matrix
    @property
    def families(self) -> dict:
        return dict(self.raw['families'])

    @property
    def profiles(self) -> dict:
        return dict(self.raw['profiles'])

    @property
    def configurations(self) -> dict:
        return dict(self.raw['configurations'])

    def view_of(self, configuration: str) -> str:
        return self.configurations[configuration]['view']

    def cells(self) -> list:
        """Every configuration cell, in the fixed balanced screening order (section 7): profiles in
        screen_order.profiles; within a profile the families rotate by one per profile, so no
        family is always screened first; within a family the configurations in config order."""
        order = self.raw['screen_order']
        fams = list(order['families'])
        out = []
        for i, profile in enumerate(order['profiles']):
            rotated = fams[i % len(fams):] + fams[:i % len(fams)]
            for family in rotated:
                for conf, spec in self.configurations.items():
                    if profile in spec['profiles']:
                        out.append(Cell(family, profile, conf))
        return out

    def datasets(self, stage: str, family: str | None = None, profile: str | None = None) -> list:
        n = int(self.raw['stages'][stage])
        return [Dataset(f, p, stage, k) for p in self.raw['screen_order']['profiles'] for f in self.families
                for k in range(1, n + 1)
                if (family is None or f == family) and (profile is None or p == profile)]

    def fits(self, stage: str, cells: list | None = None) -> list:
        n = int(self.raw['stages'][stage])
        return [Fit(c, Dataset(c.family, c.profile, stage, k)) for c in (cells if cells is not None else self.cells())
                for k in range(1, n + 1)]

    def dataset_seed(self, ds: Dataset) -> int:
        """A 31-bit seed unique to (family, profile, stage, index), from one SeedSequence keyed by
        their positions in the config. Development and evaluation datasets, and every family and
        profile, therefore draw from distinct streams; nothing is derived by adding small integers."""
        key = [int(self.raw['study']['root_seed']), list(self.families).index(ds.family),
               list(self.profiles).index(ds.profile), {'dev': 0, 'eval': 1}[ds.stage], ds.index]
        return int(np.random.SeedSequence(key).generate_state(1, dtype=np.uint32)[0] & 0x7FFFFFFF)

    # ------------------------------------------------------------------ settings
    @property
    def execution(self) -> dict:
        return dict(self.raw['execution'])

    @property
    def acceptance(self) -> dict:
        return dict(self.raw['acceptance'])

    def engine_settings(self, platform: str) -> dict:
        return dict(self.raw['engines'][platform])

    @property
    def amendments(self) -> dict:
        """Scoring amendments made after the freeze: <config stem>.amendments.yaml beside the
        configuration, limited to AMENDABLE, so the frozen configuration file stays byte-identical."""
        p = self.path.with_name(self.path.stem + '.amendments.yaml')
        raw = yaml.safe_load(p.read_text()) if p.exists() else {}
        for section, keys in (raw or {}).items():
            bad = set(keys) - AMENDABLE.get(section, set())
            if bad:
                raise ValueError(f'{p.name}: {section}.{sorted(bad)} may not be amended after the freeze')
        return raw or {}

    @property
    def scoring_allocation(self) -> dict:
        """The allocation scoring settings: the configuration's, with the amendments applied."""
        return {**self.raw.get('allocation', {}), **self.amendments.get('allocation', {})}

    @property
    def repair_settings(self) -> dict:
        """Per platform, the settings the repaired configuration overrides (osstudy/screen.py)."""
        return {p: dict(s) for p, s in ((self.raw.get('repair') or {}).get('settings') or {}).items()}

    def variant_settings(self, platform: str, variant: str) -> dict:
        """The overrides of engines.<platform> a settings variant runs with: none for 'base'."""
        if variant not in VARIANTS:
            raise ValueError(f'unknown settings variant {variant!r}')
        return {} if variant == 'base' else self.repair_settings.get(platform, {})


def _validate(raw: dict) -> None:
    for conf, spec in raw['configurations'].items():
        platform = conf.split('/')[0]
        if platform not in PLATFORMS or len(conf.split('/')) != 2:
            raise ValueError(f'configuration {conf!r} must be <platform>/<mode> with a known platform')
        if spec['view'] not in VIEWS:
            raise ValueError(f'configuration {conf}: unknown view {spec["view"]!r}')
        unknown = set(spec['profiles']) - set(raw['profiles'])
        if unknown:
            raise ValueError(f'configuration {conf}: unknown profiles {sorted(unknown)}')
        for p in spec['profiles']:
            product_view = spec['view'].endswith('-product')
            if product_view != (raw['profiles'][p]['products'] > 1):
                raise ValueError(f'configuration {conf}: view {spec["view"]} does not fit profile {p}')
    order = raw['screen_order']
    if (set(order['profiles']) != set(raw['profiles']) or set(order['families']) != set(raw['families'])
            or len(order['profiles']) != len(raw['profiles']) or len(order['families']) != len(raw['families'])):
        raise ValueError('screen_order must list every profile and every family exactly once')
    al = raw['execution']['allowance_h']
    if not al['development'] + al['reserve_non_fitting'] <= al['total']:
        raise ValueError('execution.allowance_h: development + reserve exceed the total')
    cal = raw['calendar']
    if min(cal['init_weeks'], cal['train_weeks'], cal['test_weeks']) <= 0:
        raise ValueError('calendar: init, train and test weeks must be positive')
    if any(conf.startswith('robyn/') for conf in raw['configurations']) and min(cal['train_weeks'], cal['test_weeks']) < 2:
        # robyn.R serializes a one-element window (dates, fitted values) as a scalar, which the
        # frozen adapter cannot ingest (decisions.md D31)
        raise ValueError('calendar: with a Robyn configuration, train and test windows must be at least two weeks')
    for platform, settings in ((raw.get('repair') or {}).get('settings') or {}).items():
        unknown = set(settings) - set(raw['engines'].get(platform) or {})
        if platform not in PLATFORMS or unknown:
            raise ValueError(f'repair.settings.{platform}: not a platform, or not one of its engine settings: {sorted(unknown)}')


def config_path() -> Path:
    return Path(os.environ.get('OSSTUDY_CONFIG') or DEFAULT_CONFIG).resolve()


LOCATIONS = {'OSSTUDY_DATA': 'data', 'OSSTUDY_TRUTH': 'truth', 'OSSTUDY_RESULTS': 'results'}


def location(var: str) -> Path:
    """The directory an OSSTUDY_* variable selects, absolute (a relative value is read against the
    current directory, once, here), or the repository's own directory of that name."""
    return Path(os.environ.get(var) or ROOT / LOCATIONS[var]).resolve()


@lru_cache(maxsize=None)
def _load(path: str) -> Study:
    raw = yaml.safe_load(Path(path).read_text())
    _validate(raw)
    return Study(raw, Path(path))


def load() -> Study:
    return _load(str(config_path()))


def child_env(**extra) -> dict:
    """The environment of a child process: this process's, with the selected configuration and data
    locations made explicit and absolute (children run from the repository root, so a relative
    location would otherwise change meaning), the repository importable, and CPU-only numerics."""
    env = {**os.environ, 'OSSTUDY_CONFIG': str(config_path()), 'PYTHONPATH': str(ROOT), 'JAX_PLATFORMS': 'cpu',
           'TF_CPP_MIN_LOG_LEVEL': '2', 'CUDA_VISIBLE_DEVICES': ''}
    env.update({k: str(v) for k, v in extra.items()})
    env.update({var: str(Path(env.get(var) or ROOT / d).resolve()) for var, d in LOCATIONS.items()})
    return env
