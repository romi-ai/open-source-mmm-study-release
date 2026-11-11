"""The adapter files as they stood at the freeze (frozen_adapters/) reproduce the fingerprints that
the freeze record and every evaluation fit carry."""
import json

import pytest

from osstudy import results
from osstudy.config import ROOT, location

FROZEN = ROOT / 'frozen_adapters'
# adapter_sha256 in results/oss_laptop_v1/freeze.json and in the provenance of the 310 evaluation fits
FINGERPRINTS = {'meridian': 'edf06cb1290981ef', 'pymc': '1e9aa04061cd3034', 'robyn': '19383f571e0ce7f0'}


@pytest.mark.parametrize('platform', sorted(FINGERPRINTS))
def test_frozen_files_reproduce_the_freeze_fingerprints(platform):
    assert results.adapter_hash(platform, FROZEN) == FINGERPRINTS[platform]


def test_fingerprints_are_those_of_the_freeze_record():
    path = location('OSSTUDY_RESULTS') / 'oss_laptop_v1' / 'freeze.json'
    if not path.exists():
        pytest.skip('the freeze record is in the results archive')
    frozen = json.loads(path.read_text())['configurations']
    assert {conf.split('/')[0]: v['adapter_sha256'] for conf, v in frozen.items()} == FINGERPRINTS


def test_robyn_adapter_is_unchanged_since_the_freeze():
    """The paper's Appendix A, item 27. The fingerprint of Robyn's later fits still differs from the
    frozen one, because it also covers _diag.py and bundle.py, which changed after the evaluation."""
    for name in ('robyn.py', 'robyn.R', '_common.py'):
        assert (ROOT / 'osstudy' / 'engines' / name).read_bytes() == (FROZEN / 'engines' / name).read_bytes(), name
    assert results.adapter_hash('robyn') != FINGERPRINTS['robyn']
