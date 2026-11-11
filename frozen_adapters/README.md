# Adapter files as frozen

These seven files are the fitting adapters as they stood when the study was frozen on 2026-10-02
(commit 41cc761 of the private repository the study was run in). They are kept for audit and are
not imported by the study code.

- `engines/meridian.py`, `engines/pymc.py`, `engines/robyn.py`, `engines/robyn.R`: each
  platform's adapter
- `engines/_common.py`, `engines/_diag.py`: the two modules the adapters share
- `bundle.py`: the code that reads the data

The freeze record (`results/oss_laptop_v1/freeze.json` in the results archive) and all 310
evaluation fits carry a fingerprint of each platform's adapter: the first 16 hexadecimal digits of
the SHA-256 of its own file, `_common.py`, `_diag.py` and `bundle.py`, in that order, followed for
Robyn by `robyn.R`. `tests/oss/test_frozen_adapters.py` recomputes the three fingerprints from
these files:

| Platform | Fingerprint |
|---|---|
| Meridian | `edf06cb1290981ef` |
| PyMC-Marketing | `1e9aa04061cd3034` |
| Robyn | `19383f571e0ce7f0` |

The files under `osstudy/` are the current versions. They include the changes made after the
evaluation for the sensitivity analyses, the pre-release code review and the referee revisions
(the paper's Appendix A), so their fingerprints differ. `robyn.py`, `robyn.R` and `_common.py`
are unchanged.

The fingerprints do not cover the code that runs the fits, scores them or computes the allocation.
