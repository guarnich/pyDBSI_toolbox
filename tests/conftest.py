"""
Isolation of the module-level test switches when the whole suite runs in ONE pytest process.

Each test file can also be run on its own (`python tests/test_x.py`); several of them set
`_ALLOW_B0_SIGMA = True` at import time (synthetic voxels have no MP-PCA noise map), while
`test_noise_map.py` sets it to False on purpose to check that a fit without a map is refused.
Under pytest every file is imported at collection, before any test runs, so a test that turned
the switch off left it off for every test that came after it: those tests then failed with
"MP-PCA noise_map is required" although they pass on their own (16 failures, 2026-12-07).

The fixture below restores the value each test started with, so no test can change the
behaviour of another one. It does not change what any single test checks.
"""
import importlib

import pytest

_MOD = importlib.import_module("dbsi_toolbox.model_Niso_adaptive_ff_thr")
_SWITCHES = ("_ALLOW_B0_SIGMA",)


@pytest.fixture(autouse=True)
def _restore_module_switches():
    saved = {name: getattr(_MOD, name) for name in _SWITCHES}
    yield
    for name, value in saved.items():
        setattr(_MOD, name, value)
