"""
transformers 5.25 kernelizes every model it loads with Hub kernels unless USE_HUB_KERNELS says otherwise.

The Hub's liger layers import Triton, which Windows does not have: the release CI's Windows post-test of v0.8.0
ended a model load with "No module named 'triton'". settings.py turns the Hub kernels off on Windows only.
"""

import pytest

from service.settings import _default_hub_kernels

pytestmark = pytest.mark.inference


def test_windows_turns_hub_kernels_off_by_default():
    env: dict[str, str] = {}
    _default_hub_kernels("win32", env)
    assert env == {"USE_HUB_KERNELS": "NO"}


def test_a_value_the_person_set_stays_on_windows():
    env = {"USE_HUB_KERNELS": "YES"}
    _default_hub_kernels("win32", env)
    assert env == {"USE_HUB_KERNELS": "YES"}


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_other_platforms_keep_the_default(platform):
    env: dict[str, str] = {}
    _default_hub_kernels(platform, env)
    assert env == {}
