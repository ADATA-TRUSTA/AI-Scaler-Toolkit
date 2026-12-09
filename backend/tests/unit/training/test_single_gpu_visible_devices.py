"""F-0056: single-GPU training worker must honour an inherited GPU restriction."""

import pytest

from service.training.training_process import _single_gpu_visible_devices


@pytest.mark.parametrize(
    ("inherited", "expected"),
    [
        (None, "0"),
        ("", "0"),
        ("1", "1"),
        ("2,3", "2"),
        (" 1 , 0", "1"),
        ("GPU-abc123,GPU-def", "GPU-abc123"),
    ],
)
def test_single_gpu_visible_devices(inherited, expected):
    assert _single_gpu_visible_devices(inherited) == expected
