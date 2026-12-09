"""
setup_env.sh must not leave a causal-conv1d built against a previous torch.

uv keys its build cache on causal-conv1d's own version. The torch 2.13 -> 2.15 upgrade kept
causal-conv1d at 1.6.2.post1, so re-running setup on a machine that had installed the old
release put the old build back from the cache, and ``import causal_conv1d`` then failed with
an undefined symbol. The sync itself reported success. A fresh machine has no such cache entry,
which is why only an upgrade showed it.
"""

from pathlib import Path

import pytest

pytestmark = [pytest.mark.finetune]

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "linux" / "setup_env.sh"


def _build_branch() -> str:
    """Return the script text from the compiled causal-conv1d branch to its end."""
    text = SCRIPT.read_text(encoding="utf-8")
    start = text.index("(building causal-conv1d)")
    end = text.index("\nelse\n", start)
    return text[start:end]


def test_the_compiled_build_is_imported_after_the_sync():
    assert "import causal_conv1d" in _build_branch()


def test_a_build_that_does_not_import_is_dropped_from_the_cache_and_rebuilt():
    branch = _build_branch()
    clean = branch.index("uv cache clean causal-conv1d")
    rebuild = branch.index("sync_env --reinstall-package causal-conv1d")
    assert clean < rebuild, "the cache has to be cleaned first, or the reinstall reuses it"


def test_a_build_that_still_does_not_import_stops_setup():
    branch = _build_branch()
    rebuild = branch.index("sync_env --reinstall-package causal-conv1d")
    assert "die " in branch[rebuild:]
