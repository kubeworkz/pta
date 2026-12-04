from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pta.config import load_config  # noqa: E402
from pta.pipeline import run_pipeline  # noqa: E402

CONFIG_PATH = ROOT / "configs" / "pta.yaml"
DOCS = ROOT / "docs"

# Doc snippets import the prototype's old package layout and matplotlib; the tests
# run the shipped package, so rewrite those two imports before executing a fence.
_FENCE_IMPORTS = (
    ("from src.photonic_accelerator.config import AcceleratorConfig", "from pta.config import AcceleratorConfig"),
    ("import matplotlib.pyplot as plt\n", "\n"),
)


def fence_source(path: Path, needle: str) -> str:
    """Return the doc's Python fence containing ``needle``, made importable.

    The doc snippets are the design notes' own source of truth, so tests execute
    the fence itself rather than a copy; the two import rewrites are the only
    edits applied.
    """
    text = path.read_text(encoding="utf-8")
    blocks = re.findall(r"```python\r?\n(.*?)```", text, re.S)
    assert blocks, f"{path.name} has no python fences"
    source = next((block for block in blocks if needle in block), None)
    assert source is not None, f"{path.name} has no fence containing {needle!r}"
    source = source.replace("\r\n", "\n")
    for old, new in _FENCE_IMPORTS:
        source = source.replace(old, new)
    return source


def load_fence(path: Path, needle: str, name: str):
    """Execute the doc fence containing ``needle`` and return its top-level ``name``."""
    namespace: dict[str, object] = {}
    exec(compile(fence_source(path, needle), str(path), "exec"), namespace)
    assert name in namespace, f"{path.name} fence containing {needle!r} does not define {name!r}"
    return namespace[name]


@pytest.fixture(scope="session")
def cfg():
    return load_config(CONFIG_PATH)


@pytest.fixture(scope="session")
def small_cfg(tmp_path_factory):
    return load_config(
        CONFIG_PATH,
        N=2,
        wavelengths_um=[1.55, 1.56],
        artifacts_dir=tmp_path_factory.mktemp("pta_artifacts"),
    )


@pytest.fixture(scope="session")
def pipeline_result(small_cfg):
    return run_pipeline(small_cfg, run_drc=False)
