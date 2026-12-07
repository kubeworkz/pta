from __future__ import annotations

import json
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
COMPACT_MODEL = DOCS / "compact-model.md"

#: A markdown heading, so a section can stop at the next heading of its own level or above
#: rather than at the next ``##`` and swallowing its subsections.
_HEADING = re.compile(r"^(?P<hashes>#{1,6}) ", re.M)
_BACKTICKED = re.compile(r"`([^`]+)`")
_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_]*$")


def doc_section(heading: str, path: Path = COMPACT_MODEL, one_line: bool = False) -> str:
    """One section of a doc, from ``heading`` to the next heading of its level or higher.

    The doc guards all read a section and parse what it claims, so the slicing lives here:
    a ``###`` section must not run on into the next subsection, and a ``##`` section must
    stop at the next ``##``. ``one_line`` collapses the wrapping, for prose regexes that
    cannot see across a line break; leave it off when the table structure matters.
    """
    text = path.read_text(encoding="utf-8")
    start = text.find(heading)
    assert start >= 0, f"{path.name} has no {heading!r} section"
    level = len(heading) - len(heading.lstrip("#"))
    end = len(text)
    for match in _HEADING.finditer(text, start + len(heading)):
        if len(match["hashes"]) <= level:
            end = match.start()
            break
    body = text[start:end]
    return re.sub(r"\s+", " ", body) if one_line else body


def backticked(text: str) -> list[str]:
    """Every backticked span of ``text``, in order, braces and placeholders included."""
    return _BACKTICKED.findall(text)


def backticked_identifiers(text: str) -> list[str]:
    """The backticked spans that are bare lower-case identifiers — parameter names."""
    return [name for name in _BACKTICKED.findall(text) if _IDENTIFIER.match(name)]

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


def module_source(module) -> str:
    """The source text of a module, for holding a hard-coded name to the code that has it."""
    return Path(module.__file__).read_text(encoding="utf-8")


def layout_manifest(cfg) -> dict:
    """The layout manifest the pipeline wrote for ``cfg``."""
    return json.loads(cfg.path("layout").read_text(encoding="utf-8"))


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
