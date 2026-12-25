"""Checks for the PhotonForge GDS loader port detection and filters."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from pta.config import load_config
from pta.pipeline import run_pipeline

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "pta.yaml"


def _load_script():
    path = ROOT / "scripts" / "load_gds_photonforge.py"
    spec = importlib.util.spec_from_file_location("load_gds_photonforge_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def chip_gds(tmp_path_factory):
    cfg = load_config(CONFIG_PATH, artifacts_dir=tmp_path_factory.mktemp("gds_loader"))
    run_pipeline(cfg, run_drc=False)
    return cfg.path("chip_gds")


def test_freeform_core_and_mux_ports_with_boundary_filter(chip_gds):
    module = _load_script()
    out = chip_gds.with_suffix(".ports.json")

    assert module.main([str(chip_gds), "--leaves-only", "--ports-json"]) == 0
    all_ports = json.loads(out.read_text(encoding="utf-8"))["cells"]
    assert len(all_ports["FREEFORM_CORE"]["ports"]) == 16
    assert len(all_ports["WDM_MUX_L0"]["ports"]) == 474

    assert (
        module.main([str(chip_gds), "--leaves-only", "--boundary", "xy", "--ports-json"])
        == 0
    )
    bounded = json.loads(out.read_text(encoding="utf-8"))["cells"]
    assert "PTA_GOLDEN_BUILD" not in bounded
    core = bounded["FREEFORM_CORE"]["ports"]
    assert len(core) == 8
    centers = sorted(
        (round(port["center_um"][0], 1), round(port["center_um"][1], 1)) for port in core
    )
    assert centers == [
        (-10.5, -6.0),
        (-10.5, -2.0),
        (-10.5, 2.0),
        (-10.5, 6.0),
        (10.5, -6.0),
        (10.5, -2.0),
        (10.5, 2.0),
        (10.5, 6.0),
    ]
    assert len(bounded["WDM_MUX_L0"]["ports"]) == 4
