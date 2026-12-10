"""Every EM-verification check has to fail on the mistake it names.

A report that only passes proves nothing, so each test builds the same small set of
artifacts — a manifest, a core S-matrix and a chip S-matrix — and then hands the report one
thing changed: a label with no artifact behind it, a label the backend does not produce, a
kind the card does not know, a matrix that is not reciprocal or not passive, a matrix sized
by another port count, a chip solved from another core, or a status outside the card's
vocabulary. The failure has to name the block or the number, not just raise a count.

The artifacts are written here, in the shape the pipeline writes them, so a check that
breaks is one the pipeline's own files would trip.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import yaml

from conftest import CONFIG_PATH
from pta import cells as cells_module
from pta import em_blocks as em_blocks_module
from pta.cli import main
from pta.config import load_config
from pta.core import build_core


def _block(name: str, kind: str, ports: int, status: str = "analytic") -> dict:
    """A block as the layout manifest describes it: a kind, a status and named ports."""
    half = ports // 2
    described = {
        f"IN_{index}": {"center": [0.0, float(index)], "direction": 0.0}
        for index in range(half)
    }
    described.update(
        {
            f"OUT_{index}": {"center": [10.0, float(index)], "direction": 180.0}
            for index in range(half)
        }
    )
    return {"name": name, "kind": kind, "status": status, "ports": described}


def _manifest(**changes) -> dict:
    """A manifest with a core and one mux, both analytic, as the shipped build writes them."""
    payload = {
        "blocks": [
            _block("FREEFORM_CORE", "freeform_core", 8),
            _block("WDM_MUX_L0", "wdm_mux", 4),
        ],
        "core_backend": "analytic",
        "model_status": {"freeform_core": "analytic", "wdm_mux": "analytic"},
    }
    payload.update(changes)
    return payload


def _matrix(scale: float = 0.45, size: int = 8) -> np.ndarray:
    """Three lines of a reciprocal, passive core: the identity at the card's alpha."""
    return np.tile(np.eye(size) * scale, (3, 1, 1))


def _write(tmp_path, matrix=None, backend="analytic", chip_backend=None):
    """The two S-matrices in the shape `pta all` writes them, and their paths."""
    core = tmp_path / "core_smatrix.npz"
    np.savez(
        core,
        s_matrix=_matrix() if matrix is None else matrix,
        backend=np.asarray(backend),
    )
    chip = tmp_path / "chip_smatrix.npz"
    np.savez(
        chip,
        s_matrix=np.zeros((3, 24, 24), dtype=complex),
        ports=np.asarray([]),
        freqs_hz=np.zeros(3),
        meta=np.asarray(
            json.dumps({"core_backend": backend if chip_backend is None else chip_backend})
        ),
    )
    return core, chip


def _card(tmp_path, **changes):
    """The shipped card with some entries changed, written beside the test's files."""
    payload = yaml.safe_load(em_blocks_module.CARD_PATH.read_text(encoding="utf-8"))
    for key, value in changes.items():
        payload[key] = value
    path = tmp_path / "em_blocks.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _report(tmp_path, manifest=None, matrix=None, backend="analytic", chip_backend=None):
    core, chip = _write(tmp_path, matrix=matrix, backend=backend, chip_backend=chip_backend)
    return em_blocks_module.report(
        em_blocks_module.load_card(), _manifest() if manifest is None else manifest, core, chip
    )


def _failed(payload) -> set[str]:
    return {check["check"] for check in payload["failures"]}


def test_a_label_backed_by_the_extraction_passes(tmp_path):
    """The only build that passes: a solve label with a solver's artifact and a clean matrix."""
    payload = _report(
        tmp_path,
        manifest=_manifest(
            blocks=[
                _block("FREEFORM_CORE", "freeform_core", 8, "em_verified"),
                _block("WDM_MUX_L0", "wdm_mux", 4),
            ],
            core_backend="tidy3d",
            model_status={"freeform_core": "em_verified", "wdm_mux": "analytic"},
        ),
        backend="tidy3d",
    )
    assert payload["passes"], payload["failures"]
    assert payload["status"] == "local"
    assert payload["coverage"]["solved_kinds"] == ["freeform_core"]
    assert payload["coverage"]["gaps"] == ["wdm_mux"]
    assert payload["core_backend"] == "tidy3d"


def test_a_solve_label_with_no_artifact_fails(tmp_path):
    """A mux has no extraction path, so nothing can prove a solve for it."""
    payload = _report(
        tmp_path,
        manifest=_manifest(
            blocks=[
                _block("FREEFORM_CORE", "freeform_core", 8),
                _block("WDM_MUX_L0", "wdm_mux", 4, "em_verified"),
            ],
            model_status={"freeform_core": "analytic", "wdm_mux": "em_verified"},
        ),
    )
    assert _failed(payload) == {"evidence"}
    assert "WDM_MUX_L0" in payload["failures"][0]["detail"]


def test_a_solve_label_on_an_analytic_core_fails(tmp_path):
    """The core's own label cannot outrun the backend string its npz records."""
    payload = _report(
        tmp_path,
        manifest=_manifest(
            blocks=[
                _block("FREEFORM_CORE", "freeform_core", 8, "em_verified"),
                _block("WDM_MUX_L0", "wdm_mux", 4),
            ],
            model_status={"freeform_core": "em_verified", "wdm_mux": "analytic"},
        ),
    )
    assert {"evidence", "consistency"} <= _failed(payload)
    assert "'analytic'" in payload["failures"][0]["detail"]


def test_a_label_the_backend_does_not_produce_fails(tmp_path):
    """A hand-raised core status is caught by the backend rule, not by the label itself."""
    payload = _report(
        tmp_path,
        manifest=_manifest(
            blocks=[
                _block("FREEFORM_CORE", "freeform_core", 8, "em_verified"),
                _block("WDM_MUX_L0", "wdm_mux", 4),
            ],
            model_status={"freeform_core": "analytic", "wdm_mux": "analytic"},
        ),
    )
    assert "consistency" in _failed(payload)
    detail = next(check["detail"] for check in payload["failures"] if check["check"] == "consistency")
    assert "backend 'analytic'" in detail


def test_a_kind_the_card_does_not_know_fails(tmp_path):
    """A block whose kind the card has never heard of is a status with no rule behind it."""
    manifest = _manifest(
        blocks=[
            _block("FREEFORM_CORE", "freeform_core", 8),
            _block("WDM_MUX_L0", "wdm_mux", 4),
            _block("LO_MMI_SPLITTER", "lo_splitter", 2),
        ]
    )
    payload = _report(tmp_path, manifest=manifest)
    assert "blocks" in _failed(payload)
    assert "'lo_splitter'" in next(
        check["detail"] for check in payload["failures"] if check["check"] == "blocks"
    )


def test_a_status_outside_the_vocabulary_fails(tmp_path):
    """`verified` is not a label this build may use; the card names the three it may."""
    manifest = _manifest(
        blocks=[
            _block("FREEFORM_CORE", "freeform_core", 8),
            _block("WDM_MUX_L0", "wdm_mux", 4, "verified"),
        ]
    )
    payload = _report(tmp_path, manifest=manifest)
    assert "labels" in _failed(payload)
    assert "'verified'" in next(
        check["detail"] for check in payload["failures"] if check["check"] == "labels"
    )


def test_a_matrix_sized_by_another_port_count_fails(tmp_path):
    """An extraction of the wrong block cannot be the core's matrix, whatever its label."""
    payload = _report(tmp_path, matrix=_matrix(size=6))
    assert "matrix" in _failed(payload)
    assert "6 x 6" in next(
        check["detail"] for check in payload["failures"] if check["check"] == "matrix"
    )


def test_a_non_reciprocal_matrix_fails(tmp_path):
    """A core is reciprocal; an array that is not is not a core S-matrix."""
    matrix = _matrix()
    matrix[:, 0, 1] = 0.2
    payload = _report(tmp_path, matrix=matrix)
    assert _failed(payload) == {"physics"}
    assert "transpose" in payload["failures"][0]["detail"]


def test_a_matrix_that_amplifies_fails(tmp_path):
    """Passivity is the second half of the anchor: a gain above one is not a passive block."""
    payload = _report(tmp_path, matrix=_matrix(scale=1.5))
    assert _failed(payload) == {"physics"}
    assert "singular value" in payload["failures"][0]["detail"]


def test_a_chip_solved_from_another_core_fails(tmp_path):
    """A stale chip matrix and a fresh core would silently disagree about the kernel."""
    payload = _report(tmp_path, chip_backend="tidy3d")
    assert _failed(payload) == {"chip"}
    assert "tidy3d" in payload["failures"][0]["detail"]


def test_a_core_with_no_backend_fails(tmp_path):
    """A legacy npz with no backend string is neither a solve nor a model, so it cannot pass."""
    core, chip = _write(tmp_path)
    data = dict(np.load(core))
    np.savez(core, s_matrix=data["s_matrix"], backend=np.asarray("unknown"))
    payload = em_blocks_module.report(
        em_blocks_module.load_card(), _manifest(), core, chip
    )
    assert "consistency" in _failed(payload)
    assert "unverified" in next(
        check["detail"] for check in payload["failures"] if check["check"] == "consistency"
    )


def test_the_card_refuses_an_artifact_the_build_does_not_write(tmp_path):
    """Evidence has to name a file this build writes, or the label points at nothing."""
    path = _card(tmp_path, evidence={"freeform_core": "published_extraction.json"})
    with pytest.raises(em_blocks_module.EmBlockError, match="not an artifact this build"):
        em_blocks_module.load_card(path)


def test_the_card_refuses_a_vocabulary_that_drops_a_label(tmp_path):
    """The manifest writes `em_verified`; a card that does not name it cannot check it."""
    path = _card(tmp_path, labels=["analytic", "unverified"])
    with pytest.raises(em_blocks_module.EmBlockError, match="em_verified"):
        em_blocks_module.load_card(path)


def test_the_card_names_every_kind_the_cell_library_places():
    """The two cards describe one build: a cell kind with no status rule is a silent gap."""
    library = cells_module.load_card()
    card = em_blocks_module.load_card()
    kinds = {cell.kind for cell in library.cells}
    assert kinds == set(card.evidence), (
        f"the cell library places {sorted(kinds)}; the EM card names {sorted(card.evidence)}"
    )


def test_the_report_says_how_much_is_still_a_model(tmp_path):
    """The report says how much of the build is still a model, not only that it passes."""
    payload = _report(tmp_path)
    assert payload["passes"], payload["failures"]
    assert payload["coverage"] == {"solved_kinds": [], "gaps": ["freeform_core", "wdm_mux"]}
    summary = em_blocks_module.summarize(payload)
    assert "0/2 kind(s) solve-backed" in summary
    assert "freeform_core" in summary


def test_an_ingested_tidy3d_core_reads_em_verified_end_to_end(tmp_path, capsys):
    """The path the gap item names: an extracted core, not only the analytic surrogate.

    `pta import-em` writes `backend: tidy3d` into `core_smatrix.npz`, and that string is
    what carries the block to `em_verified`. So the test runs the real pipeline on such a
    core and then `pta em-blocks` on the build it wrote: the sample artifacts in the other
    tests would only prove the check's arithmetic, and this proves the reporting path the
    gap row describes. `freeform_core` has to leave the gap list; the other three kinds
    stay there, because no extraction path exists for them.
    """
    cfg = load_config(
        CONFIG_PATH,
        N=2,
        wavelengths_um=[1.55, 1.56],
        # A small region keeps the build quick; the density below puts material 0.15 um
        # inside each port boundary, which is what an extracted core has to present so
        # the access stub lands instead of floating (the same recipe as the padding test).
        design_lx=6.0,
        design_ly=6.0,
        artifacts_dir=tmp_path / "cfg",
    )
    density = np.zeros((cfg.nx, cfg.ny))
    inner = int(round(0.15 / cfg.dl_opt))
    for index in range(cfg.N):
        low = int(round((cfg.port_y(index) + 0.45 + cfg.design_ly / 2) / cfg.dl_opt))
        high = int(round((cfg.port_y(index) + 0.75 + cfg.design_ly / 2) / cfg.dl_opt))
        density[inner:, low:high] = 1.0
    core = build_core(cfg, density=density, backend="tidy3d")
    core_path = core.save(tmp_path / "core_smatrix.npz")
    config_path = cfg.save(tmp_path / "config.yaml")
    run = tmp_path / "run"

    exit_code = main(
        ["all", "--config", str(config_path), "--core", str(core_path), "--out", str(run)]
    )
    captured = capsys.readouterr()
    assert exit_code == 0, captured.err

    exit_code = main(["em-blocks", "--config", str(config_path), "--out", str(run)])
    captured = capsys.readouterr()
    assert exit_code == 0, captured.err

    payload = json.loads((run / "em_block_report.json").read_text(encoding="utf-8"))
    assert payload["passes"], payload["failures"]
    assert payload["core_backend"] == "tidy3d"
    core_block = next(block for block in payload["blocks"] if block["kind"] == "freeform_core")
    assert core_block["status"] == "em_verified"
    assert payload["coverage"]["solved_kinds"] == ["freeform_core"]
    assert "freeform_core" not in payload["coverage"]["gaps"]
    assert set(payload["coverage"]["gaps"]) == {
        "homodyne_hybrid",
        "tfln_mzm",
        "wdm_mux",
    }
    assert "1/4 kind(s) solve-backed" in captured.out
