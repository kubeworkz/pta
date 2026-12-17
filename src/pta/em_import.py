"""Import a Tidy3D-solved core into the PTA core interchange format.

The four verification simulations written by :mod:`pta.t3d` each excite one input port and
record one mode monitor per output port. Extract the complex transmission of each output
mode at every comb line from the solved ``SimulationData`` and save it per input as::

    monitors/verify_in0.npz     # amplitudes[k, o] = IN_0 -> OUT_o at line k
    monitors/verify_in1.npz
    ...

Each monitor archive holds ``amplitudes`` with shape ``(K, N)`` (complex) and may hold
``freqs_hz`` with shape ``(K,)``; when present the frequencies must match the configured
comb. A plain ``.npy`` amplitude array is accepted too. The adjoint mask is a
``(cfg.nx, cfg.ny)`` density map in ``[0, 1]`` saved as ``.npy``, or as ``.npz`` with key
``density``.

The assembled core is reciprocal by construction: the transmission columns from the
forward runs form the lower-left block and its transpose the upper-right block. Reflection
is not imported; the standard physics report is run on the result, and a non-passive
S-matrix (a monitor normalization error) is rejected instead of clipped.

With the solved :class:`tidy3d.SimulationData` objects in hand, skip the manual archive
step: :func:`extract_monitor_amplitudes` reads the output mode monitors,
:func:`extract_density` maps an optimised custom medium (isotropic or anisotropic) back to
a density using the design region's ``eps_bounds`` (or an explicit array), and
:func:`extract_em_results` writes both in the format consumed by :func:`import_core`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import core as core_module
from . import smodels
from .config import AcceleratorConfig

#: Complex field tolerance when checking the monitor comb against the configured one.
FREQ_TOLERANCE_HZ = 1e6

MONITOR_TEMPLATE = "verify_in{index}.npz"


class EmImportError(ValueError):
    """The Tidy3D density or monitor export could not be turned into a core."""


@dataclass
class EmImportResult:
    """Assembled core, the file it was written to, and its physics report."""

    core: core_module.CoreModel
    path: Path
    report: dict[str, Any]


def _load(path: str | Path, what: str):
    try:
        return np.load(Path(path), allow_pickle=False)
    except FileNotFoundError as exc:
        raise EmImportError(f"{what} file not found: {path}") from exc
    except Exception as exc:  # malformed npy/npz
        raise EmImportError(f"cannot read {what} {path}: not a valid npy/npz") from exc


def load_simulation_data(
    path: str | Path, *, monitor_names: Sequence[str] | None = None
) -> Any:
    """Load a downloaded Tidy3D ``SimulationData`` file.

    ``monitor_names`` limits the loaded monitor data, which keeps the four verification
    result files from materialising fields the importer does not need.
    """
    import tidy3d as td

    try:
        return td.SimulationData.from_file(Path(path), monitor_names=monitor_names)
    except FileNotFoundError as exc:
        raise EmImportError(f"SimulationData file not found: {path}") from exc
    except Exception as exc:
        raise EmImportError(
            f"cannot read SimulationData {path}: not a valid Tidy3D result"
        ) from exc


def _close(loaded) -> None:
    if isinstance(loaded, np.lib.npyio.NpzFile):
        loaded.close()


def validate_density(
    cfg: AcceleratorConfig, density: np.ndarray, *, source: str = "density"
) -> np.ndarray:
    """Check the density grid and value range; returns a clipped copy."""
    density = np.asarray(density, dtype=float)
    expected = (cfg.nx, cfg.ny)
    if density.shape != expected:
        raise EmImportError(
            f"{source} has shape {density.shape}, expected {expected} "
            f"({cfg.design_lx:g} x {cfg.design_ly:g} um at {cfg.dl_opt:g} um)"
        )
    if not np.all(np.isfinite(density)):
        raise EmImportError(f"{source} contains non-finite values")
    low = float(np.min(density))
    high = float(np.max(density))
    if low < -1e-6 or high > 1.0 + 1e-6:
        raise EmImportError(f"{source} must be in [0, 1], got [{low:.4g}, {high:.4g}]")
    return np.clip(density, 0.0, 1.0)


def load_density(path: str | Path, cfg: AcceleratorConfig) -> np.ndarray:
    """Read a ``.npy`` density map or an ``.npz`` archive with a ``density`` key."""
    loaded = _load(path, "density")
    try:
        if isinstance(loaded, np.lib.npyio.NpzFile):
            if "density" not in loaded.files:
                raise EmImportError(f"density archive {path} has no 'density' array")
            values = loaded["density"]
        else:
            values = loaded
        try:
            density = np.asarray(values, dtype=float)
        except (TypeError, ValueError) as exc:
            raise EmImportError(f"density {path} is not a numeric array") from exc
    finally:
        _close(loaded)
    return validate_density(cfg, density, source=f"density {path}")


def load_amplitudes(path: str | Path, cfg: AcceleratorConfig) -> np.ndarray:
    """Read one input's ``(K, N)`` complex transmission matrix from a monitor export."""
    loaded = _load(path, "monitor")
    freqs: np.ndarray | None = None
    try:
        if isinstance(loaded, np.lib.npyio.NpzFile):
            if "amplitudes" not in loaded.files:
                raise EmImportError(f"monitor {path} has no 'amplitudes' array")
            values = loaded["amplitudes"]
            if "freqs_hz" in loaded.files:
                freqs = np.asarray(loaded["freqs_hz"], dtype=float)
        else:
            values = loaded
        try:
            amplitudes = np.asarray(values, dtype=complex)
        except (TypeError, ValueError) as exc:
            raise EmImportError(f"monitor {path} is not a complex amplitude array") from exc
    finally:
        _close(loaded)

    expected = (cfg.K, cfg.N)
    if amplitudes.shape != expected:
        raise EmImportError(
            f"monitor {path} has shape {amplitudes.shape}, expected {expected} (K lines x N outputs)"
        )
    if not np.all(np.isfinite(amplitudes)):
        raise EmImportError(f"monitor {path} contains non-finite amplitudes")
    expected_freqs = cfg.freqs_hz
    if freqs is not None and (
        freqs.shape != expected_freqs.shape
        or not np.allclose(freqs, expected_freqs, rtol=0.0, atol=FREQ_TOLERANCE_HZ)
    ):
        raise EmImportError(f"monitor {path} is for a different comb grid")
    return amplitudes


def load_monitors(directory: str | Path, cfg: AcceleratorConfig) -> np.ndarray:
    """Read ``verify_in0..N-1`` and return ``(N, K, N)`` as ``[input, line, output]``."""
    directory = Path(directory)
    if not directory.exists():
        raise EmImportError(f"monitor directory not found: {directory}")
    if not directory.is_dir():
        raise EmImportError(f"monitor path is not a directory: {directory}")
    columns = []
    for index in range(cfg.N):
        candidates = [
            directory / MONITOR_TEMPLATE.format(index=index),
            directory / f"verify_in{index}.npy",
        ]
        path = next((candidate for candidate in candidates if candidate.exists()), None)
        if path is None:
            raise EmImportError(
                f"monitor for input {index} not found in {directory} "
                f"(expected verify_in{index}.npz)"
            )
        columns.append(load_amplitudes(path, cfg))
    return np.stack(columns)


def assemble_core(
    cfg: AcceleratorConfig,
    density: np.ndarray,
    columns: np.ndarray,
    *,
    backend: str = "tidy3d",
    note: str | None = None,
) -> core_module.CoreModel:
    """Assemble and check a reciprocal, passive core from monitor amplitudes."""
    density = validate_density(cfg, density)
    columns = np.asarray(columns, dtype=complex)
    expected = (cfg.N, cfg.K, cfg.N)
    if columns.shape != expected:
        raise EmImportError(
            f"monitor amplitudes must have shape {expected} (input, line, output), "
            f"got {columns.shape}"
        )
    if not np.all(np.isfinite(columns)):
        raise EmImportError("monitor amplitudes contain non-finite values")

    transmission = np.transpose(columns, (1, 2, 0))  # (K, out, in)
    n = cfg.N
    s_matrix = np.zeros((cfg.K, 2 * n, 2 * n), dtype=complex)
    s_matrix[:, n:, :n] = transmission
    s_matrix[:, :n, n:] = np.swapaxes(transmission, 1, 2)

    from .weights import target_matrices

    assembled = core_module.CoreModel(
        freqs_hz=cfg.freqs_hz,
        s_matrix=s_matrix,
        weights=target_matrices(cfg),
        phi_ref=cfg.phi_ref,
        alpha=cfg.alpha_scale,
        backend=backend,
        density=density,
        design_lx=cfg.design_lx,
        design_ly=cfg.design_ly,
        dl_opt=cfg.dl_opt,
        note=note
        or (
            "S-matrix assembled from Tidy3D forward runs: output-port mode monitor "
            "amplitudes form the transmission block, which is reflected into a "
            "reciprocal scatterer; reflection is not imported."
        ),
    )
    report = core_module.physics_report(assembled)
    if not report["reciprocal"]:
        raise EmImportError("assembled S-matrix is not reciprocal")
    if not report["passive"]:
        worst = max(line["max_singular_value"] for line in report["lines"])
        raise EmImportError(
            f"monitor amplitudes are not passive: max singular value {worst:.6g} exceeds 1; "
            "check the mode-monitor normalization"
        )
    return assembled


def import_core(
    cfg: AcceleratorConfig,
    density_path: str | Path,
    monitor_dir: str | Path,
    out_path: str | Path | None = None,
    *,
    backend: str = "tidy3d",
    note: str | None = None,
) -> EmImportResult:
    """Build the core from a Tidy3D density map and monitor directory, then save it."""
    density = load_density(density_path, cfg)
    columns = load_monitors(monitor_dir, cfg)
    assembled = assemble_core(cfg, density, columns, backend=backend, note=note)
    path = Path(out_path) if out_path is not None else cfg.path("core_npz")
    assembled.save(path)
    return EmImportResult(
        core=assembled, path=path, report=core_module.physics_report(assembled)
    )


# -- WDM mux S-matrix extraction and import -----------------------------------

MUX_MONITOR_TEMPLATE = "mux_k{ring}_in_{launch}.npz"
MUX_MONITORS = ("launch_right", "other_right", "other_left", "launch_reflection")


@dataclass
class MuxImportResult:
    """Assembled mux S-matrix, the file it was written to, and its physics report."""

    model: smodels.MuxSMatrix
    path: Path
    report: dict[str, Any]


@dataclass
class ExtractedMux:
    """Directory holding the mux monitor archives written from SimulationData."""

    monitors_dir: Path


def _mux_monitor_values(
    sim_data: Any, cfg: AcceleratorConfig, monitor_name: str, *, direction: str = "+"
) -> np.ndarray:
    """Sample one mode monitor at the comb lines from a dense mux monitor band."""
    try:
        monitor_data = sim_data[monitor_name]
    except Exception as exc:
        available = [
            monitor.name
            for monitor in getattr(
                getattr(sim_data, "simulation", None), "monitors", ()
            )
            or ()
        ]
        raise EmImportError(
            f"mux data has no monitor {monitor_name!r} (available: {available})"
        ) from exc
    amps = monitor_data.amps
    if "direction" in amps.dims:
        directions = [str(value) for value in amps.coords["direction"].values]
        if direction not in directions:
            raise EmImportError(
                f"monitor {monitor_name!r} has directions {directions}, expected {direction!r}"
            )
        amps = amps.sel(direction=direction)
    if "mode_index" in amps.dims:
        modes = [int(value) for value in amps.coords["mode_index"].values]
        if 0 not in modes:
            raise EmImportError(f"monitor {monitor_name!r} has no fundamental mode")
        amps = amps.sel(mode_index=0)
    if set(amps.dims) != {"f"}:
        raise EmImportError(
            f"monitor {monitor_name!r} amplitudes have dimensions {tuple(amps.dims)}, "
            "expected (f,) after selecting direction and mode 0"
        )
    freqs = np.asarray(amps.coords["f"].values, dtype=float)
    values = np.asarray(amps.values, dtype=complex)
    if freqs.size == 0:
        raise EmImportError(f"monitor {monitor_name!r} has no frequency samples")
    result = np.zeros(len(cfg.freqs_hz), dtype=complex)
    for line, target in enumerate(cfg.freqs_hz):
        nearest = int(np.argmin(np.abs(freqs - target)))
        if abs(float(freqs[nearest]) - float(target)) > FREQ_TOLERANCE_HZ:
            raise EmImportError(f"monitor {monitor_name!r} is for a different comb grid")
        result[line] = values[nearest]
    if not np.all(np.isfinite(result)):
        raise EmImportError(f"monitor {monitor_name!r} contains non-finite amplitudes")
    return result


def extract_mux_amplitudes(
    sim_data: Any, cfg: AcceleratorConfig, *, launch: str = "drop"
) -> np.ndarray:
    """Return one ring run's ``(K,)`` transfer to ``BUS_OUT`` at every comb line.

    For ``launch="drop"`` the monitor is ``other_right`` on the through bus, so the
    amplitude is ``S[CH_IN_k -> BUS_OUT]`` for the ring of that run. For
    ``launch="bus"`` the same monitor reads the mirror-path transfer, used for the
    launch-column check. The other monitors (``launch_right``, ``other_left`` and
    ``launch_reflection``) are not imported into the mux S-matrix: the drawn mux block
    has only ``CH_IN_k`` and ``BUS_OUT`` ports, so reflections and through/continuation
    terms stay outside the model scope.
    """
    if launch not in ("bus", "drop"):
        raise EmImportError(f"mux launch must be 'bus' or 'drop', got {launch!r}")
    return _mux_monitor_values(sim_data, cfg, "other_right", direction="+")


def extract_mux_results(
    cfg: AcceleratorConfig,
    drop_data: Sequence[Any],
    out_dir: str | Path,
    *,
    bus_data: Sequence[Any] | None = None,
) -> ExtractedMux:
    """Write the importer's mux monitor archives from the ring solve data.

    ``drop_data`` has one SimulationData per ring (ring order, drop-bus launch).
    ``bus_data`` is the matching list for the through-bus launch and is optional;
    when given it is saved for the launch-column check in :func:`import_mux`.
    """
    drop_data = list(drop_data)
    if len(drop_data) != cfg.K:
        raise EmImportError(
            f"expected {cfg.K} mux drop-launch simulation(s), one per ring, got {len(drop_data)}"
        )
    if bus_data is not None:
        bus_data = list(bus_data)
        if len(bus_data) != cfg.K:
            raise EmImportError(
                f"expected {cfg.K} mux bus-launch simulation(s), one per ring, "
                f"got {len(bus_data)}"
            )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for ring, sim_data in enumerate(drop_data):
        amplitudes = extract_mux_amplitudes(sim_data, cfg, launch="drop")
        np.savez(
            out / MUX_MONITOR_TEMPLATE.format(ring=ring, launch="drop"),
            amplitudes=amplitudes,
            freqs_hz=cfg.freqs_hz,
        )
    if bus_data is not None:
        for ring, sim_data in enumerate(bus_data):
            amplitudes = extract_mux_amplitudes(sim_data, cfg, launch="bus")
            np.savez(
                out / MUX_MONITOR_TEMPLATE.format(ring=ring, launch="bus"),
                amplitudes=amplitudes,
                freqs_hz=cfg.freqs_hz,
            )
    return ExtractedMux(monitors_dir=out)


def load_mux_amplitudes(path: str | Path, cfg: AcceleratorConfig) -> np.ndarray:
    """Read one ring's ``(K,)`` complex transfer array from a monitor archive."""
    loaded = _load(path, "mux monitor")
    freqs: np.ndarray | None = None
    try:
        if isinstance(loaded, np.lib.npyio.NpzFile):
            if "amplitudes" not in loaded.files:
                raise EmImportError(f"mux monitor {path} has no 'amplitudes' array")
            values = loaded["amplitudes"]
            if "freqs_hz" in loaded.files:
                freqs = np.asarray(loaded["freqs_hz"], dtype=float)
        else:
            values = loaded
        try:
            amplitudes = np.asarray(values, dtype=complex)
        except (TypeError, ValueError) as exc:
            raise EmImportError(f"mux monitor {path} is not a complex amplitude array") from exc
    finally:
        _close(loaded)
    expected = (cfg.K,)
    if amplitudes.shape != expected:
        raise EmImportError(
            f"mux monitor {path} has shape {amplitudes.shape}, expected {expected} (K lines)"
        )
    if not np.all(np.isfinite(amplitudes)):
        raise EmImportError(f"mux monitor {path} contains non-finite amplitudes")
    expected_freqs = cfg.freqs_hz
    if freqs is not None and (
        freqs.shape != expected_freqs.shape
        or not np.allclose(freqs, expected_freqs, rtol=0.0, atol=FREQ_TOLERANCE_HZ)
    ):
        raise EmImportError(f"mux monitor {path} is for a different comb grid")
    return amplitudes


def load_mux_monitors(
    directory: str | Path, cfg: AcceleratorConfig
) -> tuple[np.ndarray, np.ndarray | None]:
    """Read per-ring drop and (when present) bus launch columns from ``directory``."""
    directory = Path(directory)
    if not directory.exists():
        raise EmImportError(f"mux monitor directory not found: {directory}")
    if not directory.is_dir():
        raise EmImportError(f"mux monitor path is not a directory: {directory}")

    def columns(launch: str, *, required: bool) -> np.ndarray | None:
        rows = []
        for ring in range(cfg.K):
            candidates = [
                directory / MUX_MONITOR_TEMPLATE.format(ring=ring, launch=launch),
                directory / f"mux_k{ring}_in_{launch}.npy",
            ]
            path = next((candidate for candidate in candidates if candidate.exists()), None)
            if path is None:
                if not required:
                    return None
                raise EmImportError(
                    f"mux monitor for ring {ring} ({launch} launch) not found in {directory} "
                    f"(expected mux_k{ring}_in_{launch}.npz)"
                )
            rows.append(load_mux_amplitudes(path, cfg))
        return np.stack(rows)

    drop = columns("drop", required=True)
    bus = columns("bus", required=False)
    assert drop is not None
    return drop, bus


def assemble_mux(
    cfg: AcceleratorConfig,
    transfers: np.ndarray,
    *,
    backend: str = "tidy3d",
    note: str | None = None,
    bus_transfers: np.ndarray | None = None,
    column_tolerance: float = 1e-2,
) -> smodels.MuxSMatrix:
    """Assemble a reciprocal, passive mux S-matrix from per-ring channel transfers.

    The model keeps the drawn mux block's port subset: for each line it stores
    ``CH_IN_k -> BUS_OUT`` and its transpose only. All other entries (CH_IN_k
    reflection, CH_IN-to-CH_IN cross-coupling, BUS_OUT reflection, and the dropped
    guide's continuation and cross terms seen by the other monitors) are set to zero
    by assumption, not measured to be zero. The artifact's ``model_scope`` states this
    limit so an ``em_verified`` label does not imply a full four-port-per-ring import.
    """
    transfers = np.asarray(transfers, dtype=complex)
    expected = (cfg.K, cfg.K)
    if transfers.shape != expected:
        raise EmImportError(
            f"mux transfers must have shape {expected} (ring, line), got {transfers.shape}"
        )
    if not np.all(np.isfinite(transfers)):
        raise EmImportError("mux transfers contain non-finite values")
    if bus_transfers is not None:
        bus = np.asarray(bus_transfers, dtype=complex)
        if bus.shape != expected:
            raise EmImportError(
                f"mux bus-launch transfers must have shape {expected} (ring, line), "
                f"got {bus.shape}"
            )
        if not np.all(np.isfinite(bus)):
            raise EmImportError("mux bus-launch transfers contain non-finite values")
        difference = float(np.max(np.abs(transfers - bus)))
        if difference > column_tolerance:
            raise EmImportError(
                f"mux drop and bus launch columns differ by {difference:.3g}, above "
                f"{column_tolerance:.3g}; check the mode-monitor normalization"
            )

    ports = tuple(f"CH_IN_{k}" for k in range(cfg.K)) + ("BUS_OUT",)
    count = len(ports)
    bus_index = count - 1
    s_matrix = np.zeros((cfg.K, count, count), dtype=complex)
    for ring in range(cfg.K):
        response = transfers[ring]
        # CH_IN_ring -> BUS_OUT, and its transpose for a reciprocal block.
        s_matrix[:, bus_index, ring] = response
        s_matrix[:, ring, bus_index] = response

    model = smodels.MuxSMatrix(
        freqs_hz=cfg.freqs_hz.copy(),
        ports=ports,
        s_matrix=s_matrix,
        backend=backend,
        note=note
        or (
            "S-matrix assembled from Tidy3D mux forward runs: the other_right monitor "
            "of each drop-launch ring case gives CH_IN_k -> BUS_OUT at every comb line, "
            "reflected into a reciprocal scatterer. Only the drawn block's CH_IN_k and "
            "BUS_OUT terms are imported; reflections and through/continuation terms "
            "seen by the other monitors are not."
        ),
    )
    report = smodels.mux_physics_report(model)
    if not report["reciprocal"]:
        raise EmImportError("assembled mux S-matrix is not reciprocal")
    if not report["passive"]:
        worst = max(line["max_singular_value"] for line in report["lines"])
        raise EmImportError(
            f"mux amplitudes are not passive: max singular value {worst:.6g} exceeds 1; "
            "check the mode-monitor normalization"
        )
    return model


def import_mux(
    cfg: AcceleratorConfig,
    monitor_dir: str | Path,
    out_path: str | Path | None = None,
    *,
    backend: str = "tidy3d",
    note: str | None = None,
    column_tolerance: float = 1e-2,
) -> MuxImportResult:
    """Build the mux S-matrix from extracted monitor archives and save it."""
    drop, bus = load_mux_monitors(monitor_dir, cfg)
    model = assemble_mux(
        cfg,
        drop,
        backend=backend,
        note=note,
        bus_transfers=bus,
        column_tolerance=column_tolerance,
    )
    path = Path(out_path) if out_path is not None else cfg.path("mux_npz")
    model.save(path)
    return MuxImportResult(model=model, path=path, report=smodels.mux_physics_report(model))


def import_mux_from_simulation_data(
    cfg: AcceleratorConfig,
    drop_data: Sequence[Any],
    out_path: str | Path | None = None,
    *,
    bus_data: Sequence[Any] | None = None,
    work_dir: str | Path | None = None,
    backend: str = "tidy3d",
    note: str | None = None,
    column_tolerance: float = 1e-2,
) -> MuxImportResult:
    """Extract solved Tidy3D mux data and build ``mux_smatrix.npz`` in one call."""
    work = (
        Path(work_dir)
        if work_dir is not None
        else Path(cfg.artifacts_dir) / "tidy3d_mux_results"
    )
    extracted = extract_mux_results(cfg, drop_data, work, bus_data=bus_data)
    return import_mux(
        cfg,
        extracted.monitors_dir,
        out_path,
        backend=backend,
        note=note,
        column_tolerance=column_tolerance,
    )


# -- extraction from Tidy3D SimulationData ------------------------------------


def extract_monitor_amplitudes(
    sim_data: Any, cfg: AcceleratorConfig, *, direction: str = "+"
) -> np.ndarray:
    """Return one verify run's ``(K, N)`` output amplitudes from its Tidy3D data.

    ``sim_data`` is the :class:`tidy3d.SimulationData` of one ``tidy3d_verify_in<i>``
    simulation. The ``out_0..out_{N-1}`` mode monitors carry the transmission into each
    output; the forward direction is ``"+"`` for the output monitors, which sit inside the
    guide rather than on a facet -- the strip ends in cladding about 1.2 um short of the PML,
    so nothing in the volume meets air.
    """
    amplitudes = np.zeros((cfg.K, cfg.N), dtype=complex)
    for out_index in range(cfg.N):
        name = f"out_{out_index}"
        try:
            monitor_data = sim_data[name]
        except Exception as exc:
            available = [
                monitor.name
                for monitor in getattr(
                    getattr(sim_data, "simulation", None), "monitors", ()
                )
                or ()
            ]
            raise EmImportError(
                f"verify data has no monitor {name!r} (available: {available})"
            ) from exc

        amps = monitor_data.amps
        if "direction" in amps.dims:
            directions = [str(value) for value in amps.coords["direction"].values]
            if direction not in directions:
                raise EmImportError(
                    f"monitor {name!r} has directions {directions}, expected {direction!r}"
                )
            amps = amps.sel(direction=direction)
        if "mode_index" in amps.dims:
            modes = [int(value) for value in amps.coords["mode_index"].values]
            if 0 not in modes:
                raise EmImportError(f"monitor {name!r} has no fundamental mode")
            amps = amps.sel(mode_index=0)
        if set(amps.dims) != {"f"}:
            raise EmImportError(
                f"monitor {name!r} amplitudes have dimensions {tuple(amps.dims)}, "
                "expected (f,) after selecting direction and mode 0"
            )

        freqs = np.asarray(amps.coords["f"].values, dtype=float)
        values = np.asarray(amps.values, dtype=complex)
        if freqs.shape != (cfg.K,):
            raise EmImportError(
                f"monitor {name!r} has {freqs.size} frequencies, expected {cfg.K}"
            )
        for line, target in enumerate(cfg.freqs_hz):
            nearest = int(np.argmin(np.abs(freqs - target)))
            if abs(float(freqs[nearest]) - float(target)) > FREQ_TOLERANCE_HZ:
                raise EmImportError(f"monitor {name!r} is for a different comb grid")
            amplitudes[line, out_index] = values[nearest]
    return amplitudes


def _select_plane(data: Any, *, z: float, frequency: float | None = None) -> np.ndarray:
    """Select one z plane (and frequency, if present) and return real values as (x, y)."""
    if "z" in data.dims:
        data = data.sel(z=z, method="nearest")
    if frequency is not None and "f" in data.dims:
        data = data.sel(f=frequency, method="nearest")
    if set(data.dims) != {"x", "y"}:
        raise EmImportError(
            f"density component has dimensions {tuple(data.dims)}, expected (x, y); "
            "pass a regular x-y-z permittivity grid"
        )
    data = data.transpose("x", "y")
    return np.real(np.asarray(data.values, dtype=complex))


def _resolve_simulation(design_data: Any) -> Any:
    """Find the structures in a SimulationData, InverseDesignResult or Simulation."""
    candidate = getattr(design_data, "sim_last", design_data)
    if isinstance(candidate, dict):
        if len(candidate) != 1:
            raise EmImportError(
                "design result contains several simulations; pass one design or a density array"
            )
        candidate = next(iter(candidate.values()))
    simulation = getattr(candidate, "simulation", candidate)
    if not hasattr(simulation, "structures"):
        raise EmImportError(
            "design data does not expose a Tidy3D Simulation; pass a density array instead"
        )
    return simulation


def _design_eps_bounds(design_data: Any) -> tuple[float, float] | None:
    """Read ``eps_bounds`` from an inverse-design result, if it carries them."""
    for holder in (design_data, getattr(design_data, "design", None)):
        if holder is None:
            continue
        bounds = getattr(holder, "eps_bounds", None)
        if bounds is None:
            region = getattr(holder, "design_region", None)
            bounds = getattr(region, "eps_bounds", None)
        if bounds is not None:
            return tuple(float(value) for value in bounds)
    return None


def _medium_permittivity(
    medium: Any, component: str, *, z: float, frequency: float
) -> np.ndarray:
    """Return one medium component's real permittivity as an (x, y) grid."""
    import tidy3d as td

    if isinstance(medium, td.CustomMedium):
        permittivity = getattr(medium, "permittivity", None)
        if permittivity is not None:
            if not hasattr(permittivity, "sel"):
                raise EmImportError(
                    "the optimised permittivity is not a regular grid; pass the density array"
                )
            return _select_plane(permittivity, z=z)
        dataset = getattr(medium, "eps_dataset", None)
        if dataset is None:
            raise EmImportError("the optimised CustomMedium has no permittivity data")
        return _select_plane(dataset.eps_xx, z=z, frequency=frequency)

    if isinstance(medium, td.CustomAnisotropicMedium):
        part = getattr(medium, component, None)
        if not isinstance(part, td.CustomMedium):
            raise EmImportError(
                f"anisotropic component {component!r} has no spatial permittivity; "
                "pass the density array"
            )
        return _medium_permittivity(part, component, z=z, frequency=frequency)

    raise EmImportError("the optimised structure is not a CustomMedium")


def extract_density(
    design_data: Any,
    cfg: AcceleratorConfig,
    *,
    structure_name: str | None = None,
    eps_bounds: tuple[float, float] | None = None,
    component: str = "xx",
    z: float = 0.0,
) -> np.ndarray:
    """Recover the optimised density from a Tidy3D design result.

    ``design_data`` may be an explicit density array, a ``SimulationData``, a
    ``Simulation`` or an ``InverseDesignResult`` (use ``sim_last``). The design structure
    may carry a ``CustomMedium`` or a ``CustomAnisotropicMedium``; the selected
    ``component`` is mapped back to ``[0, 1]``. Bounds come from ``eps_bounds``, then the
    result's ``design_region.eps_bounds``, then the SiO2/SiN values.
    """
    if isinstance(design_data, np.ndarray):
        return validate_density(cfg, design_data, source="density array")

    import tidy3d as td

    simulation = _resolve_simulation(design_data)
    structures = list(getattr(simulation, "structures", ()) or ())
    candidates = [
        structure
        for structure in structures
        if isinstance(
            getattr(structure, "medium", None),
            (td.CustomMedium, td.CustomAnisotropicMedium),
        )
    ]
    if structure_name is not None:
        candidates = [s for s in candidates if s.name == structure_name]
        if not candidates:
            raise EmImportError(
                "design data has no CustomMedium or CustomAnisotropicMedium structure "
                f"named {structure_name!r}"
            )
    elif len(candidates) > 1:
        names = [structure.name for structure in candidates]
        raise EmImportError(
            f"design data has several custom-medium structures {names}; pass structure_name"
        )
    if not candidates:
        raise EmImportError(
            "design data has no custom-medium structure carrying the optimised density; "
            "pass the density array instead"
        )
    structure = candidates[0]
    values = _medium_permittivity(
        structure.medium,
        component,
        z=z,
        frequency=float(np.mean(cfg.freqs_hz)),
    )

    bounds = eps_bounds
    if bounds is None:
        bounds = _design_eps_bounds(design_data)
    if bounds is None:
        bounds = (cfg.n_sio2**2, cfg.n_sin**2)
    try:
        low, high = (float(value) for value in bounds)
    except (TypeError, ValueError) as exc:
        raise EmImportError("eps_bounds must be a (min, max) pair") from exc
    if high <= low:
        raise EmImportError("eps_bounds max must be greater than min")

    density = (values - low) / (high - low)
    if float(np.min(density)) < -0.05 or float(np.max(density)) > 1.05:
        raise EmImportError(
            "permittivity lies outside the supplied eps_bounds; pass the design region's "
            "eps_bounds or the density array"
        )
    return validate_density(
        cfg,
        np.clip(density, 0.0, 1.0),
        source=f"density from structure {structure.name!r}",
    )


@dataclass
class ExtractedEm:
    """Paths of the density and monitor archives written from SimulationData."""

    density_path: Path
    monitors_dir: Path


def extract_em_results(
    cfg: AcceleratorConfig,
    verify_data: Sequence[Any],
    design_data: Any,
    out_dir: str | Path,
    *,
    structure_name: str | None = None,
    eps_bounds: tuple[float, float] | None = None,
    component: str = "xx",
    direction: str = "+",
) -> ExtractedEm:
    """Write the importer's density and monitor archives from solved Tidy3D data.

    ``verify_data`` holds one :class:`tidy3d.SimulationData` per input port, in input order;
    ``design_data`` is the inverse-design result whose ``CustomMedium`` carries the optimised
    mask. The files are placed under ``out_dir`` in the format :func:`import_core` reads.
    """
    verify_data = list(verify_data)
    if len(verify_data) != cfg.N:
        raise EmImportError(
            f"expected {cfg.N} verify simulations (one per input), got {len(verify_data)}"
        )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    density = extract_density(
        design_data,
        cfg,
        structure_name=structure_name,
        eps_bounds=eps_bounds,
        component=component,
    )
    density_path = out / "optimized_density.npz"
    np.savez(density_path, density=density)

    monitors_dir = out / "monitors"
    monitors_dir.mkdir(exist_ok=True)
    for index, sim_data in enumerate(verify_data):
        amplitudes = extract_monitor_amplitudes(sim_data, cfg, direction=direction)
        np.savez(
            monitors_dir / f"verify_in{index}.npz",
            amplitudes=amplitudes,
            freqs_hz=cfg.freqs_hz,
        )
    return ExtractedEm(density_path=density_path, monitors_dir=monitors_dir)


def import_from_simulation_data(
    cfg: AcceleratorConfig,
    verify_data: Sequence[Any],
    design_data: Any,
    out_path: str | Path | None = None,
    *,
    work_dir: str | Path | None = None,
    structure_name: str | None = None,
    eps_bounds: tuple[float, float] | None = None,
    component: str = "xx",
    direction: str = "+",
) -> EmImportResult:
    """Extract solved Tidy3D data and build the core in one call."""
    work = (
        Path(work_dir)
        if work_dir is not None
        else Path(cfg.artifacts_dir) / "tidy3d_results"
    )
    extracted = extract_em_results(
        cfg,
        verify_data,
        design_data,
        work,
        structure_name=structure_name,
        eps_bounds=eps_bounds,
        component=component,
        direction=direction,
    )
    return import_core(cfg, extracted.density_path, extracted.monitors_dir, out_path)
