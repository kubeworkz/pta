"""Build and optionally run the 31-lane Meep forward-verification simulation.

The geometry comes from the existing 31-lane GDS through
``artifacts/meep_31lane/meep_31lane_geometry.json`` written by
``scripts/prepare_meep_31lane.py``. This script does not import gdstk.

The default mode is a dry run: it builds one Meep ``Simulation`` object and prints its
configuration without calling ``init_sim()`` or running a solve. Pass ``--run`` to solve
one input (``--input``) or all 31 inputs (``--all-inputs``). Each input is one broadband
source at 1545-1555 nm with exact single-frequency mode monitors at the three comb lines.
The incident amplitude is measured and divided out so the saved monitor archives match
the format read by ``pta import-em --monitors``.

Example in WSL:
    MAMBA_ROOT_PREFIX=$HOME/.mamba micromamba run -n meep \
        python scripts/verify_meep_31lane.py --resolution 10
    MAMBA_ROOT_PREFIX=$HOME/.mamba micromamba run -n meep \
        python scripts/verify_meep_31lane.py --resolution 10 --input 0 --run
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

try:
    import meep as mp
except ImportError as exc:  # pragma: no cover - depends on the host
    raise SystemExit(
        "meep is not importable. Run this in WSL/Linux with the meep environment."
    ) from exc

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GEOMETRY = ROOT / "artifacts" / "meep_31lane" / "meep_31lane_geometry.json"
DEFAULT_SETUP = ROOT / "artifacts" / "meep_31lane" / "meep_31lane_setup.json"
DEFAULT_OUT = ROOT / "artifacts" / "meep_31lane" / "monitors"


def load_setup(geometry_path: Path, setup_path: Path) -> dict:
    geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
    setup = json.loads(setup_path.read_text(encoding="utf-8"))
    setup["geometry"] = geometry
    return setup


def _prism(points: list[list[float]], *, material, height: float, center_z: float):
    vertices = [mp.Vector3(float(x), float(y), 0.0) for x, y in points]
    return mp.Prism(
        vertices=vertices,
        height=height,
        axis=mp.Vector3(0.0, 0.0, 1.0),
        center=mp.Vector3(0.0, 0.0, center_z),
        material=material,
    )


def build_simulation(setup: dict, input_index: int, resolution: float, monitor_width: float):
    cfg = setup["simulation"]
    stack = setup["stack"]
    wavelengths = [float(value) for value in cfg["wavelengths_um"]]
    freqs_meep = [1.0 / value for value in wavelengths]
    freq0 = float(np.mean(freqs_meep))
    x_source, y_input, _ = setup["forward_tasks"][input_index]["source_center_um"]
    port_ys = [float(value) for value in cfg["port_y_um"]]
    cell = [float(value) for value in cfg["cell_um"]]

    sio2 = mp.Medium(index=stack["n_sio2"])
    sin = mp.Medium(index=stack["n_sin"])
    tfln = mp.Medium(
        epsilon_diag=mp.Vector3(
            stack["n_tfln_o"] ** 2,
            stack["n_tfln_o"] ** 2,
            stack["n_tfln_e"] ** 2,
        ),
        epsilon_offdiag=mp.Vector3(0, 0, 0),
    )

    geometry = []
    for points in setup["geometry"]["sin_core_polygons"]:
        geometry.append(
            _prism(points, material=sin, height=stack["t_sin_um"], center_z=0.0)
        )
    slab_center_z = stack["t_sin_um"] / 2.0 + stack["t_sio2_gap_um"] + stack["t_tfln_um"] / 2.0
    for points in setup["geometry"]["tfln_slab_polygons"]:
        geometry.append(
            _prism(
                points,
                material=tfln,
                height=stack["t_tfln_um"],
                center_z=slab_center_z,
            )
        )

    source = mp.EigenModeSource(
        src=mp.GaussianSource(frequency=freq0, fwidth=cfg["source_fwidth_fraction"] * freq0),
        center=mp.Vector3(float(x_source), float(y_input), 0.0),
        size=mp.Vector3(0.0, cfg["source_width_um"], cfg["monitor_height_um"]),
        direction=mp.X,
        eig_band=1,
        eig_match_freq=True,
    )

    sim = mp.Simulation(
        cell_size=mp.Vector3(*cell),
        geometry=geometry,
        sources=[source],
        default_material=sio2,
        boundary_layers=[mp.PML(cfg["pml_um"])],
        resolution=resolution,
        dimensions=3,
        force_complex_fields=False,
    )

    monitors = []
    for line, freq in enumerate(freqs_meep):
        in_monitor = sim.add_mode_monitor(
            freq,
            0,
            1,
            mp.ModeRegion(
                center=mp.Vector3(float(cfg["input_monitor_x_um"]), float(y_input), 0.0),
                size=mp.Vector3(0.0, monitor_width, cfg["monitor_height_um"]),
            ),
            yee_grid=False,
        )
        monitors.append((f"in_line{line}", in_monitor))
        for out, y_out in enumerate(port_ys):
            out_monitor = sim.add_mode_monitor(
                freq,
                0,
                1,
                mp.ModeRegion(
                    center=mp.Vector3(float(cfg["output_monitor_x_um"]), y_out, 0.0),
                    size=mp.Vector3(0.0, monitor_width, cfg["monitor_height_um"]),
                ),
                yee_grid=False,
            )
            monitors.append((f"out_{out}_line{line}", out_monitor))
    return sim, monitors


def measure_input(setup: dict, input_index: int, resolution: float, monitor_width: float, periods: float):
    cfg = setup["simulation"]
    freqs_hz = [float(value) for value in cfg["freqs_hz"]]
    wavelengths = [float(value) for value in cfg["wavelengths_um"]]
    freq0 = float(np.mean([1.0 / value for value in wavelengths]))
    sim, monitors = build_simulation(setup, input_index, resolution, monitor_width)
    sim.init_sim()
    started = time.time()
    sim.run(until=periods / freq0)
    elapsed = time.time() - started
    values = {}
    for label, monitor in monitors:
        alpha = np.asarray(sim.get_eigenmode_coefficients(monitor, [1]).alpha)
        values[label] = complex(alpha[0, 0, 0])

    n = len(cfg["port_y_um"])
    amplitudes = np.zeros((len(freqs_hz), n), dtype=complex)
    for line in range(len(freqs_hz)):
        incident = values[f"in_line{line}"]
        if abs(incident) == 0.0:
            raise RuntimeError(f"input monitor is zero for line {line}")
        for out in range(n):
            amplitudes[line, out] = values[f"out_{out}_line{line}"] / incident
    return amplitudes, freqs_hz, elapsed


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, default=DEFAULT_GEOMETRY)
    parser.add_argument("--setup", type=Path, default=DEFAULT_SETUP)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--input", type=int, default=0)
    parser.add_argument("--all-inputs", action="store_true")
    parser.add_argument("--resolution", type=float, default=10.0, help="pixels per um")
    parser.add_argument("--monitor-width", type=float, default=2.0, help="y-width in um")
    parser.add_argument("--periods", type=float, default=500.0)
    parser.add_argument("--run", action="store_true", help="run the solve; default is dry-run")
    args = parser.parse_args(argv)

    setup = load_setup(args.geometry, args.setup)
    cell = [float(value) for value in setup["simulation"]["cell_um"]]
    n_inputs = len(setup["forward_tasks"])

    if args.all_inputs:
        inputs = list(range(n_inputs))
    else:
        inputs = [args.input]
    for index in inputs:
        if not 0 <= index < n_inputs:
            raise SystemExit(f"--input {index} is outside 0..{n_inputs - 1}")

    if not args.run:
        for index in inputs:
            sim, monitors = build_simulation(
                setup, index, args.resolution, args.monitor_width
            )
            cells = round(cell[0] * args.resolution) * round(cell[1] * args.resolution) * round(cell[2] * args.resolution)
            print(
                f"dry-run: input {index} | cell {cell} um | resolution {args.resolution:g} px/um "
                f"| ~{cells} cells | geometry {len(sim.geometry)} objects "
                f"| monitors {len(monitors)} | sources {len(sim.sources)} | no solve run",
                flush=True,
            )
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    for index in inputs:
        amplitudes, freqs_hz, elapsed = measure_input(
            setup,
            index,
            args.resolution,
            args.monitor_width,
            args.periods,
        )
        path = args.out / f"verify_in{index}.npz"
        np.savez(path, amplitudes=amplitudes, freqs_hz=np.asarray(freqs_hz, dtype=float))
        print(
            f"verify_in{index}: saved {path} | shape {amplitudes.shape} | {elapsed:.1f} s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
