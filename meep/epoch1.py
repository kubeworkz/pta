"""One epoch of the two-line design in Meep: same geometry, same four port measurements.

This is a port of `notebooks/inverse_design_multi_two_line.ipynb` for one forward pass of one
epoch, i.e. the four tasks (`line0_in0`, `line0_in1`, `line1_in0`, `line1_in1`), each with its own
mode source at 1550 or 1555 nm and mode monitors on both outputs. It reuses the notebook's
constants verbatim and reads the density from the run's checkpoint. The tidy3d epoch-1 overlaps
are 0.3003 / 0.2689 / 0.2713 / 0.3458; this file at 100 nm reads 0.3288 / 0.3214 / 0.2997 / 0.3958,
i.e. +9.5 / +19.5 / +10.5 / +14.5%. The cause is the port window, not the design map and not the
grid: the measurements are at the end of this docstring and meep/solid_probe.py reproduces them.

Meep has no Windows build, but it runs in the WSL Ubuntu already on this machine, without root:

    curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest -o mm.tar.bz2
    tar -xjf mm.tar.bz2 bin/micromamba && install -m 755 bin/micromamba ~/.local/bin/
    export MAMBA_ROOT_PREFIX=~/.mamba
    micromamba create -y -n meep -c conda-forge pymeep numpy scipy
    cd /path/to/pta                      # the repository root; the paths below are relative to it
    micromamba run -n meep python meep/epoch1.py --resolution 10

That installs pymeep 1.35.1, a serial (`nompi`) build: one core, ~25 M cell-updates/s here.
Measured on this laptop at 500 periods per task: 100 nm grid (60x60 weights) 222-373 s per solve,
212 MB, so about an hour per epoch's twelve solves; 71 nm grid (84x84) 1155 s, 335 MB. tidy3d's own
grid is `GridSpec.auto(min_steps_per_wvl=10, wavelength=1.55)`, i.e. 1.55/(10*2.211) = 70 nm, so the
71 nm row is the finest comparison that means anything here and --fine (40 nm) buys nothing.

Meep measures frequency in 1/um and time in um/c, so this file converts: the notebook's 1550 nm
becomes f = 1/1.55 and its `run_time=500/f` becomes 500*lambda in Meep time units.

Where the 10-20% goes, measured rather than guessed:

* The design map is not the cause. --solid fills the region solid (density 1) and reads no
  checkpoint: the norm then matches STRAIGHT_NORM to 0.5% and the strong port to 1.6%, while the
  split reads 0.3792 at 1550 nm and 0.3803 at 1555 nm against tidy3d's 0.3453 / 0.3467.
* Resolution is not the cause. All four tasks at 71 nm (meep/res14_*.json, 6 MPI ranks) read
  0.3224 / 0.3250 / 0.2922 / 0.4031 against tidy3d's 0.3003 / 0.2689 / 0.2713 / 0.3458, i.e.
  +7.4 / +20.9 / +7.7 / +16.6%: 13.2% in sum against 13.4% at 100 nm. The per-task gaps move both
  ways (-2.8 to +2.1 points), so the grid redistributes this error without removing it.
* The port window is. On the solid slab only 91% of the flux through lane 0's 2 um window and 38%
  of lane 1's is the detected mode, and widening the window 2.0 -> 3.0 um grows the strong lane
  +11.3% against the weak lane's +1.4%: the split is window-limited, unevenly per lane. The energy
  budget itself is sound (the output plane carries 1.024x the incident power, 77.5% of it inside
  the two lane windows), so the anisotropic slab through Meep's PML is not at fault.
* No single width reconciles the two solvers. --monitor-width 3.0 puts the filled-solid split on
  tidy3d's 0.3453 but moves the epoch-1 line0_in0 overlap from 0.3288 (+9.5%) to 0.3653 (+21.6%).

So this file is a self-consistent forward model, and a way to run a separate local trajectory; it
is not an oracle for tidy3d's overlaps, and its objective values do not belong on the tidy3d axes.
meep/solid_probe.py is the calibration that settled this, and --solid, --input-monitor and
--monitor-width exist to run it.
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
        "meep is not importable. It has no Windows build; run this on Linux, macOS or WSL, or "
        "install it with `conda create -n meep -c conda-forge pymeep`."
    ) from exc

# ---------------------------------------------------------------------------------------------
# constants, copied from the notebook so this file stands alone
# ---------------------------------------------------------------------------------------------
T_SIN, T_GAP, T_TFLN, WG_WIDTH = 0.300, 0.050, 0.300, 0.800          # um
N_SIO2, N_SIN = 1.444, 1.980
N_TFLN_O, N_TFLN_E = 2.211, 2.138
STUB_LEN, PORT_PAD = 1.5, 0.4
PORT_PITCH = 2.0
DESIGN_LX, DESIGN_LY = 6.0, 6.0
PIXEL = 0.040
FILTER_RADIUS = 0.140
WAVELENGTHS_UM = (1.550, 1.555)
K, N = len(WAVELENGTHS_UM), 2
TASKS = [(line, index) for line in range(K) for index in range(N)]

C0 = 2.99792458e14                                                   # um/s
FREQS = C0 / np.array(WAVELENGTHS_UM)                                # Hz, for timing printouts
# Meep measures frequency in 1/um and time in um/c, so one optical period is 1/f_meep = lambda
FREQS_MEEP = 1.0 / np.array(WAVELENGTHS_UM)                          # 1/um
CELL = (DESIGN_LX + 2 * STUB_LEN + 3.0, DESIGN_LY + 8.0, 2.8)        # 12 x 14 x 2.8 um
PERIODS = 500.0                                                      # the notebook's run_time
RUN_TIME = PERIODS / FREQS.max()                                     # s, for the record


def port_y(index: int) -> float:
    return (index - (N - 1) / 2) * PORT_PITCH


# ---------------------------------------------------------------------------------------------
# the same filter/projection and targets the notebook uses, so the port grades the same map
# ---------------------------------------------------------------------------------------------
def conic_filter(density: np.ndarray, radius_px: float) -> np.ndarray:
    """Conic (radius) low-pass, the shape tidy3d's FilterProject uses."""
    n = int(np.ceil(radius_px))
    y, x = np.mgrid[-n : n + 1, -n : n + 1]
    r = np.hypot(x, y)
    kernel = np.clip(1.0 - r / radius_px, 0.0, None)
    kernel /= kernel.sum()
    pad = ((n, n), (n, n))
    padded = np.pad(density, pad, mode="edge")
    out = np.zeros_like(density)
    for dx in range(-n, n + 1):
        for dy in range(-n, n + 1):
            w = kernel[dy + n, dx + n]
            if w:
                out += w * padded[n + dy : n + dy + density.shape[0],
                                  n + dx : n + dx + density.shape[1]]
    return out


def project(density: np.ndarray, beta: float, eta: float = 0.5) -> np.ndarray:
    """tanh projection onto near-binary, the second half of FilterProject."""
    num = np.tanh(beta * eta) + np.tanh(beta * (density - eta))
    den = np.tanh(beta * eta) + np.tanh(beta * (1.0 - eta))
    return num / den


def seeded_density() -> np.ndarray:
    """`density0` from the notebook: half-full core with 0.4 um landings on every port."""
    columns = int(round(DESIGN_LX / PIXEL))
    rows = int(round(DESIGN_LY / PIXEL))
    density = np.full((columns, rows), 0.5)
    pad = max(int(round(PORT_PAD / PIXEL)), 1)
    half_width = max(int(round(0.5 * WG_WIDTH / PIXEL)), 1)
    for index in range(N):
        row = int(round((port_y(index) + DESIGN_LY / 2) / PIXEL))
        low, high = max(row - half_width, 0), min(row + half_width, rows)
        density[:pad, low:high] = 1.0
        density[columns - pad :, low:high] = 1.0
    return density


def targets() -> np.ndarray:
    """The 0101 targets: one physically realizable matrix shared by every comb line.

    This used to be two independent random matrices (seed 7, uniform +-0.5, one flipped
    element), which differ by ``||W1 - W0|| / ||W0|| = 1.41`` while a passive core's own
    line-to-line dispersion over the 5 nm comb is ``0.23``. No structure can realize both, so
    the objective graded the core against a matrix it could never reach and the achievable
    overlap was the 0.60-0.85 compromise. One Hadamard matrix (peak element 0.5, the chain's
    own "uniform +-0.5 with one flipped element" made exact) is realizable at both lines; the
    per-line ``phi_ref`` phase is a global phase that the LO lock absorbs, so it does not
    change the overlap.
    """
    n = N
    # Sylvester Hadamard: entry (i, j) is (-1)^popcount(i & j), i.e. the full-rank matrix.
    # The (i + j) parity version is rank 1 (its rows are negatives of each other), which is
    # not a usable weight matrix: both output lanes would compute the same number.
    rows = np.arange(n)[:, None] & np.arange(n)[None, :]
    parity = np.array([[bin(int(v)).count("1") % 2 for v in row] for row in rows], dtype=float)
    base = 0.5 * (1.0 - 2.0 * parity)          # n=2: [[0.5, 0.5], [0.5, -0.5]]
    weights = np.broadcast_to(base, (K, n, n)).copy()
    phi_ref = np.linspace(0.0, 0.35, K)          # 2 lines: [0.0, 0.35]; 3 adds 0.175
    return weights * np.exp(1j * phi_ref)[:, None, None]


def overlap(target: np.ndarray, measured: np.ndarray) -> float:
    inner = np.sum(np.conj(target) * measured)
    return float(abs(inner) ** 2 / (np.sum(abs(target) ** 2) * np.sum(abs(measured) ** 2)))


# ---------------------------------------------------------------------------------------------
# the simulation
# ---------------------------------------------------------------------------------------------
def grid_shape(resolution: float) -> tuple[int, int, int]:
    """Design-grid cell counts at `resolution`.

    Meep's MaterialGrid wants one weight per Yee cell, so the grid is chosen from the resolution
    rather than the other way round: this keeps nx, ny and nz exact integers at any resolution.
    """
    nx = max(1, int(round(DESIGN_LX * resolution)))
    ny = max(1, int(round(DESIGN_LY * resolution)))
    nz = max(1, int(round(T_SIN * resolution)))
    return nx, ny, nz


def resample(projected: np.ndarray, resolution: float) -> np.ndarray:
    """The 150 x 150 pixel map resampled onto the simulation grid, tiled through the slab."""
    nx, ny, nz = grid_shape(resolution)
    x = np.linspace(0.0, 1.0, projected.shape[0])
    y = np.linspace(0.0, 1.0, projected.shape[1])
    xi = np.linspace(0.0, 1.0, nx)
    yi = np.linspace(0.0, 1.0, ny)
    mid = np.array([np.interp(xi, x, projected[:, j]) for j in range(projected.shape[1])]).T
    out = np.array([np.interp(yi, y, mid[i, :]) for i in range(nx)])
    return np.repeat(out[:, :, None], nz, axis=2)


def _overlap_1d(n_dense: int, n_coarse: int, extent: float) -> np.ndarray:
    """Area overlap of dense mask pixels with the solve-grid cells.

    `polygons._contours_to_um` maps dense pixel i to [i - 0.5, i + 0.5] * dx, so the
    dense cells are shifted by half a dense pixel. The solve-grid cells cover the
    symmetric design box uniformly.
    """
    dx = extent / n_dense
    dense_edges = -extent / 2.0 + (np.arange(n_dense + 1) - 0.5) * dx
    coarse_edges = np.linspace(-extent / 2.0, extent / 2.0, n_coarse + 1)
    matrix = np.zeros((n_coarse, n_dense))
    for i in range(n_coarse):
        lo, hi = coarse_edges[i], coarse_edges[i + 1]
        overlap = np.maximum(
            0.0,
            np.minimum(dense_edges[1:], hi) - np.maximum(dense_edges[:-1], lo),
        )
        matrix[i] = overlap / (hi - lo)
    return matrix


def resample_area(projected: np.ndarray, resolution: float) -> np.ndarray:
    """Area-average a dense map onto the simulation grid, tiled through the slab.

    This matches the area-fraction weights of the built binary mask on the solve grid,
    unlike the point-interpolation ``resample`` path.
    """
    nx, ny, nz = grid_shape(resolution)
    rows, cols = projected.shape
    wx = _overlap_1d(rows, nx, DESIGN_LX)
    wy = _overlap_1d(cols, ny, DESIGN_LY)
    out = wx @ projected @ wy.T
    return np.repeat(out[:, :, None], nz, axis=2)


def cleaned_mask(density: np.ndarray) -> np.ndarray:
    """Apply the same Gaussian/opening/closing filter as `pta.polygons.clean_density`."""
    from scipy.ndimage import binary_closing, binary_opening, gaussian_filter

    pad = 4
    padded = np.pad(np.asarray(density, dtype=float), pad, mode="constant", constant_values=0.0)
    smoothed = gaussian_filter(padded, sigma=1.2, mode="constant")
    mask = smoothed >= 0.5
    radius_px = max(1, int(np.ceil(0.5 * 0.14 / PIXEL)))
    y, x = np.ogrid[-radius_px:radius_px + 1, -radius_px:radius_px + 1]
    disk = (x * x + y * y) <= radius_px * radius_px
    mask = binary_opening(mask, structure=disk)
    mask = binary_closing(mask, structure=disk)
    return mask[pad:-pad, pad:-pad]


def repaired_mask(projected: np.ndarray) -> np.ndarray:
    """Cleaned binary mask with an optional dense GDS repair delta applied."""
    import os

    mask = cleaned_mask(projected)
    path = os.environ.get("PTA_REPAIR_DELTA")
    if path:
        with np.load(path) as delta:
            mask = (mask | np.asarray(delta["add"], dtype=bool)) & ~np.asarray(
                delta["remove"], dtype=bool
            )
    return mask


def resample_built_mask(projected: np.ndarray, resolution: float) -> np.ndarray:
    """Area-average the cleaned/repaired binary mask onto the solve grid."""
    import os

    if os.environ.get("PTA_REPAIRED_MASK") == "1":
        from repaired_geometry import repaired_weights

        return repaired_weights(projected, resolution)
    out = resample_area(repaired_mask(projected).astype(float), resolution)
    path = os.environ.get("PTA_WEIGHT_BIAS")
    if path:
        with np.load(path) as bias_data:
            bias = np.asarray(bias_data["bias"], dtype=float)
        out = np.clip(out + bias[:, :, None], 0.0, 1.0)
    return out


def build_simulation(
    line: int,
    input_index: int,
    weights: np.ndarray,
    resolution: float,
    input_monitor: bool = False,
    monitor_width: float = 2.0,
):
    """One comb line, one input: the notebook's `design_simulation` plus the density grid."""
    freq = float(FREQS_MEEP[line])
    stub_center = (DESIGN_LX + STUB_LEN) / 2.0

    sio2 = mp.Medium(index=N_SIO2)
    sin = mp.Medium(index=N_SIN)
    tfln = mp.Medium(
        epsilon_diag=mp.Vector3(N_TFLN_O**2, N_TFLN_O**2, N_TFLN_E**2),
        epsilon_offdiag=mp.Vector3(0, 0, 0),
    )

    geometry = []
    for index in range(N):
        for sign in (-1.0, 1.0):
            geometry.append(
                mp.Block(
                    center=mp.Vector3(sign * stub_center, port_y(index), 0.0),
                    size=mp.Vector3(STUB_LEN, WG_WIDTH, T_SIN),
                    material=sin,
                )
            )
    geometry.append(
        mp.Block(
            center=mp.Vector3(0.0, 0.0, T_SIN / 2 + T_GAP + T_TFLN / 2),
            size=mp.Vector3(DESIGN_LX + 6.0, DESIGN_LY + 6.0, T_TFLN),
            material=tfln,
        )
    )

    # the design region: eps_bounds (N_SIO2^2, N_SIN^2) on the 150 x 150 pixel grid, sampled at
    # the simulation resolution, so the weights are interpolated the way U_MEAN expects
    nx, ny, nz = weights.shape
    design_size = mp.Vector3(nx / resolution, ny / resolution, nz / resolution)
    design = mp.MaterialGrid(
        # grid_size here is in design pixels (weights.size must equal its product), while the
        # Block below carries the physical size
        grid_size=mp.Vector3(float(nx), float(ny), float(nz)),
        medium1=mp.Medium(epsilon=N_SIO2**2),
        medium2=mp.Medium(epsilon=N_SIN**2),
        weights=weights,
        grid_type="U_MEAN",                     # pymeep 1.35 takes the name, not an enum
        # Subpixel averaging is off on purpose. MaterialGrid averaging is degenerate where the
        # projected density is flat, which makes eps a discontinuous function of the weights and
        # the density-side gradient unusable instead of merely inaccurate: at line0_in0 a 1e-9
        # weight change moved eps by 2.3e-2 across 2775 cells, and no density step between 3e-3
        # and 3e-4 agreed with the chain rule. With it off the eps map is linear in the weights
        # and the direction check matches to 4% (meep/grad_check.py). The cost is a different
        # discretisation: the base objective at 6 px/um moves 0.48395 -> 0.49830, so records
        # made before this line used averaging on and are not comparable with these.
        do_averaging=False,
    )
    geometry.append(
        mp.Block(
            center=mp.Vector3(0.0, 0.0, 0.0),
            size=design_size,
            material=design,
        )
    )

    sources = [
        mp.EigenModeSource(
            src=mp.GaussianSource(frequency=freq, fwidth=0.15 * freq),
            center=mp.Vector3(-DESIGN_LX / 2 - 1.0, port_y(input_index), 0.0),
            size=mp.Vector3(0.0, 2.5, T_SIN + 1.5),
            direction=mp.X,
            eig_band=1,
            eig_match_freq=True,
        )
    ]

    sim = mp.Simulation(
        cell_size=mp.Vector3(*CELL),
        geometry=geometry,
        sources=sources,
        default_material=sio2,
        boundary_layers=[mp.PML(0.6)],
        resolution=resolution,
        dimensions=3,
        force_complex_fields=False,
    )
    monitors = []
    if input_monitor:
        # incident (and, in the other direction column, reflected) amplitude on the input
        # stub, 0.3 um past the source. The decomposition separates the two directions, so
        # the reflected wave does not bias |a_in|, and dividing the port amplitudes by it puts
        # them on the unit-input scale STRAIGHT_AMP was measured on.
        monitors.append(
            sim.add_mode_monitor(
                freq,
                0,
                1,
                mp.ModeRegion(
                    center=mp.Vector3(-DESIGN_LX / 2 - 0.7, port_y(input_index), 0.0),
                    size=mp.Vector3(0.0, monitor_width, T_SIN + 1.5),
                ),
                yee_grid=False,
            )
        )
    for out in range(N):
        monitors.append(
            sim.add_mode_monitor(
                freq,
                0,
                1,
                mp.ModeRegion(
                    center=mp.Vector3(DESIGN_LX / 2 + 1.0, port_y(out), 0.0),
                    size=mp.Vector3(0.0, monitor_width, T_SIN + 1.5),
                ),
                yee_grid=False,
            )
        )
    return sim, monitors


def measure(
    line: int,
    input_index: int,
    weights: np.ndarray,
    resolution: float,
    input_monitor: bool = False,
    monitor_width: float = 2.0,
    periods: float | None = None,
):
    """Run one task and return the two complex output amplitudes (plus the input one).

    `periods` overrides the 500 optical periods this script always runs, so a driver that
    scores a stored map at another per-solve cap reads these same monitors for that length
    instead of keeping a second copy of this loop beside it.
    """
    sim, monitors = build_simulation(
        line, input_index, weights, resolution, input_monitor, monitor_width
    )
    sim.init_sim()
    # Meep time units: 500 optical periods, unless the caller names its own cap.
    sim.run(until=(PERIODS if periods is None else periods) / float(FREQS_MEEP[line]))
    coeffs = []
    for mon in monitors:
        eigmode = sim.get_eigenmode_coefficients(mon, [1])
        alpha = np.asarray(eigmode.alpha)
        # alpha is (band, freq, direction): column 0 is +X, which is the output port's flux
        coeffs.append(complex(alpha[0, 0, 0]))
    if input_monitor:
        return np.array(coeffs[1:]), coeffs[0]
    return np.array(coeffs), None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("two_line_checkpoints_0101/epoch_01.npz"))
    parser.add_argument("--beta", type=float, default=2.16, help="epoch 1 of the 0101 schedule")
    parser.add_argument(
        "--fine",
        action="store_true",
        help="40 nm grid, one weight per pixel (~7 M cells): finer than tidy3d's own 70 nm grid, "
        "and it did not close the gap",
    )
    parser.add_argument("--resolution", type=float, default=None, help="pixels per um")
    parser.add_argument("--only", default=None, help="run a single task, e.g. line0_in0")
    parser.add_argument("--budget", type=float, default=0.5, help="stop after this many seconds")
    parser.add_argument(
        "--monitor-width",
        type=float,
        default=2.0,
        help="y-width of the port monitors in um; 3.0 is the widest that still excludes the "
        "neighbour lane at the 2 um pitch. It moves the filled-solid split onto tidy3d's 0.3453 "
        "but not its epoch-1 overlaps; see the module docstring",
    )
    parser.add_argument(
        "--input-monitor",
        action="store_true",
        help="also measure the incident amplitude in the input stub, so |t| lands on the "
        "unit-input scale STRAIGHT_AMP uses",
    )
    parser.add_argument(
        "--solid",
        action="store_true",
        help="fill the design region solid (density 1) instead of reading a checkpoint: the "
        "straight-through reference the notebook's STRAIGHT_AMP was measured on",
    )
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.resolution:
        resolution = args.resolution
    elif args.fine:
        resolution = 1.0 / PIXEL
    else:
        resolution = 10 * N_SIN / 1.55
    if args.solid:
        # the notebook's reference run: the whole 6 x 6 um patch is SiN, so a unit-amplitude
        # input splits across the two output lanes with no design structure at all
        weights = np.ones(grid_shape(resolution))
    else:
        density = (
            np.load(args.checkpoint)["density"]
            if args.checkpoint.exists()
            else seeded_density()
        )
        projected = project(conic_filter(density, FILTER_RADIUS / PIXEL), beta=args.beta)
        weights = resample(projected, resolution)

    print(f"meep {mp.__version__} | resolution {resolution:.2f} px/um "
          f"(cell {CELL[0]:.1f} x {CELL[1]:.1f} x {CELL[2]:.1f} um, weights {weights.shape})"
          f" | {'solid design region' if args.solid else f'beta {args.beta:.2f}'}"
          f" | monitors {args.monitor_width:.1f} um")
    tgt = targets()
    results, started = {}, time.time()
    tasks = [t for t in TASKS if args.only is None or f"line{t[0]}_in{t[1]}" == args.only]
    for line, index in tasks:
        name = f"line{line}_in{index}"
        t0 = time.time()
        measured, incident = measure(
            line, index, weights, resolution, args.input_monitor, args.monitor_width
        )
        elapsed = time.time() - t0
        results[name] = dict(amplitudes=[abs(c) for c in measured],
                             norm=float(np.linalg.norm(measured)),
                             ratio=float(abs(measured[1]) / abs(measured[0])),
                             overlap=overlap(tgt[line][:, index], measured),
                             seconds=elapsed)
        extra = ""
        if incident is not None:
            results[name]["incident"] = abs(incident)
            results[name]["transmissions"] = [abs(c) / abs(incident) for c in measured]
            extra = (f" | in|a| {abs(incident):.4f} |t| "
                     f"{np.round(results[name]['transmissions'], 4).tolist()}")
        print(f"  {name}: |a| {np.round(np.abs(measured), 4).tolist()} "
              f"norm {results[name]['norm']:.4f} ratio {results[name]['ratio']:.4f} "
              f"overlap {results[name]['overlap']:.4f}  ({elapsed:.1f} s){extra}")
        if time.time() - started > args.budget:
            print(f"  budget {args.budget:.1f} s spent, stopping after {name}")
            break

    if len(results) == len(TASKS):
        print(f"  sum of overlaps {sum(r['overlap'] for r in results.values()):.4f} "
              "(tidy3d epoch 1: 1.1864)")
    if args.json:
        args.json.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
