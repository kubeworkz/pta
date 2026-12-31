"""Adjoint optimizer for the golden 4x4 PTA core in Meep.

The geometry and stack are the golden ``configs/pta.yaml`` values: an 18 x 20 um
design region on a 40 nm map (450 x 500), four 0.8 um lanes at y = -6, -2, 2, 6 um,
three comb lines at 1545/1550/1555 nm, and the same 3D cell as
``pta.t3d.build_design_simulation``.  ``epoch1.py`` holds the shared geometry
builder; this file overrides its module constants for the 4 x 4 layout.

Each comb line has four input tasks.  The objective is the coherent cosine
similarity between the assembled complex transmission matrix and the analytic
surrogate transmission (target weights * exp(i phi_ref) * modelled loss/phase):

    S_k = |sum_{out,in} conj(T_k[out,in]) * G_k[out,in]|^2
          / (||T_k||^2 * ||G_k||^2)

``G_k`` is assembled from the four task columns, each output mode amplitude
divided by that task's input monitor amplitude.  Maximizing ``S_k`` matches the
whole matrix up to one complex scalar per line, which is what the G6 kernel
agreement allows and is stricter than a per-column overlap (it also aligns the
relative phases between input columns).  A Tidy3D-style throughput shortfall
keeps the mask from going dark.

Meep's adjoint differentiates one task's own outputs.  The derivative of the
coupled per-line cosine with respect to column j is evaluated with the other
columns held at their values from the forward scoring pass (an exact partial
derivative at the current point):

    F_j(g_j) = |inner_other + <t_j, g_j>|^2 / (||T||^2 * (norm_other + ||g_j||^2))
               - shortfall_j(g_j)

Summing the gradient of ``F_j`` over j gives the exact gradient of the full
coupled line objective.  One fresh optimizer step costs one forward pass per
task (for the coupling constants), then one forward+adjoint per task.  With
``--stale`` the driver reuses the previous step's outputs and incidents as the
other-column constants and skips the separate forward pass after step 1: each
later step costs only one forward+adjoint per task.  The gradient is exact for
that task's own outputs, but the other columns are one step old.  The first
step of every run, and every resumed run, measures fresh constants.

Run on the remote Meep host from the repository root, e.g.:

    ~/.mamba/envs/meep_single/bin/python meep/design_4x4_shared_h4.py \
        --setup artifacts/meep_4x4/setup_shared_h4.npz \
        --out-dir artifacts/meep_4x4/shared_h4_res4 --tag shared_h4_res4 \
        --resolution 4 --periods 500 --decay-by 1e-30 --steps 20 --jobs 12 --stale
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import adjoint_probe as ap  # noqa: E402
import epoch1 as e1  # noqa: E402
import g6_objective_4x4 as g6obj  # noqa: E402
import grad_check as gc  # noqa: E402

import meep as mp  # noqa: E402
import meep.adjoint as mpa  # noqa: E402

# Golden 4x4 configuration (configs/pta.yaml).
WAVELENGTHS_UM = (1.545, 1.550, 1.555)
K, N = 3, 4
DESIGN_LX, DESIGN_LY = 18.0, 20.0
PORT_PITCH, STUB_LEN, WG_WIDTH = 4.0, 1.5, 0.8
T_SIN, T_GAP, T_TFLN = 0.300, 0.050, 0.300
PIXEL, FILTER_RADIUS = 0.040, 0.140
CELL = (DESIGN_LX + 2 * STUB_LEN + 3.0, DESIGN_LY + 8.0, 2.8)
NX, NY = int(round(DESIGN_LX / PIXEL)), int(round(DESIGN_LY / PIXEL))
TASKS = [(line, index) for line in range(K) for index in range(N)]
TASK_NAMES = [f"line{line}_in{index}" for line, index in TASKS]

BETA_START, BETA_GROWTH = 2.0, 1.08
ADAM_BETA1, ADAM_BETA2, ADAM_EPS = 0.9, 0.999, 1e-8
DEFAULT_LR = 0.05
# Shared-H4 schedule: beta ramps to 3.2 and holds. The learning rate is 0.05
# through step 10, 0.03 through step 60, and 0.01 from step 61 onward. Steps
# 61-80 at lr 0.03 overshot the plateau; the G6 penalty rose after map 65.
LR_RAMP_END_STEP = 10
LR_HOLD_END_STEP = 60
HOLD_BETA = 3.2
HOLD_LR, FINE_LR = 0.03, 0.01

THROUGHPUT_FLOOR = 0.5
THROUGHPUT_WEIGHT = 10.0
_EPS = 1e-30


def configure() -> None:
    """Point ``epoch1``'s module-level geometry constants at the golden 4x4 core.

    Called in the driver and at the top of every worker, because the process pool
    uses ``spawn`` and children import ``epoch1`` fresh with its 2x2 defaults.
    """
    e1.WAVELENGTHS_UM = WAVELENGTHS_UM
    e1.K = K
    e1.N = N
    e1.TASKS = list(TASKS)
    e1.PORT_PITCH = PORT_PITCH
    e1.DESIGN_LX = DESIGN_LX
    e1.DESIGN_LY = DESIGN_LY
    e1.STUB_LEN = STUB_LEN
    e1.WG_WIDTH = WG_WIDTH
    e1.PORT_PAD = 0.4
    e1.T_SIN = T_SIN
    e1.T_GAP = T_GAP
    e1.T_TFLN = T_TFLN
    e1.PIXEL = PIXEL
    e1.FILTER_RADIUS = FILTER_RADIUS
    e1.CELL = CELL
    e1.C0 = 2.99792458e14
    e1.FREQS = e1.C0 / np.asarray(WAVELENGTHS_UM, dtype=float)
    e1.FREQS_MEEP = 1.0 / np.asarray(WAVELENGTHS_UM, dtype=float)
    e1.PERIODS = 500.0


def beta_for(step: int) -> float:
    """Cap the beta ramp at HOLD_BETA."""
    return min(BETA_START * BETA_GROWTH ** step, HOLD_BETA)


def lr_for(step: int) -> float:
    """Use 0.05 through step 10, 0.03 through step 60, then 0.01."""
    if step <= LR_RAMP_END_STEP:
        return DEFAULT_LR
    if step <= LR_HOLD_END_STEP:
        return HOLD_LR
    return FINE_LR


def port_pad_mask() -> np.ndarray:
    """Boolean mask of the 0.4 um solid SiN landings at every port.

    The layout build refuses a port with no island within 0.6 um, so the
    optimizer must not erode the seeded landings during the trajectory.
    """
    mask = np.zeros((NX, NY), dtype=bool)
    pad = max(int(round(e1.PORT_PAD / PIXEL)), 1)
    half_width = max(int(round(0.5 * WG_WIDTH / PIXEL)), 1)
    for index in range(N):
        row = int(round((e1.port_y(index) + DESIGN_LY / 2.0) / PIXEL))
        low, high = max(row - half_width, 0), min(row + half_width, NY)
        mask[:pad, low:high] = True
        mask[NX - pad :, low:high] = True
    return mask


def _peak_rss_mb() -> float | None:
    try:
        return float(ap.peak_rss_mb())
    except Exception:
        return None


def _load_setup(path: Path) -> dict:
    data = np.load(path)
    required = ("weights", "phi_ref", "alpha", "wavelengths_um", "freqs_hz",
                "initial_density", "target_transmission")
    missing = [key for key in required if key not in data.files]
    if missing:
        raise SystemExit(f"{path} is missing {missing}")
    setup = {key: data[key] for key in data.files}
    if setup["weights"].shape != (K, N, N):
        raise SystemExit(f"setup weights have shape {setup['weights'].shape}, expected {(K, N, N)}")
    if setup["target_transmission"].shape != (K, N, N):
        raise SystemExit("setup target_transmission has the wrong shape")
    if setup["initial_density"].shape != (NX, NY):
        raise SystemExit(
            f"setup initial_density has shape {setup['initial_density'].shape}, expected {(NX, NY)}"
        )
    if "inputs" not in setup:
        # Same draw as pta.pipeline.default_inputs(cfg) with cfg.seed = 7.
        rng = np.random.default_rng(7 + 11)
        setup["inputs"] = rng.uniform(-1.0, 1.0, size=(N, K))
    return setup


def _build_problem(name: str, density: np.ndarray, resolution: float, beta: float,
                   monitor_width: float, periods: float, decay_by: float,
                   objective, include_input: bool):
    """Build one OptimizationProblem on the golden 4x4 geometry."""
    configure()
    line, index = ap.parse_task(name)
    _, _, sim, grid, weights, _dropped = ap.build(
        name, resolution, Path("unused"), beta, monitor_width, density
    )
    region = ap.make_design_region(grid, weights.shape, resolution)
    ports = ap.make_ports(
        sim, monitor_width, input_index=index if include_input else None
    )
    freq = float(e1.FREQS_MEEP[line])
    opt = mpa.OptimizationProblem(
        simulation=sim,
        objective_functions=[objective],
        objective_arguments=ports,
        design_regions=[region],
        frequencies=[freq],
        decay_by=decay_by,
        maximum_run_time=periods / freq,
    )
    return line, index, weights, ports, opt


def _dummy_objective(*_args):
    return 0.0


def _forward_job(payload):
    """Forward-only solve for one task: normalized-inside-the-driver outputs + incident."""
    name, density, resolution, beta, monitor_width, periods, decay_by = payload
    configure()
    t0 = time.perf_counter()
    line, index, weights, ports, opt = _build_problem(
        name, density, resolution, beta, monitor_width, periods, decay_by,
        _dummy_objective, include_input=True,
    )
    opt.prepare_forward_run()
    opt.forward_run()
    results = [m() for m in opt.objective_arguments]
    amps = np.array([complex(np.asarray(c).ravel()[0]) for c in results], dtype=complex)
    seconds = time.perf_counter() - t0
    return {
        "name": name, "line": line, "index": index,
        "outputs": amps[:N], "incident": amps[N],
        "seconds": float(seconds), "peak_rss_mb": _peak_rss_mb(),
    }


def _make_task_objective(target_line: np.ndarray, index: int, columns: np.ndarray,
                         incident: complex, weights_line: np.ndarray, alpha: float,
                         penalty_weight: float = THROUGHPUT_WEIGHT):
    """The exact partial derivative of one line's coupled cosine wrt column ``index``."""
    import autograd.numpy as anp

    t_j = np.asarray(target_line[:, index], dtype=complex)
    T = np.asarray(target_line, dtype=complex)
    norm_t2 = float(np.sum(np.abs(T) ** 2))
    inner_other = 0.0 + 0.0j
    norm_other = 0.0
    for i in range(N):
        if i == index:
            continue
        col = np.asarray(columns[:, i], dtype=complex)
        inner_other += np.sum(np.conj(T[:, i]) * col)
        norm_other += float(np.sum(np.abs(col) ** 2))
    ref = float(alpha * np.maximum(np.linalg.norm(weights_line[:, index]), 1e-12))
    floor = THROUGHPUT_FLOOR * ref
    inv_inc = 1.0 / complex(incident)

    def objective(c0, c1, c2, c3, *_rest):
        measured = anp.stack([
            anp.sum(c0), anp.sum(c1), anp.sum(c2), anp.sum(c3)
        ]) * inv_inc
        inner_j = anp.sum(anp.conj(t_j) * measured)
        inner = inner_other + inner_j
        measured_norm2 = anp.real(anp.sum(measured * anp.conj(measured)))
        total_norm2 = norm_other + measured_norm2
        cosine = anp.real(inner * anp.conj(inner)) / (norm_t2 * total_norm2 + _EPS)
        unit = anp.sqrt(measured_norm2 + _EPS)
        shortfall = anp.maximum(0.0, floor - unit)
        penalty = penalty_weight * shortfall ** 2 / (ref ** 2 + _EPS)
        cols = []
        for column in range(N):
            if column == index:
                cols.append(measured)
            else:
                cols.append(anp.array(np.asarray(columns[:, column], dtype=complex)))
        measured_matrix = anp.stack(cols, axis=1)
        entry_penalty = g6obj.g6_entry_penalty(measured_matrix, target_line, anp)
        return cosine - penalty - g6obj.G6_PENALTY_WEIGHT * entry_penalty

    return objective


def _gradient_job(payload):
    """Forward+adjoint solve for one task with the coupled-line objective constants."""
    (name, density, resolution, beta, monitor_width, periods, decay_by,
     target_line, weights_line, columns, incident, alpha, *rest) = payload
    penalty_weight = float(rest[0]) if rest else THROUGHPUT_WEIGHT
    configure()
    line, index = ap.parse_task(name)
    objective = _make_task_objective(
        target_line, index, columns, complex(incident), weights_line, alpha,
        penalty_weight,
    )
    t0 = time.perf_counter()
    _, _, weights, ports, opt = _build_problem(
        name, density, resolution, beta, monitor_width, periods, decay_by,
        objective, include_input=True,
    )
    opt.prepare_forward_run()
    opt.forward_run()
    amps = np.array(
        [complex(np.asarray(m()).ravel()[0]) for m in opt.objective_arguments],
        dtype=complex,
    )
    outputs = amps[:N]
    incident = amps[N]
    t_forward = time.perf_counter() - t0
    t1 = time.perf_counter()
    opt.adjoint_run()
    opt.calculate_gradient()
    g_w = np.asarray(opt.gradient, dtype=float).ravel().reshape(weights.shape)
    g_rho = gc.chain_gradient(g_w, density, beta)
    t_adjoint = time.perf_counter() - t1
    return {
        "name": name, "line": line, "index": index,
        "outputs": outputs, "incident": incident,
        "seconds_forward": float(t_forward),
        "seconds_adjoint": float(t_adjoint),
        "seconds": float(time.perf_counter() - t0),
        "peak_rss_mb": _peak_rss_mb(), "g_rho": g_rho,
    }


def _run_pool(job, payloads, jobs: int):
    workers = max(1, min(int(jobs), len(payloads)))
    if workers > 1:
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS"):
            os.environ.setdefault(var, "1")
        context = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, mp_context=context
        ) as pool:
            return list(pool.map(job, payloads))
    return [job(payload) for payload in payloads]


def _format_columns(fwd_results):
    """Assemble normalized columns ``(K, N_out, N_in)`` and raw incidents."""
    columns = np.zeros((K, N, N), dtype=complex)
    incidents = {}
    for result in fwd_results:
        line, index = result["line"], result["index"]
        inc = complex(result["incident"])
        incidents[(line, index)] = inc
        columns[line, :, index] = np.asarray(result["outputs"], dtype=complex) / inc
    return columns, incidents


def summarize(columns: np.ndarray, setup: dict) -> dict:
    """Score the measured transmission matrix against the surrogate and the gate."""
    target = np.asarray(setup["target_transmission"], dtype=complex)
    weights = np.asarray(setup["weights"], dtype=float)
    alpha = float(setup["alpha"])
    inputs = np.asarray(setup["inputs"], dtype=float)
    line_reports = []
    total_score = 0.0
    total_cos = 0.0
    total_penalty = 0.0
    total_g6_penalty = 0.0
    for k in range(K):
        T = target[k]
        G = columns[k]
        norm_t2 = float(np.sum(np.abs(T) ** 2))
        norm_g2 = float(np.sum(np.abs(G) ** 2))
        inner = np.sum(np.conj(T) * G)
        cosine = float(abs(inner) ** 2 / (norm_t2 * norm_g2 + _EPS))
        penalties = []
        col_norms = []
        for j in range(N):
            norm_j = float(np.linalg.norm(G[:, j]))
            ref = alpha * max(float(np.linalg.norm(weights[k, :, j])), 1e-12)
            shortfall = max(0.0, THROUGHPUT_FLOOR * ref - norm_j)
            penalties.append(float(THROUGHPUT_WEIGHT * shortfall ** 2 / (ref ** 2 + _EPS)))
            col_norms.append(norm_j)
        penalty = float(sum(penalties))
        g6_penalty = float(g6obj.g6_entry_penalty(G, T, np))
        score = cosine - penalty - g6obj.G6_PENALTY_WEIGHT * g6_penalty
        total_score += score
        total_cos += cosine
        total_penalty += penalty
        total_g6_penalty += g6_penalty

        # G6 kernel agreement proxy: one complex scalar fitted per line.
        scale = complex(np.vdot(T.ravel(), G.ravel()) / np.vdot(T.ravel(), T.ravel()))
        fitted = scale * T
        amp_m, amp_f = np.abs(G), np.abs(fitted)
        valid = (amp_m > 1e-15) & (amp_f > 1e-15)
        phase = np.zeros_like(amp_m)
        if np.any(valid):
            phase[valid] = np.angle(G[valid] * np.conj(fitted[valid]))
        amp_db = np.full_like(amp_m, np.inf)
        if np.any(valid):
            amp_db[valid] = 20.0 * np.log10(amp_m[valid] / amp_f[valid])
        line_reports.append({
            "line": k,
            "score": score,
            "cosine": cosine,
            "penalty": penalty,
            "g6_penalty": g6_penalty,
            "scale_abs": float(abs(scale)),
            "scale_phase_rad": float(np.angle(scale)),
            "max_phase_error_rad": float(np.max(np.abs(phase))) if phase.size else None,
            "max_amplitude_error_db": float(np.max(np.abs(amp_db))) if amp_db.size else None,
            "column_norms": col_norms,
            "column_overlaps": [
                float(abs(np.sum(np.conj(T[:, j]) * G[:, j])) ** 2
                      / (np.sum(np.abs(T[:, j]) ** 2) * np.sum(np.abs(G[:, j]) ** 2) + _EPS))
                for j in range(N)
            ],
        })

    try:
        # Same call as pta.g6: real signed weights, default chip input vector.
        sys.path.insert(0, str(HERE.parent / "src"))
        from pta import verify as pv
        gate_errors = pv.gate_read_from_transmission(columns, weights, inputs)
        gate = [float(v) for v in gate_errors]
    except Exception as exc:  # dark pilot or import failure on a partial test
        gate = None
        print(f"  gate score unavailable: {exc}", flush=True)

    return {
        "objective_total": float(total_score),
        "cosine_total": float(total_cos),
        "penalty_total": float(total_penalty),
        "g6_penalty_total": float(total_g6_penalty),
        "lines": line_reports,
        "mvm_errors": gate,
        "mvm_worst": None if gate is None else float(max(gate)),
    }


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, complex):
        return [value.real, value.imag]
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serializable: {type(value)!r}")


def _density_summary(density: np.ndarray) -> dict:
    return {
        "mean": float(density.mean()),
        "fraction_grey": float(np.mean((density > 0.05) & (density < 0.95))),
        "min": float(density.min()),
        "max": float(density.max()),
    }


def _save_map(path: Path, density: np.ndarray, step: int, state: dict,
              beta: float, extra: dict | None = None) -> None:
    payload = {
        "density": density, "step": step, "beta": beta,
        "adam_step": state["step"], "adam_m": state["m"], "adam_v": state["v"],
    }
    if extra:
        payload.update(extra)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as handle:
        np.savez(handle, **payload)
    os.replace(tmp, path)


def adam_step(density: np.ndarray, g_rho: np.ndarray, state: dict, lr: float):
    """Tidy3D-style ascent Adam step, clipped to [0, 1]."""
    step = state["step"] + 1
    state["m"] = ADAM_BETA1 * state["m"] + (1.0 - ADAM_BETA1) * g_rho
    state["v"] = ADAM_BETA2 * state["v"] + (1.0 - ADAM_BETA2) * g_rho ** 2
    m_hat = state["m"] / (1.0 - ADAM_BETA1 ** step)
    v_hat = state["v"] / (1.0 - ADAM_BETA2 ** step)
    update = lr * m_hat / (np.sqrt(v_hat) + ADAM_EPS)
    state["step"] = step
    return np.clip(density + update, 0.0, 1.0), update


def _write_record(path: Path, record: dict) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record, indent=1, default=_json_default) + "\n")
    os.replace(tmp, path)


def _load_record(path: Path) -> dict:
    """Read an existing trajectory record and fail instead of silently overwriting it."""
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise SystemExit(f"cannot read existing record {path}: {exc}") from exc
    if not isinstance(record, dict) or not isinstance(record.get("epochs"), list):
        raise SystemExit(f"existing record {path} is not a trajectory record with an epochs list")
    if not isinstance(record.get("resumes", []), list):
        raise SystemExit(f"existing record {path} has a non-list resumes field")
    previous = None
    for entry in record["epochs"]:
        step = entry.get("step") if isinstance(entry, dict) else None
        if type(step) is not int or step < 0:
            raise SystemExit(f"existing record {path} has an epoch with an invalid step")
        if previous is not None and step <= previous:
            raise SystemExit(f"existing record {path} epoch steps are not strictly increasing")
        previous = step
    return record


def _map_int(payload, key: str, path: Path) -> int:
    """Read one non-negative integer scalar from a saved map."""
    if key not in payload.files:
        raise SystemExit(f"{path} has no {key}")
    raw = np.asarray(payload[key])
    if raw.size != 1 or raw.dtype.kind not in "iuf":
        raise SystemExit(f"{path} has invalid {key} {raw!r}")
    value = float(raw.reshape(-1)[0])
    if not np.isfinite(value) or value < 0 or value != int(value):
        raise SystemExit(f"{path} has invalid {key} {raw!r}")
    return int(value)


def _load_from_map(path: Path, shape: tuple[int, int], require_moments: bool):
    """Load a saved map and validate its step, density, and Adam moments."""
    try:
        with np.load(path) as payload:
            files = set(payload.files)
            if "density" not in files:
                raise SystemExit(f"{path} has no density")
            density = np.array(payload["density"], dtype=float)
            if density.shape != shape:
                raise SystemExit(f"map shape {density.shape} != {shape}")
            if not np.all(np.isfinite(density)):
                raise SystemExit(f"{path} density has non-finite values")
            step = _map_int(payload, "step", path)
            beta = None
            if "beta" in files:
                beta = float(np.asarray(payload["beta"]).reshape(-1)[0])
                if not np.isfinite(beta) or beta <= 0:
                    raise SystemExit(f"{path} has invalid beta {beta!r}")
            moment_keys = {"adam_m", "adam_v", "adam_step"}
            present = moment_keys & files
            if present and present != moment_keys:
                missing = sorted(moment_keys - present)
                raise SystemExit(f"{path} has incomplete Adam moments; missing {missing}")
            if not present:
                if require_moments:
                    raise SystemExit(f"{path} has no Adam moments")
                return density, step, beta, None
            moments = {}
            for key in ("adam_m", "adam_v"):
                array = np.array(payload[key], dtype=float)
                if array.shape != shape:
                    raise SystemExit(f"{path} {key} shape {array.shape} != {shape}")
                if not np.all(np.isfinite(array)):
                    raise SystemExit(f"{path} {key} has non-finite values")
                moments[key] = array
            adam_step = _map_int(payload, "adam_step", path)
            if adam_step != step:
                raise SystemExit(f"{path} adam_step {adam_step} != map step {step}")
            moments["step"] = adam_step
    except SystemExit:
        raise
    except Exception as exc:
        raise SystemExit(f"cannot read map {path}: {exc}") from exc
    return density, step, beta, moments


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", type=Path, default=Path("artifacts/meep_4x4/setup.npz"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/meep_4x4"))
    parser.add_argument("--from-map", type=Path, default=None,
                        help="resume from a saved design_4x4_stepNN.npz map + Adam moments")
    parser.add_argument("--steps", type=int, default=10, help="Adam steps to take; 0 = score only")
    parser.add_argument("--resolution", type=float, default=10.0, help="pixels per um")
    parser.add_argument("--periods", type=float, default=500.0,
                        help="maximum optical periods per solve")
    parser.add_argument("--decay-by", type=float, default=1e-30,
                        help="Meep DFT decay stop; 1e-30 means run to --periods")
    parser.add_argument("--monitor-width", type=float, default=2.0)
    parser.add_argument("--jobs", type=int, default=12, help="parallel task processes")
    parser.add_argument("--lr", type=float, default=None, help="override Adam lr for all steps")
    parser.add_argument("--beta", type=float, default=None,
                        help="constant beta override (default: ramp capped at 3.2)")
    parser.add_argument("--tag", default="design_4x4", help="record/output file stem")
    parser.add_argument("--stale", action="store_true",
                        help="reuse the previous step's outputs as coupling constants "
                             "and skip the separate forward scoring pass")
    parser.add_argument("--area-resample", action="store_true",
                        help="area-average the projected density onto the solve grid, "
                             "matching the area-fraction weights of the built mask")
    parser.add_argument("--binary-forward", action="store_true",
                        help="solve the cleaned binary mask area weights (straight-through gradient)")
    parser.add_argument("--repair-delta", type=Path, default=None,
                        help="npz with dense add/remove masks from the exact GDS repair")
    parser.add_argument("--weight-bias", type=Path, default=None,
                        help="npz with a fixed solve-grid weight bias matching the exact GDS")
    parser.add_argument("--repaired-forward", action="store_true",
                        help="rebuild the cleaned and repaired mask from the current density at every forward pass")
    parser.add_argument("--reset-adam", action="store_true",
                        help="zero the Adam moments when resuming from a map")
    parser.add_argument("--no-proj-weight", action="store_true",
                        help="do not weight the density gradient by the projection derivative")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.steps < 0:
        parser.error("--steps must be >= 0")
    if args.repaired_forward:
        os.environ["PTA_BINARY_FORWARD"] = "1"
        os.environ["PTA_AREA_RESAMPLE"] = "1"
        os.environ["PTA_REPAIRED_MASK"] = "1"
        resample_mode = "repaired-dynamic"
    elif args.binary_forward:
        os.environ["PTA_BINARY_FORWARD"] = "1"
        os.environ["PTA_AREA_RESAMPLE"] = "1"
        os.environ.pop("PTA_REPAIRED_MASK", None)
        resample_mode = "repaired-mask" if args.repair_delta is not None else "built-mask"
    elif args.area_resample:
        os.environ["PTA_BINARY_FORWARD"] = "0"
        os.environ["PTA_AREA_RESAMPLE"] = "1"
        resample_mode = "area"
    else:
        os.environ.pop("PTA_BINARY_FORWARD", None)
        os.environ.pop("PTA_AREA_RESAMPLE", None)
        os.environ.pop("PTA_REPAIRED_MASK", None)
        resample_mode = "point"
    if args.repair_delta is not None:
        os.environ["PTA_REPAIR_DELTA"] = str(args.repair_delta)
    else:
        os.environ.pop("PTA_REPAIR_DELTA", None)
    if args.weight_bias is not None:
        os.environ["PTA_WEIGHT_BIAS"] = str(args.weight_bias)
    else:
        os.environ.pop("PTA_WEIGHT_BIAS", None)
    if args.no_proj_weight:
        os.environ["PTA_NO_PROJ_WEIGHT"] = "1"
    else:
        os.environ.pop("PTA_NO_PROJ_WEIGHT", None)

    configure()
    setup = _load_setup(args.setup)
    record_path = args.out_dir / f"{args.tag}_record.json"

    pad_mask = port_pad_mask()
    state = {
        "m": np.zeros((NX, NY), dtype=float),
        "v": np.zeros((NX, NY), dtype=float),
        "step": 0,
    }
    start = 0
    density = np.asarray(setup["initial_density"], dtype=float).copy()
    density[pad_mask] = 1.0
    source = "setup initial_density"
    saved_beta = None
    if args.from_map is not None:
        density, start, saved_beta, moments = _load_from_map(
            args.from_map, (NX, NY), require_moments=args.steps > 0
        )
        if moments is not None and not args.reset_adam:
            state["m"] = moments["adam_m"]
            state["v"] = moments["adam_v"]
            state["step"] = moments["step"]
        elif args.reset_adam:
            # Keep the global step aligned with the map; only zero the moments.
            state["m"][...] = 0.0
            state["v"][...] = 0.0
            state["step"] = start
        source = str(args.from_map)
    elif args.steps > 0 and record_path.exists():
        raise SystemExit(f"{record_path} exists; use --from-map or a new --out-dir/--tag")

    existing_record = _load_record(record_path) if record_path.exists() else None
    existing_steps = ([entry["step"] for entry in existing_record["epochs"]]
                      if existing_record is not None else [])
    if existing_record is not None and args.steps > 0 and existing_steps:
        last_existing = existing_steps[-1]
        if start < last_existing:
            raise SystemExit(
                f"map step {start} is behind existing record {record_path} "
                f"(last epoch {last_existing}); resume from a newer map or use a new --out-dir/--tag"
            )

    if args.beta is not None:
        schedule = lambda step: float(args.beta)
    elif args.steps == 0:
        # Score a saved map at its own saved projection unless the caller overrides it.
        if saved_beta is not None:
            schedule = lambda step: saved_beta
        else:
            schedule = lambda step: beta_for(max(step, 1))
    else:
        schedule = beta_for

    def lr_at(step: int) -> float:
        if args.lr is not None:
            return float(args.lr)
        return lr_for(step)

    if args.beta is not None:
        beta_schedule_text = "constant " + str(args.beta)
    elif args.steps == 0 and saved_beta is not None:
        beta_schedule_text = "saved map beta"
    else:
        beta_schedule_text = "beta ramp capped at 3.2"
    lr_schedule_text = (
        "constant " + str(args.lr) if args.lr is not None
        else "0.05 through step 10, 0.03 through step 60, 0.01 after"
    )
    plan = [(step, schedule(step), lr_at(step))
            for step in range(start + 1, start + args.steps + 1)]
    if (args.from_map is not None and saved_beta is not None and plan
            and args.beta is None and abs(plan[0][1] - saved_beta) > 1e-6):
        print(f"note: saved map beta {saved_beta:.3f}; next planned step uses beta "
              f"{plan[0][1]:.3f} under the {beta_schedule_text} schedule",
              flush=True)
    if args.dry_run:
        print(f"start step {start} | map {source} | shape {density.shape}")
        for step, beta, lr in plan:
            print(f"  step {step:3d}  beta {beta:.3f}  lr {lr:.2f}")
        print(f"resolution {args.resolution:g} px/um | periods {args.periods:g} "
              f"| decay_by {args.decay_by:g} | jobs {args.jobs}")
        new_epoch_count = len(plan) if args.steps > 0 else 0
        existing_epoch_count = 0 if existing_record is None else len(existing_record["epochs"])
        if args.steps == 0:
            action = ("keep existing record and update score_only"
                      if existing_record is not None else "new record for score_only")
        elif existing_record is not None:
            action = f"resume: preserve {existing_epoch_count} epoch(s), append {new_epoch_count}"
        else:
            action = f"new record: append {new_epoch_count} epoch(s)"
        print(f"record {record_path}: {action}")
        if existing_record is not None:
            steps_text = (f"{existing_steps[0]}..{existing_steps[-1]}"
                          if existing_steps else "none")
            print(f"  dry-run record check: existing epochs {existing_epoch_count} "
                  f"(steps {steps_text}), would keep {existing_epoch_count} and add "
                  f"{new_epoch_count} -> {existing_epoch_count + new_epoch_count}; file not written")
        else:
            print(f"  dry-run record check: no existing record; would create one with "
                  f"{new_epoch_count} epoch(s)")
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(args.jobs, len(TASKS)))
    print(f"meep {mp.__version__} | 4x4 golden core | map {source} (after step {start}) "
          f"| density {density.shape} {_density_summary(density)}", flush=True)
    print(f"  resolution {args.resolution:g} px/um | {workers} process(es) for {len(TASKS)} tasks "
          f"| periods <= {args.periods:g} | decay_by {args.decay_by:g} "
          f"| resample {resample_mode} "
          f"| objective cosine + throughput floor + G6 entry penalty", flush=True)

    if existing_record is not None:
        record = existing_record
        record.setdefault("resumes", [])
        if args.steps > 0:
            record["resumes"].append({
                "from_map": source, "start_step": start,
                "first_step": plan[0][0], "last_step": plan[-1][0],
                "planned_steps": args.steps,
                "resolution": args.resolution, "periods": args.periods,
                "decay_by": args.decay_by, "monitor_width": args.monitor_width,
                "processes": workers, "beta_schedule": beta_schedule_text,
                "lr_schedule": lr_schedule_text, "stale_constants": bool(args.stale),
                "resample": resample_mode,
            })
            print(f"record {record_path}: preserving {len(existing_steps)} existing epoch(s), "
                  f"appending up to {len(plan)} new epoch(s)", flush=True)
            if existing_steps and existing_steps[-1] != start:
                print(f"note: existing record last epoch {existing_steps[-1]}; "
                      f"resuming from map step {start}", flush=True)
    else:
        record = {
            "setup": str(args.setup), "out_dir": str(args.out_dir),
            "resolution": args.resolution, "periods": args.periods,
            "decay_by": args.decay_by, "monitor_width": args.monitor_width,
            "processes": workers, "tasks": TASK_NAMES,
            "objective": ("per-line coherent cosine to shared H4 surrogate + throughput "
                          "shortfall + G6 entry penalty"),
            "beta_schedule": beta_schedule_text,
            "lr_schedule": lr_schedule_text,
            "resample": resample_mode,
            "from_map": source, "start_step": start,
            "stale_constants": bool(args.stale),
            "objective_note": (
                "epochs[].objective_total is measured at the map before that step's Adam "
                "update; map files store objective_before_update for the previous map"
            ),
            "resumes": [],
            "epochs": [],
        }

    t_start = time.perf_counter()
    if args.steps == 0:
        beta = schedule(start)
        payloads = [
            (name, density, args.resolution, beta, args.monitor_width,
             args.periods, args.decay_by)
            for name in TASK_NAMES
        ]
        t0 = time.perf_counter()
        fwd = _run_pool(_forward_job, payloads, args.jobs)
        columns, incidents = _format_columns(fwd)
        summary = summarize(columns, setup)
        seconds = time.perf_counter() - t0
        print(f"  score at step {start} beta {beta:.3f}: objective {summary['objective_total']:.6f} "
              f"cosine {summary['cosine_total']:.6f} penalty {summary['penalty_total']:.6f} "
              f"g6_penalty {summary['g6_penalty_total']:.6f}", flush=True)
        for line in summary["lines"]:
            print(f"    line {line['line']}: score {line['score']:.6f} cosine {line['cosine']:.6f} "
                  f"g6_pen {line['g6_penalty']:.4f} "
                  f"phase_max {line['max_phase_error_rad']:.4f} rad "
                  f"amp_max {line['max_amplitude_error_db']:.3f} dB", flush=True)
        if summary["mvm_errors"] is not None:
            print(f"    MVM errors {[round(v, 5) for v in summary['mvm_errors']]}", flush=True)
        print(f"  score pass {seconds:.1f} s", flush=True)
        beta_source = ("saved map" if saved_beta is not None and args.beta is None
                       else "schedule/override")
        record["score_only"] = {
            "step": start, "beta": beta, "beta_source": beta_source,
            "resample": resample_mode,
            "seconds": seconds, "summary": summary,
            "max_peak_rss_mb": max((r.get("peak_rss_mb") or 0.0) for r in fwd),
        }
        _write_record(record_path, record)
        return 0

    cached_columns = None
    cached_incidents = None
    for step, beta, lr in plan:
        t0 = time.perf_counter()
        use_stale = bool(args.stale and cached_columns is not None)
        fwd = []
        if use_stale:
            print(f"\nepoch {step} (beta {beta:.3f}, lr {lr:.2f}): "
                  f"reusing step {step - 1} outputs as coupling constants", flush=True)
            columns = cached_columns
            incidents = cached_incidents
            fwd_seconds = 0.0
        else:
            print(f"\nepoch {step} (beta {beta:.3f}, lr {lr:.2f}): forward pass for coupling constants",
                  flush=True)
            fwd_payloads = [
                (name, density, args.resolution, beta, args.monitor_width,
                 args.periods, args.decay_by)
                for name in TASK_NAMES
            ]
            fwd = _run_pool(_forward_job, fwd_payloads, args.jobs)
            columns, incidents = _format_columns(fwd)
            before = summarize(columns, setup)
            fwd_seconds = time.perf_counter() - t0
            print(f"  before step {step}: objective {before['objective_total']:.6f} "
                  f"cosine {before['cosine_total']:.6f} penalty {before['penalty_total']:.6f} "
                  f"g6_penalty {before['g6_penalty_total']:.6f}", flush=True)
            for line in before["lines"]:
                print(f"    line {line['line']}: score {line['score']:.6f} cosine {line['cosine']:.6f} "
                      f"g6_pen {line['g6_penalty']:.4f} "
                      f"phase_max {line['max_phase_error_rad']:.4f} rad "
                      f"amp_max {line['max_amplitude_error_db']:.3f} dB", flush=True)
            if before["mvm_errors"] is not None:
                print(f"    MVM errors {[round(v, 5) for v in before['mvm_errors']]}", flush=True)

        print(f"  gradients: {len(TASKS)} tasks, forward+adjoint each", flush=True)
        t1 = time.perf_counter()
        grad_payloads = []
        for name, (line, index) in zip(TASK_NAMES, TASKS):
            grad_payloads.append((
                name, density, args.resolution, beta, args.monitor_width,
                args.periods, args.decay_by,
                np.asarray(setup["target_transmission"][line], dtype=complex),
                np.asarray(setup["weights"][line], dtype=float),
                columns[line], incidents[(line, index)],
                float(setup["alpha"]), float(THROUGHPUT_WEIGHT),
            ))
        grad = _run_pool(_gradient_job, grad_payloads, args.jobs)
        grad_seconds = time.perf_counter() - t1
        if use_stale:
            # The gradient jobs' own forward runs measure the new density.
            cached_columns, cached_incidents = _format_columns(grad)
            columns, incidents = cached_columns, cached_incidents
            before = summarize(columns, setup)
            print(f"  before step {step}: objective {before['objective_total']:.6f} "
                  f"cosine {before['cosine_total']:.6f} penalty {before['penalty_total']:.6f} "
                  f"g6_penalty {before['g6_penalty_total']:.6f} "
                  f"(from gradient forward pass)", flush=True)
            for line in before["lines"]:
                print(f"    line {line['line']}: score {line['score']:.6f} cosine {line['cosine']:.6f} "
                      f"g6_pen {line['g6_penalty']:.4f} "
                      f"phase_max {line['max_phase_error_rad']:.4f} rad "
                      f"amp_max {line['max_amplitude_error_db']:.3f} dB", flush=True)
            if before["mvm_errors"] is not None:
                print(f"    MVM errors {[round(v, 5) for v in before['mvm_errors']]}", flush=True)
        else:
            cached_columns, cached_incidents = columns, incidents
        coupling = "stale_previous_step" if use_stale else "fresh_same_step"
        g_rho = np.zeros_like(density)
        for result in grad:
            g_rho += result["g_rho"]
        grad_norm = float(np.linalg.norm(g_rho))
        before_density = density.copy()
        density, update = adam_step(density, g_rho, state, lr)
        # Keep the seeded port landings solid; the layout build needs them.
        density[pad_mask] = 1.0
        update[pad_mask] = 0.0
        moved = np.abs(density - before_density)
        predicted = float(np.sum(g_rho * update))
        step_seconds = time.perf_counter() - t0
        entry = {
            "step": step, "beta": beta, "lr": lr,
            "coupling_constants": coupling,
            "objective_measured_before_update": True,
            "objective_total": before["objective_total"],
            "cosine_total": before["cosine_total"],
            "penalty_total": before["penalty_total"],
            "g6_penalty_total": before["g6_penalty_total"],
            "lines": before["lines"],
            "mvm_errors": before["mvm_errors"],
            "mvm_worst": before["mvm_worst"],
            "gradient_norm": grad_norm,
            "first_order_prediction": predicted,
            "update_max_abs": float(np.abs(update).max()),
            "density_change_max": float(moved.max()),
            "density_changed_pixels": int(np.count_nonzero(moved > 1e-6)),
            "density": _density_summary(density),
            "seconds_forward_batch": float(fwd_seconds),
            "seconds_gradient_batch": float(grad_seconds),
            "seconds": float(step_seconds),
            "max_peak_rss_mb": max(
                [r.get("peak_rss_mb") or 0.0 for r in fwd]
                + [r.get("peak_rss_mb") or 0.0 for r in grad]
            ),
            "tasks": {
                name: {
                    "seconds_forward": result.get("seconds_forward"),
                    "seconds_adjoint": result.get("seconds_adjoint"),
                    "peak_rss_mb": result.get("peak_rss_mb"),
                }
                for name, result in zip(TASK_NAMES, grad)
            },
        }
        record["epochs"].append(entry)
        record["final"] = {
            "after_step": step, "beta": beta,
            "evaluated_map_step": step - 1,
            "evaluated_before_update": True,
            "objective_total": before["objective_total"],
            "g6_penalty_total": before["g6_penalty_total"],
            "lines": before["lines"],
            "density": entry["density"],
        }
        map_path = args.out_dir / f"{args.tag}_step{step:02d}.npz"
        _save_map(map_path, density, step, state, beta,
                  extra={
                      "objective_before_update": before["objective_total"],
                      "beta_schedule": record["beta_schedule"],
                      "lr": lr,
                  })
        _write_record(record_path, record)
        print(f"  -> objective {before['objective_total']:.6f} | |g_rho| {grad_norm:.3e} "
              f"| predicted {predicted:+.6f} | moved {entry['density_changed_pixels']} px "
              f"max {moved.max():.4f} | now {entry['density']}", flush=True)
        print(f"  -> saved {map_path} | fwd {fwd_seconds:.0f} s + grad {grad_seconds:.0f} s "
              f"= {step_seconds:.0f} s | peak RSS {entry['max_peak_rss_mb']:.0f} MB"
              f"{' | stale' if use_stale else ''}", flush=True)

    if plan:
        print(f"\nnote: map step {plan[-1][0]} is one Adam update newer than the last "
              "measured objective; score it with --steps 0 --from-map.", flush=True)
    print(f"total {time.perf_counter() - t_start:.0f} s | record {record_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
