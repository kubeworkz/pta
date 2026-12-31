"""Single source of truth for stack, DRC, layer map and system parameters.

Everything downstream (design, layout, verification, metrics, bundling) reads an
:class:`AcceleratorConfig`, so a change made here propagates to every artifact.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

C_0 = 299792458.0  # speed of light, m/s

DEFAULT_LAYERS: dict[str, tuple[int, int]] = {
    "sin_core": (1, 0),
    "tfln_slab": (2, 0),
    "heater": (10, 0),
    "rf_metal": (12, 0),
    "photodiode": (22, 0),
    "oxide_open": (70, 0),
    "exclude": (99, 0),  # device marker: freeform region exempt from waveguide rules
}

#: Well-known artifact file names, so the CLI, tests and bundler never disagree.
ARTIFACTS = {
    "core_npz": "core_smatrix.npz",
    "mux_npz": "mux_smatrix.npz",
    "core_gds": "pta_core.gds",
    "chip_gds": "pta_chip.gds",
    "lo_gds": "lo_splitter.gds",
    "chip_npz": "chip_smatrix.npz",
    "t3d_design": "tidy3d_design_spec.json",
    "layout": "layout_manifest.json",
    "verify": "verification.json",
    "metrics": "metrics.json",
    "host_interface": "host_interface.json",
    "cpo_link": "cpo_link.json",
    "laser_tile": "laser_tile_report.json",
    "laser_package_gds": "pta_laser_package.gds",
    "laser_package_svg": "pta_laser_package.svg",
    "laser_package": "laser_package_report.json",
    "larger_accelerator": "larger_accelerator_report.json",
    "larger_layout_gds": "pta_larger_bank.gds",
    "larger_layout_svg": "pta_larger_bank.svg",
    "larger_layout": "larger_layout_report.json",
    "metrics_pareto": "metrics_pareto.json",
    "drc_core": "drc_core.json",
    "drc_chip": "drc_chip.json",
    "deck_drc": "deck_drc.json",
    "deck_lvs": "deck_lvs.json",
    "submission": "submission_report.json",
    "device_list": "device_list.json",
    "device_list_csv": "device_list.csv",
    "layer_map": "layer_map.json",
    "layer_map_csv": "layer_map.csv",
    "frame_gds": "pta_frame.gds",
    "frame": "frame_report.json",
    "test_gds": "pta_test_structures.gds",
    "test_structures": "test_structure_report.json",
    "bench_gds": "pta_bench_carrier.gds",
    "bench_svg": "pta_bench_carrier.svg",
    "bench_carrier": "bench_carrier_report.json",
    "module_card": "module_card_report.json",
    "pdk": "pdk_report.json",
    "em_blocks": "em_block_report.json",
    "em_plan": "em_solve_plan_report.json",
    "scaling": "throughput_report.json",
    "bundle": "pta_portal_bundle.zip",
}


@dataclass(frozen=True)
class AcceleratorConfig:
    """Immutable build configuration.

    Defaults reproduce the design document's golden build: a 4x4 coherent core driven by
    three comb lines on the 1545/1550/1555 nm grid, hybrid TFLN-on-SiN stack, 800 nm SiN
    strip, 250 nm DRC gap and 40 um minimum bend radius.
    """

    # Matrix and comb dimensions
    N: int = 4
    wavelengths_um: tuple[float, ...] = (1.545, 1.550, 1.555)
    alpha_scale: float = 0.45
    seed: int = 7
    #: Target matrix family. ``shared_hadamard`` gives one shared real orthogonal
    #: matrix with balanced columns for every comb line (Sylvester H4/2 for N=4,
    #: matching the 2x2 precedent); ``random`` keeps the old seed-driven matrices.
    target_mode: str = "shared_hadamard"

    # Hybrid TFLN-on-SiN stack (um)
    fiber_pitch: float = 127.0
    t_sin: float = 0.300
    t_gap: float = 0.050
    t_tfln: float = 0.300
    n_sio2: float = 1.444
    n_sin: float = 1.980
    n_tfln_o: float = 2.211
    n_tfln_e: float = 2.138
    wg_width: float = 0.800

    # Freeform design region (um)
    design_lx: float = 18.0
    design_ly: float = 20.0
    port_pitch: float = 4.0
    # Clear region required beyond the outer port centre: the bank's port row and
    # the surrogate fill rows that meet it have to sit inside the design region.
    port_edge_margin_um: float = 2.0
    stub_len: float = 1.5
    # Furthest an access stub may run into the design region. The surrogate is a random
    # fill and needs several microns; an ingested Tidy3D core must present material at its
    # ports, so a multi-micron lead there is a design failure, not a rescue.
    stub_landing_max_um: float = 6.0
    stub_landing_em_max_um: float = 0.6
    # Port pads: the build fills the raw density in front of a port the pattern does not
    # reach, so an ingested core is connected at every port and the freeform width rule
    # holds there. The step-43 core's OUT_1 stopped 60 nm inside its footprint and left a
    # 114.5 nm neck; a 0.3 um pad with a 0.02 um margin and one freeform feature of
    # taper either side of the port line clears it (0.2520 um).
    port_pad_depth_um: float = 0.30
    port_pad_margin_um: float = 0.02
    dl_opt: float = 0.040
    feature_sigma_um: float = 0.500
    core_loss_db: float = 0.35

    # Foundry DRC (um)
    drc_min_width: float = 0.800
    drc_min_gap: float = 0.250
    drc_min_feature: float = 0.140
    drc_min_radius: float = 40.0
    drc_tolerance_um2: float = 0.01
    drc_defect_threshold_um2: float = 0.2
    drc_freeform_um: float = 0.14  # minimum feature of the inverse-designed core

    # GDS layer map
    layers: dict[str, tuple[int, int]] = field(default_factory=lambda: dict(DEFAULT_LAYERS))

    # Electro-optic and link parameters
    v_pi_l: float = 2.5
    mod_length_mm: float = 5.0
    mod_insertion_db: float = 1.5
    waveguide_loss_db_cm: float = 0.3
    responsivity: float = 0.85
    # --- Photodiode baseline -------------------------------------------------
    # Rough material and geometry card for the on-die Ge photodiode, used by
    # ``photodiode.baseline`` and the Verilog-A photodiode module. The drawn absorber
    # is 14 x 4.8 um; its thickness is not drawn and the values below are baselines,
    # not foundry data or measurements.
    pd_alpha_per_cm: float = 2500.0        # Ge absorption coefficient at 1550 nm
    pd_coupling_efficiency: float = 0.80   # waveguide -> Ge absorber coupling
    pd_ge_eps_r: float = 16.0              # relative permittivity of Ge
    pd_ge_thickness_um: float = 0.50       # intrinsic Ge thickness, d_eff at the baseline bias
    pd_pad_capacitance_ff: float = 6.0     # metal pad and contact capacitance
    pd_bulk_dark_a_cm2: float = 0.010      # bulk dark current density
    pd_perimeter_dark_a_cm: float = 1.0e-5  # sidewall dark current per unit perimeter
    pd_bias_v: float = -1.0                # baseline reverse bias
    pd_load_ohm: float = 50.0              # reference load for the RC bandwidth estimate
    taper_loss_db: float = 0.08
    mux_loss_db: float = 0.60
    hybrid_excess_db: float = 0.20
    lo_boost_db: float = 6.0
    ring_radius_um: float = 12.0
    ring_q: float = 263.0
    #: Per-ring radius offsets from ``ring_radius_um``, one per comb line. Each
    #: ring's wide-band Meep fit set its first radius; a fresh 16 px/um trial at
    #: that radius measured the remaining detuning and the wavelength-versus-radius
    #: slope. Rings 0/1/2: fresh fits 1544.915/1549.853/1554.796 nm at
    #: 12.033771/12.080643/12.127223 um, slopes 106.3/106.2/105.8 nm/um, so the
    #: offsets move each radius onto its comb line (12.034568/12.081818/12.129153 um).
    #: A second ring 1 trial at 12.082028 um fitted 1550.022 nm (+22.4 pm); the
    #: same 106.2 nm/um slope moved its offset by -0.211 nm. A verification trial
    #: at 12.081818 um fitted 1549.994 nm (-5.6 pm, Q 248.92). Verification trials
    #: at the final radii also fitted 1545.015 nm (+15.3 pm, Q 251.84) for ring 0
    #: and 1555.000 nm (+0.3 pm, Q 245.98) for ring 2, all within 20 pm.
    ring_radius_offsets_nm: tuple[float, ...] = (
        34.56792609647685,
        81.81765254484789,
        129.152561731944,
    )

    # System model
    baud_ghz: float = 25.0
    laser_mw_per_line: float = 4.0
    laser_wpe: float = 0.20
    tia_noise_pa_sqrt_hz: float = 12.0
    rin_db_hz: float = -145.0
    temperature_k: float = 300.0
    #: Power the design spends on one TiN trimmer. The layout draws the heaters at nominal
    #: geometry and never reads this; the energy model charges it and the variation margin
    #: judges yield against it, so the power table and the margin cannot disagree about what
    #: a trimmer is allowed to burn. The π-per-mW efficiency is a separate assumption and
    #: lives in the process card.
    trim_budget_mw: float = 2.5

    # --- Co-packaged optical link (CPO) --------------------------------------
    # One-way loss of each segment of the in-package path between the host GPU's optical
    # chiplet and this chip's ports, in dB. These are package assumptions, not measured
    # links: no connector, fibre array or chiplet has been built, so `pta cpo` records each
    # one with source:assumption instead of presenting them as a chosen part.
    cpo_tx_coupling_db: float = 1.5  # package light source -> package waveguide
    cpo_package_path_db: float = 0.6  # in-package waveguide/fibre route, per path
    cpo_rx_coupling_db: float = 1.2  # package -> PTA edge coupler

    #: Temperature the photonics sits at in the package, in C. ``temperature_k`` is the
    #: model's nominal point; this is the operating point ``pta cpo`` budgets the mux
    #: trimmers against, so "can the PTA sit next to a hot GPU" is a number the CLI prints
    #: rather than an argument. A hot-package design point, not a measurement: a thermal
    #: stand-off is assumed to land the optics here while the host die runs hotter.
    optics_temperature_c: float = 65.0

    #: What one pi of phase is expected to cost on a real TiN heater over this ring, in mW.
    #: ``variation.HEATER_MW_PER_PI`` (2.5 mW) is the model's nominal; this is the placeholder
    #: for a device nobody has measured. ``pta cpo`` reports the mux trim reach at both, so the
    #: quoted figure is not the rosy one. Replace it when a heater is characterised.
    heater_mw_per_pi_design: float = 25.0

    # Output
    artifacts_dir: Path = Path("artifacts")

    # -- derived quantities ---------------------------------------------------

    @property
    def K(self) -> int:
        return len(self.wavelengths_um)

    @property
    def freqs_hz(self) -> np.ndarray:
        return C_0 / np.asarray(self.wavelengths_um, dtype=float) / 1e-6

    @property
    def freqs_thz(self) -> np.ndarray:
        return C_0 / np.asarray(self.wavelengths_um, dtype=float) * 1e-6 / 1e12

    @property
    def v_pi(self) -> float:
        """Half-wave voltage of the full-length push-pull MZM (V)."""
        return self.v_pi_l / self.mod_length_mm * 10.0

    @property
    def phi_ref(self) -> np.ndarray:
        """Reference phase accumulated across the core at each comb line (rad)."""
        n_eff = 0.5 * (self.n_sin + self.n_tfln_o)
        return 2.0 * np.pi * n_eff / np.asarray(self.wavelengths_um) * self.design_lx

    @property
    def n_eff(self) -> float:
        return 0.5 * (self.n_sin + self.n_tfln_o)

    @property
    def lane_pitch(self) -> float:
        """Vertical pitch between adjacent input lanes (MZM stack + routing channel)."""
        return self.K * self.fiber_pitch + 250.0

    @property
    def cpo_one_way_loss_db(self) -> float:
        """Total one-way loss of the co-packaged path, dB.

        Read by :mod:`pta.cpo` only. ``metrics.link_parameters`` leaves the package at zero
        so the golden metrics describe the chip and not a package that does not exist yet.
        """
        return self.cpo_tx_coupling_db + self.cpo_package_path_db + self.cpo_rx_coupling_db

    @property
    def mod_length_um(self) -> float:
        return self.mod_length_mm * 1000.0

    @property
    def nx(self) -> int:
        return int(round(self.design_lx / self.dl_opt))

    @property
    def ny(self) -> int:
        return int(round(self.design_ly / self.dl_opt))

    def layer(self, name: str) -> tuple[int, int]:
        try:
            return tuple(self.layers[name])  # type: ignore[return-value]
        except KeyError as exc:  # pragma: no cover - configuration error
            raise KeyError(f"layer {name!r} is not in the layer map: {sorted(self.layers)}") from exc

    def port_y(self, index: int, count: int | None = None) -> float:
        """Vertical coordinate of port ``index`` in a centred row of ``count`` ports."""
        count = self.N if count is None else count
        return (index - (count - 1) / 2.0) * self.port_pitch

    def path(self, artifact: str) -> Path:
        """Resolve a well-known artifact name and make sure its directory exists."""
        directory = Path(self.artifacts_dir)
        directory.mkdir(parents=True, exist_ok=True)
        return directory / ARTIFACTS[artifact]

    def validate(self) -> None:
        """Raise ``ValueError`` if the configuration is not physically buildable."""
        if not isinstance(self.N, int) or isinstance(self.N, bool):
            raise ValueError("N must be an integer")
        if self.N < 1:
            raise ValueError("N must be >= 1")
        if self.K < 1:
            raise ValueError("at least one comb wavelength is required")
        if self.target_mode not in ("shared_hadamard", "random"):
            raise ValueError("target_mode must be 'shared_hadamard' or 'random'")
        if self.drc_min_width > self.wg_width + 1e-9:
            raise ValueError("drc_min_width must not exceed the waveguide width")
        if self.port_pad_depth_um < 0.0 or self.port_pad_margin_um < 0.0:
            raise ValueError("port pad depth and margin must not be negative")
        if self.port_edge_margin_um <= 0.0:
            raise ValueError("port_edge_margin_um must be positive")
        if self.trim_budget_mw <= 0.0:
            raise ValueError("trim_budget_mw must be positive")
        if self.optics_temperature_c <= -273.15:
            raise ValueError("optics_temperature_c must be above absolute zero")
        if self.heater_mw_per_pi_design <= 0.0:
            raise ValueError("heater_mw_per_pi_design must be positive")

    def with_overrides(self, **changes: Any) -> "AcceleratorConfig":
        """Return a copy with validated overrides applied."""
        clean: dict[str, Any] = {}
        for key, value in changes.items():
            if value is None:
                continue
            if key in ("wavelengths_um", "ring_radius_offsets_nm"):
                value = tuple(float(w) for w in value)
            if key == "layers":
                value = {k: tuple(v) for k, v in value.items()}
            if key == "artifacts_dir":
                value = Path(value)
            clean[key] = value
        return replace(self, **clean)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, Path):
                value = str(value)
            elif isinstance(value, tuple):
                value = list(value)
            elif isinstance(value, dict):
                value = {k: list(v) for k, v in value.items()}
            out[item.name] = value
        return out

    def save(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Write the config to ``path`` without disturbing a hand-edited file.

        A file that already holds these values is not written at all, so saving the curated
        ``configs/pta.yaml`` leaves it byte-for-byte unchanged. A file whose values differ
        is refused rather than rewritten: the file is curated text, and replacing it would
        drop its comments and formatting. Pass ``overwrite=True`` to replace it with a
        plain dump anyway.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        desired = self.to_dict()
        if path.exists() and not overwrite:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            if not isinstance(loaded, dict):
                raise ValueError(f"{path} must contain a YAML mapping")
            if loaded == desired:
                return path
            changed = sorted(k for k in desired if k not in loaded or loaded[k] != desired[k])
            stale = sorted(set(loaded) - set(desired))
            detail = [f"values differ for {', '.join(changed)}"] if changed else []
            if stale:
                detail.append(f"unknown keys {', '.join(stale)}")
            raise FileExistsError(
                f"{path}: {'; '.join(detail)}; pass overwrite=True to replace a hand-edited file"
            )
        # newline="\n": configs/pta.yaml is tracked, and Windows text mode would otherwise
        # rewrite it to CRLF and show a whole-file diff that changes nothing.
        path.write_text(
            yaml.safe_dump(desired, sort_keys=False), encoding="utf-8", newline="\n"
        )
        return path


def load_config(path: str | Path | None = None, **overrides: Any) -> AcceleratorConfig:
    """Load a YAML config (optional) and apply keyword overrides."""
    values: dict[str, Any] = {}
    if path is not None:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"config file not found: {path}")
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"{path} must contain a YAML mapping")
        values.update(loaded)

    known = {item.name for item in fields(AcceleratorConfig)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown configuration keys: {sorted(unknown)}")

    config = AcceleratorConfig(**values)
    if overrides:
        config = config.with_overrides(**overrides)
    config.validate()
    return config
