# Compact-model contract: ports, parameters, conventions

This is the interface specification for any model of the accelerator that is not the Python
pipeline — a Verilog-A module, an S-parameter block, or a hand-written netlist. It states
what the existing S-matrix tables already mean, so a second model can be checked against
them instead of re-deriving the conventions.

`pta veriloga` writes `pta_chip_network_l*`, `pta_homodyne_hybrid`, `pta_mzm` and `pta_photodiode` into
`artifacts/veriloga/` from the numbers below, so the modules are generated from the same
config the pipeline solves, rather than transcribed by hand. They are OSDI sources:
`openvaf <module>.va` compiles one to a shared library and ngspice loads it with `pre_osdi`.
`tests/test_veriloga_smoke.py` compiles all four, simulates the hybrid through
`tests/veriloga_smoke.sp`, and simulates the 24-port network from a generated netlist (one
`COMB_SIG_IN` pair driven, every other input pair grounded, `PD_*` left open) against
`chip_smatrix.npz`; `tests/test_veriloga.py` separately checks the emitted numbers against
`smodels` and the same `npz` with a Python evaluator. The network modules force only the
`PD_*` nodes (the detectors terminate them) and read the `COMB_*_IN` nodes, so a netlist
drives the inputs and grounds the ones it leaves idle. Where the build has no data
yet (electrical terminals, bandwidth, thermal dynamics) this document says so rather than
inventing a parameter.

Source of truth for every number below: `src/pta/config.py` (`AcceleratorConfig`),
`src/pta/layout.py`, `src/pta/blocks.py`, `src/pta/smodels.py`, `src/pta/core.py`,
`src/pta/io.py`, `src/pta/verify.py`. If this document and the code disagree, the code is
right and this document is stale. §9 is the shortest path from the generated sources to a
simulated module; §10 covers changes.

---

## 1. What a model has to reproduce

The build's contract is a set of complex S-matrices on the comb grid, plus a link budget:

| Artifact | Shape | Meaning |
|---|---|---|
| `chip_smatrix.npz` | `(K, P, P)`, `P = 24` | full chip, `[line, out, in]`, port names in `ports` |
| `core_smatrix.npz` | `(K, 2N, 2N)`, `N = 4` | freeform core alone, port order `IN_0..IN_{N-1}, OUT_0..OUT_{N-1}` |
| `layout_manifest.json` | — | per-block ports, centers, directions, model class, status |
| `metrics.json` | — | TOPS, wall-plug power, SNR, ENOB from the same config |
| `verification.json` | — | per-line measured vs ideal MVM, lane and LO phases |

A replacement model is correct when, driven at the same evaluation points, it reproduces
these numbers within the tolerances in §8. It is not free to change port names, port order,
reference planes or sign conventions.

---

## 2. Port table (chip level, `P = 24`)

Every port is an **optical** port on the 800 nm SiN strip: single mode, TE, `width = 0.800 µm`,
SiN core 0.300 µm thick, 0.050 µm gap to the 0.300 µm bonded TFLN slab. Amplitude units are
`√W` (see §3). `direction` is the angle of power *entering* the chip, in degrees (PhotonForge
`Port.input_direction`): `0` = travelling `+x`, `180` = travelling `−x`.

| Port name | Count | Block port | Reference plane (µm, chip frame) | Direction | Domain |
|---|---|---|---|---|---|
| `COMB_SIG_IN_{i}_{k}` | `N·K = 12` | `MZM_L{i}_C{k}.OPT_IN` | `(0, lane_y − (k − (K−1)/2)·127)` | 0 | optical in |
| `COMB_LO_IN_{i}` | `N = 4` | `HOMODYNE_HYBRID_L{i}.LO_IN` | `(hybrid_x + 70, lane_y − 6 − 80)` | 180 | optical in |
| `PD_POS_{i}` | `N = 4` | `HOMODYNE_HYBRID_L{i}.PD_POS` | `(hybrid_x + 70, lane_y + 6)` | 180 | optical out |
| `PD_NEG_{i}` | `N = 4` | `HOMODYNE_HYBRID_L{i}.PD_NEG` | `(hybrid_x + 70, lane_y − 6)` | 180 | optical out |

with `i = 0..N−1` (lane, i.e. matrix row/column index), `k = 0..K−1` (comb line),
`lane_y = (i − (N−1)/2) · lane_pitch`, `lane_pitch = K·127 + 250 = 631 µm`, `hybrid_x = 11 749.0 µm`
in the checked-in golden build (read `layout_manifest.json → floorplan_um`; `hybrid_x` is
computed from lengths, not fixed).

`COMB_LO_IN_{i}` is now 70 µm inboard of the right die edge, not the hybrid's own port:
`ROUTE_LO_L{i}` is an edge route that leaves the right edge 80 µm below the hybrid, hairpins
under it and enters the hybrid's `LO_IN` from the left, so an edge fibre array can launch the
LO comb. The mode stays in the SiN strip and the route has the same loss and phase model as
every other route. The extra 70 µm is the detector pad row: the on-die photodiodes and their
40 µm pads sit right of the hybrid's PD plane, and the right edge moved out to hold them.

`PD_POS_{i}` and `PD_NEG_{i}` are the on-die detector planes: each port lands on a photodiode
drawn inside its `HOMODYNE_HYBRID_L{i}` cell, and the bench reads the detector pad, not a
fibre. Their coordinates did not move; the chip no longer needs a right-edge optic at their
12 µm pair pitch.

Checked against `artifacts/layout_manifest.json` of the golden build: `P = 24`, all 24 names as
above, `COMB_SIG_IN_0_0` at `(0, −819.5)`, `COMB_LO_IN_0` at `(11 889.0, −1032.5)`,
`PD_POS_0` at `(11 819.0, −940.5)`, `PD_NEG_0` at `(11 819.0, −952.5)`, 21 blocks
(12 MZM, 4 mux, 4 hybrids, 1 core), 24 routes in `connections` (12 MZM to mux, 4 mux to
core, 4 core to hybrid, 4 LO edge routes), 80 terminals (72 drive and heater pads plus 8
detector pads).

Modulator rows descend with `k` inside a lane (`mzm_y = lane_y − (k − (K−1)/2)·127`), because
the mux drops descend with `k`. A model that assumes ascending rows will invert the channel
map.

**Reference plane definition.** A port plane is the drawn port centre, perpendicular to the
propagation direction, with the incident field normalized to unit amplitude at that plane.
Nothing between the chip edge and that port is part of the chip model: fibre coupling, the
off-chip comb source and the off-chip LO are boundary conditions, not parameters.

---

## 2.1 Electrical interface the host must provide

§2 is what the chip presents optically. This subsection is the other side of the boundary:
what a host die — grxgpu, until its interface list exists — has to drive and read for this
build to work as modelled. **None of it is in the netlist.** `chip_smatrix.npz` is optical
only (`P = 24`) and no electrical artifact is emitted; the GDS does carry the pads for the
drive, trimmers and on-die photodiodes, drawn on RF metal `(12,0)` and TiN `(10,0)` and named in
`layout_manifest.json → terminals` (§6), but none of them is simulated, no impedance is
extracted and no bond pattern exists. §7 lists the physics that is missing.

Every value below is either read from `configs/pta.yaml` or the link model in `metrics.py`,
and therefore carries the same "model, not measurement" status as the rest of this document,
or it is marked **TBD** because it belongs to the host and the host is unspecified. A `TBD`
here is a question for the grxgpu interface, not a placeholder to fill with a plausible
number. They are collected as **§2.1.6**, the checklist that closes this contract in one
pass.

### 2.1.1 MZM drive — 12 differential pairs

| Parameter | Value | Where |
|---|---|---|
| Pairs | 12 = `N·K` (4 lanes × 3 comb lines), one per `MZM_L{i}_C{k}` | §2 |
| `V_π` | 5.0 V = `v_pi_l` 2.5 V·cm / `mod_length_mm` 5.0 × 10 | `cfg.v_pi` |
| Null | `V_drive = 0`, `E_out/E_in = sin(π·V_drive/(2V_π))` | §6, `smodels.mzm_transfer` |
| Operand map | `V_drive = (2V_π/π)·arcsin x`, `x ∈ [−1, 1]` | `weights.drive_voltages` |
| Peak differential | ±5.0 V (`x = ±1`), i.e. 10 V peak-to-peak | same |
| Slope at null | 3.18 V per unit `x` (`2V_π/π`); the map is not linear | derived |
| RF power in the model | 1.75 V rms per pair (`0.35·V_π`) → 61 mW into 50 Ω, 0.735 W for 12 | `metrics.evaluate` |
| Reference impedance | 50 Ω single-ended on each terminal | `rf_termination_ohm`, `metrics.LinkParameters` |
| Electrode | 5 mm GSG travelling wave, 6 µm signal / 12 µm grounds at ±18 µm | §5.2 |
| Sample rate | 25 GS/s per pair (25 GBd, 40 ps per symbol), all 12 on the same symbol | `baud_ghz` |
| DAC resolution | **TBD** — no `dac_bits` field exists; 0.8 pJ/symbol of DAC conversion is charged | — |
| Skew between pairs | **TBD** — no timing model exists | — |
| Modulator bandwidth, chirp | **TBD** — not modelled (§7), so nothing here bounds the host's rise time | — |
| Electrode impedance and termination | **TBD** — 50 Ω is the model's reference, not an extracted line | — |
| Driver | none in this repository; if the host cannot swing 10 V pp differentially, an external driver is required | §7 |

The drive the host must produce is the bipolar one in the table: `V_drive = 0` at `x = 0`,
rising to `±V_π` at `x = ±1`, with no bias term added under it. `weights.drive_voltages`
is that map and `tests/test_weights.py` checks it inverts, so a host whose DAC code is
linear in volts needs the inverse sine in its own digital path; otherwise the `x` it
thinks it sent is not the `x` the link model scores.

The layout evaluates the MZM once, at `V = V_π`, so `sin(πV/(2V_π)) = 1` and the modulator
contributes only its loss and phase (`layout.build_chip`, `smodels.mzm_transfer`). That
keeps one S-matrix valid for every input vector, which is what the solve needs. It is an
evaluation point, not a bias the host reproduces, and it is not a second drive convention:
at `V = V_π` the arcsin map above sits at `x = +1`, so the solved point is one end of the
host's range, not its centre. The two uses agree only in sharing one `V_π`.

Nothing here models a quadrature bias with an RF swing on top. That is the same single
evaluation point §5.2 records; a host that holds a DC bias and superimposes the swing has no
counterpart in the tree.

### 2.1.2 Detection — 4 balanced pairs

| Parameter | Value | Where |
|---|---|---|
| Optical ports | 8: `PD_POS_{i}` and `PD_NEG_{i}`, `i = 0..N−1`, 12 µm pitch; on-die detector planes, not fibre ports | §2, §5.4 |
| Photodiodes | **Drawn** as on-die absorber cells inside each `HOMODYNE_HYBRID_L{i}` cell: an absorber on layer `(22,0)` behind each PD port, with a top-metal contact. Baseline model in §5.8; not a solved or measured device | §6, §5.8 |
| Detector pads | **Drawn** — one pad per photodiode (`PD_POS_{i}`, `PD_NEG_{i}`) on RF metal `(12,0)`, led from the absorber contact; the POS pad sits above and the NEG pad below its lane centreline, so the pair clears itself and the right die edge moves out to hold the row | §6 |
| Pairs | 4, one per lane, read differentially | §4 |
| Photocurrent | `y = R(\|E_pos\|² − \|E_neg\|²) = 2R·Re(E_sig·E_LO*)` | §4 |
| Responsivity | 0.85 A/W | `configs/pta.yaml` |
| CMRR | 25 dB, an assumption | `metrics.LinkParameters` |
| LO level | `lo_boost_db` = +6 dB per line above the signal | §5.7 |
| Detector bandwidth | `0.75·symbol_rate` = 18.75 GHz, an assumption | `metrics.evaluate` |
| TIA noise | 12 pA/√Hz input-referred | `tia_noise_pa_sqrt_hz` |
| RIN | −145 dB/Hz | `rin_db_hz` |
| ADC rate | 25 GS/s if one sample per symbol | `baud_ghz` |
| ADC resolution | **TBD** — the 7.68-bit ENOB is the golden build's link-model result, not a converter spec | §8 |
| Conversion energy | 1.2 pJ/symbol ADC + 0.8 pJ/symbol DAC, one combined assumption | `electrical_pj_per_symbol` |
| TIA gain, bandwidth, output common mode | **TBD** — there is no TIA transfer function anywhere (§7) | — |
| Line separation | **TBD** — see below | — |
| Detector device: `responsivity_source`, `junction_capacitance`, `dark_current`, `reverse_bias` | **TBD** — four `null` rows in `host_interface.json → tbd`: the diode is drawn with a baseline model (§5.8), with no solved device behind those four numbers (§6) | §2.1.2, §6 |

Each pair carries all `K = 3` comb lines at once: every mux drops onto the same bus and the
hybrid sums them. The link model reads one photocurrent per `(lane, line)` — 12 electrical
channels out of 4 optical pairs — so something has to separate the three wavelengths before
the ADC, and neither the chip nor this repository decides what. Per-line filters ahead of a
single converter and `K` converters on the same pair are both consistent with the numbers
here; the choice is the host's.

**What the on-die diode would fill.** The photodiode is drawn and its pad is bondable. A
baseline approximation (§5.8) fills rough values from the drawn geometry, but four rows
stay `null` in `host_interface.json → tbd` rather than being reported as measured or solved
device data: `responsivity_source` (0.85 A/W is a config constant; the baseline estimate is
not a measured coupling efficiency or a solve), `junction_capacitance` (the baseline C_j is
constant at the bias and `detector_bandwidth_ghz` stays the `0.75·symbol_rate` assumption),
`dark_current` (the baseline is a bulk-plus-perimeter estimate; the receiver is
shot-limited by the LO, not by a diode) and `reverse_bias` (the baseline uses a fixed bias;
the photocurrent expression has no voltage dependence). They are what the drawn diode still
has to state before its `PD_POS`/`PD_NEG` pads can carry a photocurrent the model believes;
until then the detection side is the link model's, not a device's.

### 2.1.3 Trimmer control — 36 heaters

| Parameter | Value | Where |
|---|---|---|
| Channels | 36 = `2NK + 3N` | `metrics.evaluate`, `heater_count` |
| Breakdown | 12 mux-ring, 4 hybrid LO-arm, 20 route lead-in | `layout.build_chip` draws `NK + N + N(K+2)` shapes on `(10,0)` |
| Power per channel | `trim_budget_mw` = 2.5 mW | `configs/pta.yaml` |
| Total | 90 mW (`power_w.thermal_tuning` = 0.09 W) | `metrics.json` |
| Efficiency | π per 2.5 mW nominal, 5 % 1σ — an assumption | `variation.HEATER_MW_PER_PI` |
| Settling time, crosstalk | **TBD** — no thermal transient or crosstalk model (§7) | — |
| Drive form, range, resolution | **TBD** — a heater is drawn at nominal geometry and never sized from a measured π-per-mW (§5.3, §6) | — |
| Bus and register map | **TBD** — the pads are drawn, but no bus or register map exists | `terminals` in the layout manifest, §6 |
| Static or dynamic | static in every model; there is no dithering or lock loop | `verify.lane_trim` |

The trim values are not a table in the build, they come from a startup sequence:
`verify.lane_trim` drives one lane at a time and trims it until the field reaching the core
matches the sign of the target in a reference output row, and the LO arm is locked to lane
0's pilot per line and output (§4). The host therefore has to run that calibration against
its own photocurrents. The chip offers no monitor photodiodes, no taps and no status
outputs, so the only observables are the four `PD` pairs the MVM itself uses.

### 2.1.4 Counts the host has to cover

| Resource | This build (`N = 4`, `K = 3`, 25 GBd) | Model's next point (`N = 16`, `K = 8`, 40 GBd) |
|---|---|---|
| Optical ports on the chip | 24 (12 signal in, 4 LO in, 8 PD out) | 176 (128 signal in, 16 LO in, 32 PD out) |
| MZM drive pairs | 12 | 128 (`N·K`) |
| Balanced PD pairs | 4 | 16 (`N`) |
| Detector pads | 8 | 32 (`2N`) |
| Heater channels | 36 | 304 (`2NK + 3N`) |
| Symbols per second per pair | 25 G | 40 G |
| Efficiency at that point | 0.92 TOPS/W, model only | 5.19 TOPS/W, model only |

Optical power is not a host responsibility: 4 mW per line of signal comb, LO at +6 dB per
line, 1.2 W wall-plug at 20 % WPE (§5.7). The host's share of the power table is the RF
drive (0.735 W) and the DAC/ADC conversion (0.60 W); the thermal tuning is the chip's.

### 2.1.5 What this section deliberately leaves open

- The pads exist for the drive, the trimmers and the detectors: `layout.build_chip` draws one
  per channel of §2.1.1, §2.1.2 and §2.1.3 and names it in the layout manifest. No netlist
  does, none of them is simulated and none is packaged. §6 is the contract for them.
- There is no driver, TIA, ADC, clock or control bus in this repository, so every value in
  the `TBD` rows above has to come from the host's own specification.
- This contract says what the host must provide for the *modelled* chip. It does not
  establish that the optical side reaches those numbers: the core is still the analytic
  surrogate and the mux, MZM and hybrid are analytic fits (§7).
- When the grxgpu interface is known, the TBDs belong here, next to the optical port table
  they pair with — not in §5, which is the per-block photonic parameter set. The four
  detector rows of §2.1.2 are not host questions in the same sense: they describe the drawn
  placeholder diode, so they close when a solved diode replaces it, not when grxgpu answers.
- `pta host-interface` writes this subsection as `artifacts/host_interface.json` (schema
  `pta-host-interface/1`): every value is read from the configuration and the layout
  manifest, and each `TBD` row above is emitted as a `null` with its reason, so the file
  carries no number this section does not.

### 2.1.6 Closing the contract — what grxgpu has to answer

The `host_interface.json → tbd` rows are the whole of what is open. Each names a
`parameter`; answering it replaces that row's `null` with a value and its reason with a
source. They fall into four groups, so one conversation with the host side can close them.

**Pins and drive.**

| Question | Row | Answer shape |
|---|---|---|
| What impedance does the electrode present, and where is it terminated? | `electrode_impedance` | Ω, single-ended or differential, termination on die or in the host |
| Can the host swing the drive itself, or is an external driver needed? | `driver` | part/rail, or "none — host drives directly" |
| At what resolution is that drive set? | `dac_bits` | bits per operand, and whether the drive is differential |
| What rise time and bandwidth must the host stay inside? | `modulator_bandwidth` | Hz or ps, the driver's limit rather than the device's |
| What chirp may the host tolerate? | `modulator_chirp` | GHz/m·V or "unconstrained" |
| How much skew is allowed between the pairs? | `pair_skew` | ps across the pairs of one lane, and across lanes |

**Receiver chain.**

| Question | Row | Answer shape |
|---|---|---|
| What is the TIA's gain, bandwidth, output common mode and input noise? | `tia_transfer` | transimpedance Ω, Hz, V, pA/√Hz |
| What converter resolution reads the pair? | `adc_bits` | bits, and its full scale |
| How are the `K` lines separated before conversion? | `line_separation` | per-line filters ahead of one converter, or `K` converters on the pair |
| Does grxgpu supply the photodiodes? | `responsivity_source`, `junction_capacitance`, `dark_current`, `reverse_bias` | datasheet values if yes; if no, the four rows stay open until the drawn placeholder diode is solved (§6) |

**Thermal.**

| Question | Row | Answer shape |
|---|---|---|
| With what current and voltage is a heater driven? | `heater_drive` | mA and V at the pad, or a compliance limit |
| How fast may trim settle, and how much crosstalk is acceptable? | `heater_settling` | ms and mrad, per lane |
| Is there a bus, register map or bond pattern for the heaters? | `heater_bus` | daisy-chained vs one pad per heater, and the register layout |

**Not in `tbd`, but also unanswered:** `status.netlist` is `null`, because no netlist, pad
impedance or bond pattern exists — a pin assignment needs a bond diagram, which is a
mechanical answer rather than a row. The detector rows above are not host questions: the
host's diode datasheet closes them only if the detectors are off-die; otherwise they close
when one is drawn.

---

## 2.2 The co-packaged link to the host GPU

§2 is what the chip presents optically, §2.1 what the host must drive electrically. With a
chiplet partition the two meet through an **in-package** path instead of a fibre pigtail:
a light source on the package launches the signal and LO combs into the chip's edge, and the
balanced pairs of §2.1.2 sit on the chip.

**Only light crosses this path.** `COMB_SIG_IN_{i}_{k}` feeds `MZM_L{i}_C{k}.OPT_IN`, the
modulator's own optical input, so the comb arrives unmodulated and the operand crosses
separately on the twelve differential pairs of §2.1.1: no data is modulated here, and a
GPU-side transmitter is not part of this budget. The eight `PD` ports are the reverse
direction — light out of the hybrid, photocurrent in, on the die.

That path starts at the port plane, so it is not in `chip_smatrix.npz`; it is optical, so it
is not in `host_interface.json` either. It gets its own file.

| Segment | Config key | Source |
|---|---|---|
| Package light source to the package waveguide | `cpo_tx_coupling_db` | package assumption |
| In-package waveguide or fibre route, per path | `cpo_package_path_db` | package assumption |
| Package to the chip's edge coupler | `cpo_rx_coupling_db` | package assumption |

`pta cpo` writes `artifacts/cpo_link.json` (schema `pta-cpo-link/1`): those three segments,
the 24-lane port map (`COMB_SIG_IN_{i}_{k}`, `COMB_LO_IN_{i}`, `PD_POS_{i}`/`PD_NEG_{i}`),
the power reaching each signal and LO port, and the receiver cost. Every loss is read from
`configs/pta.yaml` and recorded with `source: "assumption"` — no connector, fibre array or
chiplet has been built, so these are placeholders for a package design, not vendor figures.

How much SNR a common-mode path costs is conditional, and the file reports the point it was
asked about. While the received LO sets the noise floor, the path costs *less* than its own
dB: the signal and the LO fall together, so the shot and RIN noise fall with them and SNR
follows the signal power alone. Once the laser is weak enough that the TIA's fixed floor
dominates, the same path costs *more* than its dB — the signal falls while that floor does
not — and the penalty tends to twice the path loss. At the golden launch power the first
regime holds; `tests/test_cpo.py` pins one build in each. The same file reports the
alternative: the receiver is
shot-limited, so `10^(L/10)` more laser per line buys the loss back and is charged into
wall-plug power.

The mux rings, not the modulator, are what heat moves, and the file prices that too:

| Quantity | Value | Where |
|---|---|---|
| Optics operating point | 65.0 °C | `optics_temperature_c` |
| Shift of a mux resonance | 10.6 pm/K = 0.002 linewidth/K | `dn_eff_per_k` and `n_g` |
| Trim power to hold a ring | 0.343 mW/nm | `tuning_power_mw` at π per 2.5 mW |
| Trim budget per ring | 2.5 mW | `trim_budget_mw` |
| Reach at that budget | 685 K | the rows above |
| Design heater, per ring | 25.0 mW/π | `heater_mw_per_pi_design` |
| Reach at the design heater | 68.5 K (÷ 10.0) | the rows above, divided |
| FSR of a mux ring | 14.6 nm | `variation.fsr_nm`, reported as `ring_fsr_nm` |
| Trim reach as a fraction of the FSR | 0.50 | `reach_fraction_of_fsr` |

`pta cpo` prints both reaches against the rise from the model's nominal point, so a package
question has an answer with units. Both are in the file because the first is a ceiling and
the second is the one to quote: the budget is divided by the model's π per 2.5 mW, which no
heater has been measured at, and `heater_mw_per_pi_design` is the placeholder for a real
device. A weaker heater divides the kelvin figure down one-for-one, so the design row is the
margin at the switch point — a small multiple of the rise, not an order of magnitude, which
makes the heater rather than the geometry the thing to prove. What the arithmetic does show
is that the geometry is not the obstacle: a resonance moves a fraction of a linewidth per
kelvin, far less than the spacing between the comb lines, so heat walks the channels
together and the per-ring trimmers chase it rather than losing it.

What this section does not claim: that such a package exists, that the segment losses are any
particular process's, that back-reflection, connector repeatability or polarisation is
modelled (none is), that the detectors stay on the chip (if the GPU chiplet carries them the
eight `PD` ports become a second optical path at the same loss), or that in-package thermal
crosstalk is bounded (there is no thermal model, §7). Those are the `tbd` rows in the
artifact, and the default configuration keeps the package out of `metrics.json` so the golden
build still describes the chip alone.

---

## 3. Units and amplitude normalization

| Quantity | Unit | Notes |
|---|---|---|
| Optical amplitude `a`, `b` | `√W` | `|a|²` is the power in W crossing the plane |
| S-matrix elements | dimensionless | `b_o = Σ_i S[o,i] a_i` |
| Wavelength `λ` | µm (config), nm (reports) | vacuum |
| Frequency | Hz (arrays), THz (reports) | `f = c/λ`, `c = 299 792 458 m/s` |
| Length | µm (layout, config lengths), mm (die) | `1 mm = 1000 µm` |
| Insertion / excess loss | dB, **positive = loss** | amplitude factor `10^(−dB/20)`, power factor `10^(−dB/10)` |
| Phase | rad | unwrapped, `+` with increasing propagation length |
| `V_π` | V | `v_pi_l` is stored in V·cm in the config; see §5 |
| Input vector `x` | dimensionless, `[−1, 1]` | applied as a signed MZM drive |
| Weights `W` | dimensionless, real signed | unit spectral norm, `‖W‖₂ = 1` |

Power convention: with unit incident amplitude at one input and matched loads elsewhere,
`|S[out,in]|²` is the fraction of that power leaving at `out`. Absolute power enters only
through the link budget (`laser_mw_per_line`, `lo_boost_db`).

### 3.1 Touchstone export

`pta touchstone` writes `artifacts/touchstone/pta_chip_line<k>_<λ>nm.s24p`, one file per comb
line, plus `touchstone_index.json`. It reads `chip_smatrix.npz` and needs no solve.

`pta bundle --touchstone` runs that export and packs the files into
`dist/pta_portal_bundle.zip` under `touchstone/`, so the hand-off to the simulator arrives
with the rest of the build; plain `pta bundle` and `pta all` still leave them out.

| Item | Value |
|---|---|
| Option line | `# Hz S RI R 1` |
| Reference resistance | **none** — `R 1` is a placeholder, the ports are optical |
| Element meaning | `S[i,j] = b_i/a_j`, a field-amplitude ratio with `\|a\|²` in W |
| Data order | frequency, then for driven input `j = 1..P`: `S[1,j] S[2,j] … S[P,j]` as real/imag pairs |
| Port order | the file header lists every name by index, matching `port_order` in the index |
| Lines per file | one comb line, because the lines are separate wavelengths, not a sweep |

The files carry a header that says all of this, including “NOT a 50 ohm electrical
interface”, so a simulator that assumes 50 Ω ports cannot mistake them for voltages and a
reviewer does not need this document to read them. Interpolation between the 1545 / 1550 /
1555 nm files is not supported: there is no dispersion model (§7).

---

## 4. Sign and phase conventions

These are the conventions the code actually uses; a replacement model must match them or it
will report a transposed channel, an inverted sign, or a conjugated kernel.

**Propagation phase.** `φ = +2π · n_eff · L / λ`, with `L` the physical length in µm and `λ`
the vacuum wavelength in µm. Used in `smodels.route_model`, `smodels.mzm_transfer` (full arm
length), the mux drop path (fixed 40 µm) and `cfg.phi_ref = 2π·n_eff·design_lx/λ` for the core.
The sign matters only relatively: a square-law detector is blind to a global phase, but lane
and output phases set the beat sign.

**S-matrix orientation.** Stored as `[line, out, in]` in `.npz`; keyed `(f"{in}@0",
f"{out}@0")` inside PhotonForge. The `@0` suffix is the spatial mode index (mode 0 only).
Reciprocity is `S = Sᵀ`, not `S[o,i] = S*[i,o]`: no conjugation anywhere in the tables.

**Weights and signs.** `W` is real and signed. A negative weight is a π optical phase from a
null-biased push-pull MZM (`E_out/E_in = sin(πV/(2V_π))`, odd in `V`), not a negative optical
amplitude. The core transmission is `T[k] = alpha_scale · 10^(−core_loss_db/20) · W[k] ·
exp(j(φ_ref[k] + δ))`, so the realized kernel is the target *shape* times a per-line scalar;
the scalar is calibrated away, the shape is the specification.

**Core block structure.** `S = [[0, T], [Tᵀ, 0]]` with `T[o,i] = transmission IN_i → OUT_o`.
The modeled loss multiplies `T` by `10^(−core_loss_db/20)` and the per-entry phase error
`δ` perturbs it, so the analytic surrogate's largest singular value sits slightly above
`alpha_scale` (about 0.451 for the default ±0.06 rad phase error, not 0.45); passivity is
the `‖S‖₂ ≤ 1` limit at every line, not equality to `alpha_scale`. Clipping a replacement
model's S-matrix after the fact is a contract violation, it must be passive as built.

**Hybrid.** `PD_POS = (SIG + LO)/√2`, `PD_NEG = (SIG − LO)/√2`, both scaled by
`10^(−hybrid_excess_db/20)`. Balanced detection then gives
`y = R(|E_pos|² − |E_neg|²) = 2R·Re(E_sig·E_LO*)`, so `y > 0` means `PD_POS` is brighter and
the beat phase is within ±90° of the LO. The model is symmetric (`S[PD_POS,SIG] =
S[SIG,PD_POS]`), and the `−1` sits only on `(LO_IN, PD_NEG)`.

**LO lock.** The hybrid's LO-arm heater is locked to lane 0's pilot: per line and output,
`phase = angle(pilot · conj(E_LO))` and the LO field is rotated by `+phase`. The pilot itself
is not rotated. After locking, every balanced photocurrent is real and positive for a positive
target element.

**Lane trim.** One scalar per lane and line, `exp(j(angle(W[i,0,k]) − angle(pilot_field)))`,
applied to the *input* field of that lane. One scalar suffices because the output-route phase
is common to all lanes and is absorbed by the LO lock. A model must apply trims on the input
side, per `(lane, line)`.

**Boundary conditions.** `COMB_SIG_IN` and `COMB_LO_IN` are driven; `PD_POS`/`PD_NEG` are
terminated in detectors (power exit, no reflection); the chip has no other optical ports, and
the route joints are ideal butt joints.

---

## 5. Per-block parameter set and evaluation points

Golden-build values from `configs/pta.yaml`. `N = 4`, `K = 3`, comb `1545 / 1550 / 1555 nm`,
`25 GBd`. Status values are the `status` field the layout manifest writes.

### 5.1 Waveguide route (`ROUTE_*`) — status `analytic`

| Parameter | Value | Unit |
|---|---|---|
| `wg_width` | 0.800 | µm |
| `n_eff` (phase model) | 2.0955 = ½(`n_sin` 1.980 + `n_tfln_o` 2.211) | — |
| `waveguide_loss_db_cm` | 0.30 | dB/cm |
| physical length | from `path.length()` per route | µm |
| heater | 2.4 µm wide TiN over 80 % of the 60 µm lead-in | µm |
| evaluation point | heater at nominal power, no phase target of its own | — |

Transfer: `10^(−0.30·L·1e-4/10) · exp(+j2π·n_eff·L/λ)`; 24 routes, none crossing.

**Known inconsistency, deliberately not hidden:** the phase model uses `n_eff = 2.0955`,
while the Tidy3D straight-guide fit gives a *group* index of `n_g = 2.186`. Those are
different quantities (phase index vs group index), so both can be right, but a broadband or
time-domain model must use the group index for delay and the phase index for phase, not one
for both. No dispersion model (`dn/dλ`) exists yet.

### 5.2 TFLN MZM (`MZM_L{i}_C{k}`) — status `analytic`

| Parameter | Value | Unit |
|---|---|---|
| `v_pi_l` | 2.5 | V·cm |
| `mod_length_mm` | 5.0 | mm |
| `V_π` | **5.0** = `v_pi_l/mod_length_mm·10` | V |
| `mod_insertion_db` | 1.50 | dB |
| `taper_loss_db` | 0.08 | dB |
| arm separation / 2 | 5.0 | µm |
| splitter slab | 12.0 wide × 30.0 long, 20 µm tapers | µm |
| GSG electrode | 6.0 signal, 12.0 grounds at ±18.0 | µm |
| electro-optic bandwidth | **not modelled** | — |

Evaluation point: **`V = V_π` on every MZM**, i.e. `sin(π·V/(2V_π)) = 1`, so the solved
S-matrix is the linear kernel and one layout serves every input vector. The operand is
applied to that matrix as a signed modulation depth during verification, with `x ∈ [−1, 1]`;
the drive itself swings about the null, `V_drive = (2V_π/π)·arcsin x` (§2.1.1).

Transfer: `sin(πV/(2V_π)) · 10^(−(mod_insertion+taper)/20) · exp(+j2π·n_eff·mod_length/λ)`,
with the full arm length as `L`. Three consequences a replacement model must not silently
"improve": the response is **frequency-flat** (no `S21`, no `RC`, no velocity mismatch), it is
**bias-independent** in `V_π`, and it has **no chirp parameter**. All three are v0.2 items, not
measurements.

**Phase constant.** `smodels.mzm_transfer` computes the arm phase as
`2π·n_eff·mod_length_um/(λ·1e-6)` with `λ` already in metres, which is ~4e16 rad for the
5 mm arms instead of the ideal `2π·n_eff·L/λ` (~4e4 rad) written here in §3. A double cannot
reduce an angle that large, so the sine of it depends on evaluation order; the phase is only
meaningful modulo 2π and the pipeline's value is the reference. `pta_mzm` reproduces that
constant so the module agrees with the chip S-matrix. Correcting the unit is a separate
change: it moves every chip phase and therefore the recorded MVM error.

### 5.3 Ring WDM mux (`WDM_MUX_L{i}`) — status `analytic`

| Parameter | Value | Unit |
|---|---|---|
| `ring_radius_um` | 12.0 | µm |
| ring radius, rings 0 / 1 / 2 | 12.035 / 12.082 / 12.129 | µm |
| radius offset, rings 0 / 1 / 2 | +34.6 / +81.8 / +129.2 | nm |
| `ring_q` | 263 | — |
| FWHM | `λ_c / Q` ≈ 5.8935 | nm |
| `mux_loss_db` | 0.60 | dB |
| ring–bus gap | `drc_min_gap + 0.05` = 0.300 | µm |
| drop path (phase) | 40.0 | µm |
| channel centers | `wavelengths_um[k]` | µm |
| drop port pitch | 40.0 | µm |
| heater | 16.8 × 2.4 µm TiN per ring | µm |

`ring_q` = 263 comes from the r16 (16 px/um) ring 0 wide-band Meep fit. It is likely
limited by the mesh resolution at r16, not a final physical Q. Higher-resolution checks
need about 64 GB of RAM, more than the 30 GiB server has, so 263 is a conservative
model value for now.

Three wide-band ring fits at r16 support that value. Ring 0, at the old setup radius
12.029932 µm, fitted 1544.5071 nm with Q = 263.01 and -492.9 pm detuning from 1545 nm.
Ring 1, at the old setup radius 12.074020 µm, fitted 1549.1496 nm with Q = 261.41 and
-850.4 pm detuning from 1550 nm. Ring 2, at the old setup radius 12.118145 µm, fitted
1553.8359 nm with Q = 260.59 and -1164.1 pm detuning from 1555 nm. The ring 1 and
ring 2 Q values are 0.6 % and 0.9 % below ring 0.

Fresh trials at the first config radii (12.033771, 12.080643 and 12.127223 µm) fitted
1544.9153 nm (Q 251.43), 1549.8529 nm (Q 248.37) and 1554.7960 nm (Q 245.32). Their
remaining detuning (-84.7, -147.1 and -204.0 pm) and the measured
wavelength-versus-radius slopes (106.3, 106.2 and 105.8 nm/µm) give extra radius of
0.797, 1.386 and 1.929 nm.

A second ring 1 trial at 12.082028 µm fitted 1550.0224 nm with Q = 249.08, which is
+22.4 pm from 1550 nm. The same 106.2 nm/µm slope gives an extra -0.211 nm, so ring 1
moves to 12.081818 µm. A verification trial at 12.081818 µm fitted 1549.9944 nm with
Q = 248.92, which is -5.6 pm from 1550 nm and inside the 20 pm limit. Verification
trials at the final ring 0 and ring 2 radii also pass: ring 0 at 12.034568 µm fitted
1545.0153 nm with Q = 251.84 (+15.3 pm from 1545 nm), and ring 2 at 12.129153 µm
fitted 1555.0003 nm with Q = 245.98 (+0.3 pm from 1555 nm). All three final radii
land within the 20 pm limit.

The rings do not all share the nominal 12.0 µm radius. Each ring sits on its comb line:
ring 0 (1545 nm) is 34.6 nm above nominal, ring 1 (1550 nm) is 81.8 nm above, and
ring 2 (1555 nm) is 129.2 nm above (radii 12.034568, 12.081818 and 12.129153 µm).
The through bus and the drop waveguide move with each ring, so every ring keeps the
0.300 µm gap to both the shared through bus and its own drop waveguide. The ring centers
and the drop-port y positions stay on the nominal 40 µm grid.

With an imported `mux_smatrix.npz`, the model uses only the drawn block's port subset:
`CH_IN_k -> BUS_OUT` at each comb line and its reciprocal transpose. Reflections, channel
to channel cross-coupling and the dropped guide's continuation terms are zero by
assumption, not measured zero; the artifact's `model_scope` and `em_block_report.json`
state this limit.

Add-drop response `1/(1 + 2j·Δλ/FWHM)` per channel, times the loss and the drop-path phase;
`CH_IN_k → BUS_OUT` and its transpose only (no through port in the model). Evaluation point:
**each ring trimmed onto its comb line at resonance**, charged `trim_budget_mw` per trimmer (§5.7). Thermal crosstalk
between neighbouring rings is **not modelled**; `ring_q` is fixed, so no bias-dependent `Q`.

### 5.4 180° hybrid (`HOMODYNE_HYBRID_L{i}`) — status `analytic`

| Parameter | Value | Unit |
|---|---|---|
| `hybrid_excess_db` | 0.20 | dB |
| splitting | `1/√2` per output, ideal | — |
| port pitch (SIG/LO, PD_POS/PD_NEG) | 12.0 | µm |
| length (port to port) | 140.0 | µm |
| LO-arm heater | 20.0 × 2.4 µm | µm |
| `LO` level | `lo_boost_db = +6.0` above the signal per line | dB |

Ideal 2×2: no imbalance, no wavelength dependence, no fabrication phase error. Evaluation point:
**LO lock** per line and output, as in §4.

### 5.5 Freeform core (`FREEFORM_CORE`) — status follows `core_backend`

| Parameter | Value | Unit |
|---|---|---|
| `design_lx × design_ly` | 18.0 × 20.0 | µm |
| `dl_opt` (pixel) | 0.040 | µm |
| grid | 450 × 500 | px |
| `port_pitch` | 4.0 | µm |
| `port_edge_margin_um` | 2.0 | µm |
| `stub_len` (access waveguide) | 1.5 | µm |
| stub landing limit | 6.0 analytic / 0.6 ingested | µm |
| port pad | 0.30 deep, 0.02 margin | µm |
| `alpha_scale` | 0.45 | — |
| `core_loss_db` | 0.35 | dB |
| analytic phase error | ±0.06 (uniform) | rad |
| reciprocity / passivity | `S = Sᵀ`, `‖S‖₂ ≤ 1` (about 0.451 analytic) | — |

Ports: `IN_0..IN_3` at `x = −(9 + 1.5) = −10.5`, `OUT_0..OUT_3` at `+10.5`, `y = (i − 1.5)·4.0`
= `−6, −2, +2, +6`. Evaluation point: none, the core is passive.

Status mapping, applied by `layout.core_status(core.backend)`:

| `core_backend` | block status | meaning |
|---|---|---|
| `analytic` | `analytic` | closed-form surrogate, no solve |
| `unknown` | `unverified` | legacy npz with no backend string: neither a solve nor a named model |
| `tidy3d`, `meep`, `fdtd` | `em_verified` | the S-matrix came from an electromagnetic solve |

So the manifest never files an unlabelled core as `analytic` or as `em_verified`. It still
carries the raw string in `core_backend`, plus `metrics.json → port_pads`. A model that needs
to know whether the kernel came from a solve reads `core_backend`, since a label is a summary
and the backend string is the fact. Statuses other than `em_verified` are not sign-off
material.

### 5.6 LO splitter (`LO_SPLITTER`, standalone) — status `analytic`

`1×N` MMI star coupler, 0.20 dB excess, equal amplitude `1/√N`, equal phase, `12 µm` leaf
pitch, `160 µm` long port to port. Delivered as a separate GDS and **not part of the chip**
in this revision (LO arrives per hybrid from off chip), so it is outside the chip netlist
boundary.

### 5.7 Link and receiver (model boundary, not a photonic block)

| Parameter | Value | Unit |
|---|---|---|
| `laser_mw_per_line` | 4.0 | mW |
| `laser_wpe` | 0.20 | — |
| `lo_boost_db` | 6.0 | dB |
| `responsivity` | 0.85 | A/W |
| `tia_noise_pa_sqrt_hz` | 12.0 | pA/√Hz |
| `rin_db_hz` | −145.0 | dB/Hz |
| `cmrr_db` | 25.0 | dB |
| `electrical_pj_per_symbol` | 2.0 (0.8 DAC + 1.2 ADC) | pJ/symbol |
| `baud_ghz` | 25.0 | GBd |
| `temperature_k` | 300 | K |
| `trim_budget_mw` | 2.5 per trimmer, `2NK + 3N = 36` heaters | mW |

The receiver is shot-noise limited with TIA and residual-RIN terms; `ENOB = (SNR_dB −
1.76)/6.02`. Detector bandwidth is `0.75·symbol_rate`, an assumption, not a measurement.

### 5.8 Photodiode baseline (`PD_POS_i`, `PD_NEG_i`) — status `baseline`

Each hybrid carries two on-die Ge photodiodes. Their drawn absorber is 14 µm long and
4.8 µm wide; the intrinsic Ge thickness is not drawn, so it is a baseline input in
`configs/pta.yaml`. The baseline model uses the rough bounding-box formulas below. It is
a local approximation, not a measured or solved device: the depletion width is fixed at
the baseline bias, and series resistance and electro-optic bandwidth are absent.

| Quantity | Baseline | Unit |
|---|---|---|
| Absorber length × width | 14.0 × 4.8 | µm |
| Intrinsic Ge thickness (d_eff at −1 V) | 0.50 | µm |
| Responsivity | 0.970 | A/W |
| Junction capacitance, total incl. pad | 25.04 | fF |
| Dark current, bulk + perimeter | 44.32 | nA |
| RC bandwidth at 50 Ω | 127.1 | GHz |
| ½CV² at −1 V | 12.52 | fJ |

The formulas are applied to the drawn geometry in `src/pta/photodiode.py`:

- Responsivity: `R = eta_c · qλ/(hc) · (1 − exp(−αL))`. With λ = 1.55 µm, α = 2500 cm⁻¹
  and coupling efficiency η_c = 0.8, the absorbed fraction is 0.970 and R = 0.970 A/W,
  inside the 0.8–1.1 A/W rule of thumb for a 15–20 µm C-band Ge absorber.
- Junction capacitance: `C_j = ε₀ε_Ge·(W·L)/d_eff + C_pad`. With ε_Ge = 16, d_eff = 0.5 µm
  and C_pad = 6 fF, the parallel-plate term is 19.04 fF and the total is 25.04 fF,
  inside the 10–30 fF high-speed target.
- Dark current: `I_dark = J_bulk·(W·L) + J_perim·2(W + L)`. With J_bulk = 0.010 A/cm² and
  J_perim = 1.0e−5 A/cm, bulk generation is 6.72 nA and the perimeter term is 37.6 nA,
  for 44.32 nA total at −1 V, inside the 10–100 nA rule of thumb.
- RC bandwidth and energy: `1/(2π·R_load·C_j)` with the 50 Ω reference load is 127.1 GHz;
  `½CV²` at the −1 V bias is 12.52 fJ per switching event, a charge term not added to the
  link power table.

The inputs live in `AcceleratorConfig` and `configs/pta.yaml`: `pd_alpha_per_cm`,
`pd_coupling_efficiency`, `pd_ge_eps_r`, `pd_ge_thickness_um`, `pd_pad_capacitance_ff`,
`pd_bulk_dark_a_cm2`, `pd_perimeter_dark_a_cm`, `pd_bias_v` and `pd_load_ohm`. The model
writes `host_interface.json → detection.photodiode` and the Verilog-A module
pta_photodiode emits `I(P,N) = responsivity·P_opt + i_dark + c_j·d/dt V(P,N)`, one
instance per photodiode. The four device rows in §2.1.2 stay null until a measurement or
a solved device model replaces the baseline.

---

## 6. Electrical and thermal terminals — **pads and nets drawn, no circuit**

The pads exist for the drive, the trimmers and the detectors; the electrical model does not.
`layout.build_chip` draws one pad per drive, heater and detector channel on the layer its
device already uses — RF metal `(12,0)` for the MZM electrodes and detector pads, TiN
`(10,0)` for the trimmers, each with a passivation opening on `(70,0)` — and records it in
`layout_manifest.json → terminals` with its name, centre, size and the device it is anchored
to. A pad is the same net as its device: it is either drawn over the device's own shape or
joined to it by a lead that starts inside that shape. So the heater layer's component count
is unchanged (36 merged layer-`(10,0)` shapes, one per trimmer). The RF pads sit on one row
above their modulator, and that row is the top edge of `bounds_um`: the die is 2.251 mm
tall, 56 um more than the drawn cell alone. Two rows either side of the centreline put the
C0 and C1 pads 1 um apart, which shorted their `RF_P` nets, so one row per line is the rule.

| Pad | Count | Layer | Anchored to |
|---|---|---|---|
| `RF_P_MZM_L{i}_C{k}`, `RF_N_MZM_L{i}_C{k}`, `RF_G_MZM_L{i}_C{k}` | 36 (12 triples) | `(12,0)` | signal trace, and both ground planes, of `MZM_L{i}_C{k}` |
| `PD_POS_{i}`, `PD_NEG_{i}` | 8 | `(12,0)` | top-metal contact on the on-die photodiode in `HOMODYNE_HYBRID_L{i}` |
| `HEAT_RING_L{i}_C{k}` | 12 | `(10,0)` | mux ring trimmer |
| `HEAT_LO_{i}` | 4 | `(10,0)` | hybrid LO-arm trimmer |
| `HEAT_ROUTE_MZM_L{i}_C{k}`, `HEAT_ROUTE_IN_{i}`, `HEAT_ROUTE_OUT_{i}` | 20 | `(10,0)` | the route's lead-in trimmer |

**Nets.** `layout_manifest.json → nets` says which pads are one electrical net, so wiring
can key on a net id instead of parsing pad names. One net per pad today — 12 `rf_signal`
(`RF_P_…` driven), 24 `rf_return` (`RF_N_…` and `RF_G_…`, the two ground planes of
that modulator, so neither is left floating), 8 `photocurrent` (`PD_POS_…` and
`PD_NEG_…` from the on-die photodiodes) and 36 `thermal` — each carrying the pad list, the
device it is anchored to and its role:

```
{"name": "NET_RF_P_MZM_L0_C0", "kind": "rf_signal", "pads": ["RF_P_MZM_L0_C0"],
 "device": "MZM_L0_C0", "role": "mzm_rf_p"}
```

The list is where a shared net belongs: a common ground tying several `rf_return` pads, or
a daisy-chained heater bus, would be one net with several `pads`, which is why the field is
a list and not a single name. Nothing merges today, because the build draws one pad per
drive and heater channel.

**On-die photodiodes and detector pads — drawn.** Each `HOMODYNE_HYBRID_L{i}` cell now
carries its balanced photodiode pair on the hybrid's two PD port planes: a 4 µm waveguide
stub, a 14 µm absorber on the photodiode layer `(22,0)` and a 10 × 6 µm top-metal contact
over the absorber. The layout leads each contact to a 40 µm pad on `(12,0)` with a 40 µm
passivation opening: `PD_POS_{i}` sits 30 µm above and `PD_NEG_{i}` 30 µm below its lane
centreline, so the two pads clear each other and the other lanes. That pad row pushes the
right die edge out by 70 µm, to `x = 11 889.0 µm`, and `COMB_LO_IN_{i}` moved with it. The
detector's net is the new `photocurrent` kind, and each `host_interface.json`
`detection.channels` entry names its drawn `terminal` (name, net, layer, centre, pad size).
The photodiode has a baseline model from the drawn geometry (§5.8), not a solved or
measured device; the four device rows of §2.1.2 stay `null` until a measurement or a solved
model replaces the baseline.

What is still missing: no S-parameter or impedance for any pad, no drive or thermal model,
and no bond pattern. `pta host-interface` reads the pads and the nets and writes the
contract of §2.1 as `artifacts/host_interface.json`, so a host binds to names and nets the
build draws rather than to block ports. Anything below remains the proposed contract for
the behaviour those pads will have; nothing here is currently simulated.

| Proposed terminal | Block | Quantity | Reference |
|---|---|---|---|
| `RF_P`, `RF_N` (or `RF` + `GND`) | MZM | differential drive voltage | electrode midpoint, 50 Ω |
| `HEAT_RING_{k}` | mux ring | heater power / temperature rise | heater pad, `trim_budget_mw` per trimmer |
| `HEAT_LO` | hybrid | phase-trim power | LO arm pad |
| `HEAT_LANE_{i}` | route | phase-trim power | lead-in pad |

**MZM drive convention — settled.** `RF_P` and `RF_N` are one differential pair and the drive
is `V_drive = V(RF_P) − V(RF_N)` in volts, with a 50 Ω single-ended reference impedance on
each terminal. The field transfer is `E_out/E_in = sin(π·V_drive/(2V_π))`
(`smodels.mzm_transfer`), so `V_drive = 0` is the null and the solved kernel is taken at
`V_drive = V_π`, where the sine is 1 — that is the `V = V_π` evaluation point of §5.2. An
operand `x ∈ [−1, 1]` is a drive of `x·V_π` about the null, giving the field `sin(πx/2)`:
odd, so the sign of the operand is a 0/π phase and no DC bias is needed. Element-level
validation drives `x = ±1` and must read `±1` from the module. `pta_mzm` is emitted with
this convention; the heaters below are not.

**Thermal.** Positive heater power increases the waveguide phase (thermo-optic `dn/dT > 0`),
with `π` phase per `2.5 mW` as the current nominal, not a measured efficiency; thermal time
constants and crosstalk are absent. No heater terminal is emitted until an efficiency is
measured and a netlist exists.

Two different numbers are involved and they are kept apart. The **efficiency** (`π` per
`2.5 mW`, with its 1σ in the process card) converts a detuning into trim power. The
**budget** (how much power one trimmer may burn) is a design choice, not a fab property, and
it is `trim_budget_mw` in `configs/pta.yaml`: the energy table charges it for every heater
and §12's yield is judged against it, so a change moves both together. The layout still draws
each heater at nominal geometry (1.4·`ring_radius_um` × 2.4 µm on the rings, 20 × 2.4 µm on
the LO arm, 0.8·lead-in × 2.4 µm on the lanes) and **does not** read the budget: turning a
budget into a heater length needs a measured `π`-per-mW and its length dependence, and
sizing polygons from a placeholder is exactly what this section refuses to do.

---

## 7. What is deliberately absent

A model must not present any of these as if the pipeline had them:

- optical bandwidth/dispersion (`dn/dλ`, ring dispersion, MZM `S21`), time-domain behaviour;
- electro-optic bandwidth, chirp, velocity mismatch, or bias-dependent `V_π`;
- thermal transients, thermal crosstalk, or a calibrated heater efficiency (mW per π);
- waveguide length-dependent loss separated from coupling loss: the Tidy3D straight guide
  reads 0.9299 over 20 µm, but that run launched a 2.5 µm mode source, and a mode solve of the
  same cross-section puts only ≈94 % of the guided flux inside a plane that narrow. The reading
  is therefore not separated from the launch: do not quote it as attenuation, and do not explain
  it as guide loss, until a wide-source run exists (see `tidy3d-validation.md` step 3 and
  `notebooks/straight_guide_width_sweep.ipynb`);
- detector bandwidth, TIA transfer function, ADC quantization: conversion is charged as one
  combined `electrical_pj_per_symbol` term (0.8 DAC + 1.2 ADC per symbol), and the reported
  ENOB is read off the link SNR, not from a quantizer;
- any EM-verified mux, MZM or hybrid: all three are analytic fits.

---

## 8. Validation anchors

A replacement model is acceptable when it reproduces these from the same config, in this
order of strictness:

| Anchor | Value | Tolerance | Where |
|---|---|---|---|
| Reciprocity `\|S − Sᵀ\|` | 0 | `< 1e-9` | `core.physics_report` |
| Passivity `‖S‖₂` | 0.45 nominal (about 0.451 analytic) | `≤ 1` | `core.physics_report` |
| Port names and order | §2 table | exact set, exact order | `chip_smatrix.npz → ports` |
| Signed MVM, worst line | 0.51 % (0.06 / 0.10 / 0.51) | `< 2 %` (gate), 10 % default | `verification.json` |
| ENOB | 7.68 bits | `> 4` | `metrics.json` |
| TOPS/W | 0.92 | model, not a measurement | `metrics.json` |
| Core off-diagonal blocks | `Tᵀ` | exact transpose | `core_smatrix.npz` |
| Phase slope, straight guide | `n_g = 2.186` over 20 µm | fit residual | `pta.validate_straight` |

The MVM check is the sensitive one: it exercises the whole chain (mux channel map, MZM sign,
core transpose, hybrid `±1`, lane trim, LO lock). A model that gets port order or the `−1` on
`PD_NEG` wrong passes the physics checks and fails this one.

---

## 9. Recipient quick start

The four modules are generated, never transcribed, so the shortest path from a checkout to
a simulated module is three commands:

```bash
python -m pta veriloga            # artifacts/veriloga/*.va
python -m pta veriloga --compile  # the same files, compiled, with the source hash recorded
ngspice -b netlist.sp             # netlist starts with `pre_osdi ...`
```

| Module | Instances | What it is |
|---|---|---|
| `pta_chip_network_l{0..K-1}` | one per comb line | that line's stored `S[PD_*, COMB_*]`, verbatim |
| `pta_homodyne_hybrid` | one per lane | `PD_POS = (SIG+LO)/√2`, `PD_NEG = (SIG−LO)/√2`, with `hybrid_excess_db` |
| `pta_mzm` | one per lane per line | push-pull sine drive, `V_drive = V(RF_P) − V(RF_N)`, `V_π` from the config |
| `pta_photodiode` | one per photodiode | baseline Ge absorber: `I(P,N) = R·P_opt + I_dark + C_j·d/dt V(P,N)` on the P/N pad pair (§5.8) |

**Compile on the machine that runs it.** `openvaf` writes an `.osdi` for its own platform,
so nothing here ships one; on Windows the system linker has to be reachable (`link.exe` on
`PATH`, `msvcrt.lib` on `LIB`). `ngspice` loads it with `pre_osdi <path>.osdi` before the
netlist is parsed, as `tests/veriloga_smoke.sp` does.

**Stale binaries.** An `.osdi` records nothing about the source it came from, so
`pta veriloga --compile` writes `veriloga/veriloga_build.json` beside the modules: the
sha256, size and build time of the source each binary was compiled from. Every later
`pta veriloga` -- and `pta bundle --veriloga`, which rewrites the same sources -- compares
that record with the `.va` files on disk and prints a `pta: warning:` per binary that no
longer matches, naming the hashes and the command to rebuild; it does not fail, because the
sources are the deliverable and the binaries are optional. A binary with no record counts as stale, since nothing ties it to a source. If
you compile by hand instead, the warning is expected — re-run `pta veriloga --compile`, or
delete the `.osdi`.

**Netlist contract.**

- Every optical port is the electrical node pair `<port>_re`/`<port>_im`, holding a complex
  field ratio at the port plane (`|a|²` in W). It is not a 50 Ω interface and must not be
  terminated as one; the node units are a placeholder, as `R 1` is in the Touchstone export.
- The network modules force only `PD_*`, because the photodiodes terminate them. Drive the
  `COMB_SIG_IN_i_k` and `COMB_LO_IN_i` pairs with sources, and ground every pair you do not
  drive: 0 V is an unexcited input, and an unconnected node is not the same thing.
- Instance the network module for the line you want; each carries one comb line's numbers
  and a matching `lambda_um` default. In the 24-port case that is `P = 24` node pairs.
- The reverse elements (`PD_*` back into `COMB_*`, `SIG_IN`, `LO_IN`) are not emitted,
  because a terminated detector launches nothing. What is emitted is the stored matrix, not
  its transpose or conjugate.
- `pta_mzm` takes a differential drive: 0 V is the null and `V_π` is the peak the solved
  kernel is taken at, so an operand `x ∈ [−1, 1]` is a drive of `x·V_π` about the null (§6).
- `pta_homodyne_hybrid` follows the same rule: `SIG_IN` and `LO_IN` are driven, `PD_POS` and
  `PD_NEG` are forced, and subtracting the two photocurrents gives `2·Re(E_sig·conj(E_lo))`.
- `pta_photodiode` is one photodiode: `OptIn_re`/`OptIn_im` are the optical field pair,
  `P`/`N` are the detector pads, and the branch current is `responsivity·P_opt + i_dark +
  c_j·ddt(V(P,N))`. Instantiate two per balanced pair; the baseline is not a measured diode.

**Golden numbers.** `chip_smatrix.npz` is the reference: `(K, P, P)` indexed `[line, out, in]`,
with the port order in `ports`, so a netlist or an extracted S-matrix can be compared without
re-deriving the conventions. §8 lists the anchors and tolerances; `verification.json` and
`metrics.json` hold the reported values. `tests/test_veriloga.py` reproduces the module
equations numerically on a machine with no simulator, and `tests/test_veriloga_smoke.py`
compiles all four and simulates the hybrid and the 24-port network when `openvaf` and
`ngspice` are installed.

**What is not modelled.** No electrical or thermal terminal beyond the MZM's `RF_P`/`RF_N`
and the photodiode's `P`/`N`: §6 says what a heater model needs before one is emitted.
The photodiode's capacitance is constant at the baseline bias, with no depletion-width
voltage dependence, series resistance or measured bandwidth. None of §7 either — no bandwidth or
dispersion, no chirp or bias-dependent `V_π`, no detector bandwidth or TIA, and no
EM-verified mux, MZM or hybrid, all three of which are analytic fits. A module that promises
any of these is wrong, not newer.

The bundle is optional. `pta bundle --veriloga` packs the four sources under `veriloga/` in
`dist/pta_portal_bundle.zip` (sources only, never a compiled module) and records what they
came from in `portal_manifest.json`: the
`chip_smatrix.npz` name, size and sha256, the comb lines, the network module names, and the
constants baked into the modules. Plain `pta bundle` and `pta all` leave them out, as they do
the Touchstone files.

---

## 10. Change rules

- Adding a port means bumping `P` in `chip_smatrix.npz` and updating §2 in the same commit;
  the `ports` array is the authority, and `verify.chip_s_matrix` keys by it.
- Adding a parameter means adding it to `AcceleratorConfig` (with a unit in the name) and to
  §5, so the doc cannot drift from the YAML round-trip.
- A model may not rename `IN_i`/`OUT_i`/`CH_IN_k`/`BUS_OUT`/`SIG_IN`/`LO_IN`/`PD_POS`/
  `PD_NEG`: `verify.verify_mvm` and `smodels` both hard-code them.
- Any change to a sign convention above invalidates the recorded MVM error; re-run the suite
  and re-state the anchor in §8.

---

## 11. Foundry submission: what a shuttle needs, what this build has

A photonic tapeout carries the same *artifacts* as an electronic one (GDSII, a layer map, a
DRC report, a device list) and almost none of its *sign-off*. This build is shaped like a
submission but has not been through one; nothing below is a defect in the model, it is the
distance between a simulated design and a fabbed one.

| Submission item | This build has | The gap |
|---|---|---|
| Foundry DRC deck | `drc_core.json`, `drc_chip.json` from homegrown rules: 140 nm core width/gap/opening, 800/250 nm routing, cross-reference spacing at the declared joints, shorts. `deck_drc.json` covers the electrical layers (heater, RF, passivation opening) from `configs/electrical_deck.yaml` | neither report is the foundry deck, and the electrical one says `status: local`: its numbers are ours. Not curve-aware at every rule; a fab run can still fail on shapes these rules pass |
| Photonic connectivity and device recognition | `layout_manifest.json` carries every block's ports, centres, directions and connections from the PhotonForge circuit solve; the crossing verdict is the shorts check, which sees a positive-area overlap, and the joint-width clearance verdict is cross-reference spacing, which skips one, both in `src/pta/drc.py`, not the solve | no foundry connectivity deck and no device-recognition layer. `deck_lvs.json` does compare a netlist to the artwork, but only for the electrical layers: it extracts pads, leads and device metal from `pta_chip.gds` and holds each declared net to them, so a pad short or a ground trace no pad reaches is named. Optical connectivity still has no netlist equivalent in the electrical sense |
| PDK cells and layer map | `pta_chip.gds` is drawn by `layout.py`: SiN core, TFLN slab, heaters, RF pads, device marker. `configs/pdk_cells.yaml` declares the four cell kinds behind the 21 devices — freeform core, mux, MZM, hybrid — with their layers, sizes and ports, a variant for each channel count — including the 31-line freeform core with 62 ports for the Lightmatter bank — and `pta pdk` holds the drawing to the card, writing `pdk_report.json`: kinds, layers, geometry, ports on metal, layer-map names and unit placements (`status: local`) | the cells are ours, not a foundry PDK: no process library, no foundry `map` file, no corner or EM models, so a PDK replaces the card and `layout.py`'s drawing together; the port check says a port sits on drawn metal, not that a fab's port keeps its impedance |
| EM-verified blocks | `pta em-blocks` reads `configs/em_blocks.yaml`, `layout_manifest.json` and the two S-matrices, and holds every block's label to what produced it: the core's `core_smatrix.npz` and mux's `mux_smatrix.npz` backend strings, the manifest's per-kind summary, the port counts the core and mux blocks name, the matrices' reciprocity and passivity, and the chip matrix's own backend, writing `em_block_report.json` with the labels backed and the kinds still models (`status: local`) | this build is 0 of 4 kinds solve-backed: the freeform core is a reciprocal surrogate, labelled `analytic`, with `backend: analytic`, and the mux, MZM, hybrid and splitter have no solve yet. An FDTD/EM solve has to replace each before the numbers mean a mask, and the core (`pta import-em`) and mux (`pta import-mux`, `configs/em_blocks.yaml` evidence `wdm_mux: mux_npz`) are wired for one; a label is not accepted without that artifact. `pta em-plan` then orders what is left, writing `em_solve_plan_report.json`: one ranked step per kind with the reason for its place, the ports its solve monitors, the solver and the acceptance line it has to meet, held to the manifest and that report (`status: local`) |
| Throughput options | `pta throughput` reads `configs/throughput_options.yaml`, the build's metrics report and its own config, and evaluates one option per lever — lanes, comb lines, baud rate, laser wall-plug efficiency, electrode length — with the system model, writing `throughput_report.json`: each option's TOPS, power breakdown, TOPS/W, fJ/MAC, ENOB, die area and dies per 200 mm wafer, held to the card's power and area limits, to its own ranking of the best option, and — for the baseline row — to the die, lane and line counts in `layout_manifest.json`, the manifest `pta em-plan` is held to; its `build` check counts a bank as drawn only when that manifest has both `IN_*` and `OUT_*` core ports, an EM-solved core, the bank's bounds, and the core DRC and electrical deck DRC and LVS pass; the card's `field` section quotes the measured and published parts from §6 of `docs/gpu-pta-integration.md` that its `target` options name, and the report counts both sides in MACs, names that basis, states each target's distance from that part in throughput and efficiency and from the card's area limit, and fails a target that is behind on both figures (`status: local`) | every figure is a model output at that option's baud rate, not a measurement, and no part of this chip exists: the baseline row is the build's own metrics payload, so the gains are the model's arithmetic and not a fabricated result. The report says which lever is the cheap one (lanes, because throughput is `2·N²·K·baud` while the laser and converters scale with `N·K`) and which options sit behind an unmeasured rate: every option above the assumed 25 GBd names the EO `S21` gate it waits on. A foundry's or a customer's limits replace `configs/throughput_options.yaml` |
| Optical test structures | `pta_test_structures.gds` holds three ring monitors, three cutback loss guides, two kerf pairs and four alignment marks in one block, drawn beside the die by `pta test-structures` and checked in `test_structure_report.json`: each ring's radius, width and bus gap, each guide's length, each kerf pair's gap, the mark count and size, the slot grid, the layers and the block's fit in the field (`status: local`) | the numbers are ours, not a foundry's test-structure rules; the report says what the mask contains, not what a fab will measure, and the monitors carry no heater and no detector, so a resonance shift needs something off the die to read it |
| Seal ring, fill, die frame | `pta_frame.gds` holds the seal ring, the die edge and the dummy fill, drawn around the design's own bounds by `pta frame` and checked in `frame_report.json`: the die against a 26 × 33 mm field, the ring's closure and width, the design's clearance, the scribe lane, the fill count and the frame's own layers (`status: local`) | the numbers are ours, not a shuttle's composition rules; the frame is a separate GDS the shuttle merges, and it carries no alignment marks or reticle frame, while the fill sits on a dummy layer of ours rather than on the process layers |
| Device list and layer map for the foundry | `layer_map.json` and `device_list.json`, with `.csv` copies, name every layer and datatype the GDS draws and every instance with its position, size and port count; `submission_report.json` holds the checks; `portal_manifest.json` indexes the files with sizes and sha256 | the names and numbers are ours (`status: local`), not a foundry map; the checks pass on this build, and that is not the same as a fab accepting the tables |

What *is* in place for a submission: the layout itself (`pta_chip.gds`, `pta_core.gds`), the
port/connection manifest, the solved chip S-matrix, the MVM verification report (§8) and the
Touchstone and Verilog-A hand-offs (§3.1, §9). What is not: the foundry's own checks, a
silicon-verified device library, and the die-level content a shuttle expects. Treat this
document as the interface spec for a model, not as a tapeout checklist.

---

## 12. Process variation

Everything above is one nominal point. `src/pta/variation.py` puts a distribution around it
and reports what survives; `metrics.json` carries the result under `variation`, next to the
nominal TOPS/W and ENOB, and `pta metrics` prints one line of it.

The question it answers is the mux, not the electronics, and in a mux the only currency that
means anything is the linewidth. A ring at `Q = 263` at 1550 nm has a **5893.5 pm** linewidth,
so a 5 nm comb step is **0.85 linewidths**: the channels nearly touch, and the ring cannot
separate them. A quarter of a linewidth, 1473 pm, is where a Lorentzian drop has lost about
1 dB (3 dB is at half a linewidth), and that is the window this section calls "on the line".
Note: `Q = 263` is the r16 Meep fit value. It is likely limited by the mesh resolution,
not a final physical Q. A higher Q would make the line narrower and the variation
yields better; these numbers stay conservative until a finer mesh check is done.

Read every number below as a count of those 5893.5 pm and it survives a change of process.

| Change | Resonance shift, `dλ = λ·Δn_eff/n_g` | Linewidths |
|---|---|---|
| 1 nm of waveguide width | 0.28 nm | 0.05 |
| 1 nm of SiN thickness | 0.11 nm | 0.02 |
| 1 nm of TFLN thickness | 14 pm | 0.00 |
| 1e-3 uniform effective index | 0.71 nm | 0.12 |
| 1 K of die temperature | 11 pm | 0.00 |

The nanometre column is the sensitivity — 0.40, 0.15 and 0.02 of `n_eff` per µm of geometry,
1.5e-5 per K, converted with `dλ = λ·Δn_eff/n_g` and `n_g = 2.186` (§8) — and the linewidth
column is that divided by 5893.5 pm. **The sensitivities are the assumptions**, and they live
in `configs/process.yaml` rather than in code: they are order-of-magnitude fits for the
800 × 300 nm stack, in the same spirit as §6 refusing to invent a heater efficiency.
Replacing them with an EM sweep of the cross-section, or the tolerances with a fab's corner
data, is a YAML edit; the 5893.5 pm linewidth, the 0.85-linewidth grid step and the 1 dB window
above do not move.

With the shipped placeholder card the six 1σ tolerances are 10 nm of width, 5 nm of each
thickness, 1e-3 of index, 10 pm of laser grid and 1 K. The knobs are independent, so their
sigmas add in quadrature: **2.97 nm, 0.50 linewidths at 1σ**; worst-case sum 4.16 nm. Width
dominates, 0.48 of the 0.50 linewidths, which is the usual result for a strip: the sidewall is
what a fab controls least well and the mode feels most. The 10 pm laser grid term moves every
line together and is taken at the worst line, 1555 nm, which is why the yield below is quoted
at 2.98 nm rather than 2.97.

Nothing is sampled. The detuning is one Gaussian, so detuning against a ring is its absolute
value — a folded normal — and the report is closed form: inside a window of `w` the yield is
`2Φ(w/σ) − 1`, the 99th percentile is `2.576σ`, the median `0.674σ`.

The trimmers are what make that manufacturable. Each ring has one, and §6's nominal π of
phase per 2.5 mW sets the cost of pulling a resonance back: 0.34 mW per nm of shift, 2.0 mW
per linewidth, so at 1σ the worst line needs about 0.68 mW (median) and 2.62 mW at the 99th
percentile, against the 2.5 mW per trimmer that `trim_budget_mw` in `configs/pta.yaml` charges
in the power table and judges here; the layout does not size the heaters from it (§6). The
budget is derated by the trimmer efficiency 1σ (to 2.375 mW) rather than sampling it, which
keeps the criterion one folded normal. The report therefore quotes a yield on an explicit criterion —
every comb line pulled inside a quarter of a linewidth (≈1 dB of drop penalty) for no more
than the trim budget:

- untuned: **38.0 %** of builds have all three lines inside the window on their own;
- tuned: **98.1 %** can be trimmed back, i.e. the heaters still recover almost all builds,
  even at the Q = 263 fit values.

The report echoes every number it used, and names the card it read, under
`variation.assumptions`. A test reads these sentences and the shipped
`configs/process.yaml` and fails if either disagrees with what the model computes, so a
revised coefficient has to arrive with a revised paragraph.

The yield is a **proxy, not a fab forecast**: the process knobs move every ring together, so
there is no within-die gradient in the model, and thermal crosstalk between the 12 MZMs and
the 14 trimmers is absent (§6, §7). Those two terms are what decide whether a real die works;
the number above says the nominal design needs a thermal lock and roughly how much trim
range that lock must cover, which is the question a fab partner asks first.

MIT, © 2026 Dave Cook. See `LICENSE` in the repository root.
