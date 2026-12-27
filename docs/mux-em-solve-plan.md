# WDM mux EM solve plan

This is the plan for step 1 of `configs/em_solve_plan.yaml`: the add-drop
microring WDM mux (`wdm_mux`). The build uses the same mux cell in every lane
bank, so one set of ring solves covers all four `WDM_MUX_*` blocks.

It is a local setup and cost estimate only. Nothing is uploaded or submitted.

## Scope and geometry

- Solver: Tidy3D 3D FDTD, `min_steps_per_wvl = 25` at 1.55 um.
- Source geometry: the mux in `src/pta/blocks.py` (`wdm_mux`).
  - SiN strip, width 0.8 um, thickness 0.3 um, buried in SiO2.
  - Ring radius 12.0 um nominal (centreline) plus a per-ring offset, width 0.8 um.
  - Coupling gap 0.3 um (`drc_min_gap + 0.05`).
  - Upper through bus and lower drop bus, centred 13.1 um either side of the
    ring centre.
- The mux has no TFLN slab: the drawn block layers are `sin_core` and `heater`,
  and the TFLN slab polygons in `pta_chip.gds` cover only the MZM rows. The solve
  uses SiN in SiO2 only.
- The TiN heater is not in the optical model. It sits in a separate process
  layer and its optical loss is not defined by the card.
- Local cell: 46 x 33 x 2.8 um, centred on the ring. The two waveguides are
  straight over x = -21.5..21.5 um, inside the drawn straight sections
  (the drop guide is straight for x = -40..+35 um around each ring).
- Preflight GDS: `artifacts/tidy3d_mux/mux_add_drop_k{0,1,2}.gds`. Each has one
  annulus and two straight strips on `sin_core`.

## Ring placement on the comb lines

The drawn mux has `K = 3` rings at the same radius, 12.0 um. Their cold
resonances fall at the same wavelengths, but the comb lines are 5 nm apart and
the FSR is 14.58 nm. Thermal trim alone cannot fix this: at the design heater
efficiency (25 mW per pi) the 2.5 mW trim budget reaches only 0.73 nm.

The base radius placement uses the resonance condition
`m * lambda = 2 pi R n_eff(lambda)` for one fixed azimuthal mode order `m`.
`n_eff` comes from a local Tidy3D mode solve of the 0.8 x 0.3 um SiN strip at
the three comb lines: 1.663809, 1.663055, 1.662305. The mode order is the
integer that keeps the radii closest to the drawn 12.0 um: `m = 81`.

All three rings use measured dispersion from the Meep 16 px/um wide-band ring 0
trial in `artifacts/meep_mux/full_r16_band30`. That trial measured the `m = 81`
peak at 1538.309 nm and the `m = 80` peak at 1555.282 nm. That dispersion set
the radii used in the Meep wide-band ring trials: 12.029932, 12.074020 and
12.118145 um for rings 0, 1 and 2.

Each first trial fit its own resonance (`ring{0,1,2}_r16_band15_fit12`): ring 0
fitted 1544.507 nm at 12.029932 um with Q = 263.01; ring 1 fitted 1549.150 nm at
12.074020 um with Q = 261.41; ring 2 fitted 1553.836 nm at 12.118145 um with
Q = 260.59. The first config offsets moved those radii onto the comb lines and
gave 12.033771, 12.080643 and 12.127223 um. Fresh trials at those radii
(`ring{0,1,2}_r16_band15_fit12_config`) fitted 1544.915 nm, 1549.853 nm and
1554.796 nm, with detuning -84.7, -147.1 and -204.0 pm. Using the measured
wavelength-versus-radius slopes of 106.3, 106.2 and 105.8 nm/um, the corrected
radii are 12.034568, 12.082028 and 12.129153 um. A second ring 1 trial at
12.082028 um (`ring1_r16_band15_fit12_corrected`) fitted 1550.022 nm with
Q = 249.08, +22.4 pm from 1550 nm. The same 106.2 nm/um slope gives -0.211 nm,
so ring 1 moves to 12.081818 um. A verification trial at 12.081818 um
(`ring1_r16_band15_fit12_corrected2`) fitted 1549.994 nm with Q = 248.92, which
is -5.6 pm from 1550 nm and inside the 20 pm limit. Verification trials at the
final ring 0 and ring 2 radii (`ring0_r16_band15_fit12_corrected`,
`ring2_r16_band15_fit12_corrected`) fitted 1545.015 nm with Q = 251.84 (+15.3 pm
from 1545 nm) and 1555.000 nm with Q = 245.98 (+0.3 pm from 1555 nm). All three
final radii land within the 20 pm limit. The offsets live in
`configs/pta.yaml` (`ring_radius_offsets_nm`), and `ring_q` is 263.0 from the
ring 0 fit. `scripts/prepare_t3d_mux.py` reads the config offsets and records
the first, fresh, second and verification trials and the slopes in
`RING_RADIUS_CALIBRATION_META`; the
EM setup and the drawn mux in `src/pta/blocks.py` (`mux_ring_radii`) use the
same offsets.

| Ring | Comb line | Radius (um) | Offset from 12.0 um |
|---|---|---|---|
| 0 | 1545 nm | 12.034568 | +34.6 nm |
| 1 | 1550 nm | 12.081818 | +81.8 nm |
| 2 | 1555 nm | 12.129153 | +129.2 nm |

Ring 1 is +47.2 nm from ring 0 and ring 2 is +94.6 nm from ring 0. Both buses
move with each ring's radius, so the 0.3 um coupling gap stays exact. The drawn
mux in `src/pta/blocks.py` applies these offsets through `mux_ring_radii`, and
the EM setup reads the same `ring_radius_offsets_nm` values. The drop-port y
positions stay on their 40 um pitch and the s-bend absorbs the small per-ring
drop-plane shift.

The radius offset is the coarse placement. After the FDTD run, fit each ring's
resonance. A residual inside the heater reach (0.73 nm at the design heater,
7.29 nm at the model efficiency) can be trimmed by the heater. A larger
residual moves the ring radius by the measured dispersion and reruns the case.
The acceptance check stays at 20 pm.

## Simulation tasks

Six simulations: one ring cell x two launch ports x three rings.

| Ring | Task | Spec | Source port |
|---|---|---|---|
| k | bus | `artifacts/tidy3d_mux/tidy3d/tidy3d_mux_k{k}_in_bus.json` | upper bus, left |
| k | drop | `artifacts/tidy3d_mux/tidy3d/tidy3d_mux_k{k}_in_drop.json` | lower bus, left (CH_IN side) |

Each task has one `ModeSource` (`ModeSpec(num_modes=1)`) and four
`ModeMonitor` planes at the two ends of both waveguides:

- `launch_right`: the launched waveguide at x = +21 um;
- `other_right`: the other waveguide at x = +21 um;
- `other_left`: the other waveguide at x = -21 um;
- `launch_reflection`: the launched waveguide behind the source, x = -21 um.

The source is a Gaussian pulse at the comb centre with `fwidth = 0.05 f0`.
The monitors sample 10 pm steps in +/-1.0 nm bands around each comb line
(1544-1546, 1549-1551, 1554-1556 nm): 603 frequency points.

## Run time and cost

- `ring_q = 263` gives a photon lifetime `tau = Q / (2 pi f0) = 0.216 ps`.
- `run_time = 10 tau = 2.16 ps`, or about 37,000 time steps at ring 0. Early
  shutoff can lower the bill.
- Grid cells: about 142 million per task.
- Cost estimate, scaled from the 31-lane core verification task by grid cells
  and run time: about **1.88 credits per task**, **11.26 credits for all six**.
  This is a maximum charge; no API quote was requested.

## Extraction and acceptance checks

For each task, divide the outgoing mode amplitudes by the source amplitude to
get the 4-port S-matrix column. The mux channel path is from the drop-bus port
(CH_IN_k side) to the through-bus port on the BUS_OUT side.

The drawn mux block has only the `CH_IN_k` and `BUS_OUT` ports, so `pta import-mux`
keeps a reduced subset of that four-port-per-ring response: it imports
`CH_IN_k -> BUS_OUT` from the drop-launch `other_right` monitor and writes its
transpose for reciprocity. All other entries are set to zero by model assumption,
not measured to be zero. The `launch_right` (through continuation), `other_left`
(cross/reflection) and `launch_reflection` terms are solve diagnostics and stay
outside the mux model until the block has ports that can carry them. The artifact's
`model_scope` metadata and `em_block_report.json` state this limit, so an
`em_verified` label does not imply a full four-port-per-ring import.

For each ring k and its comb line:

1. **Drop loss**: `-10 log10 |S(BUS_OUT side, CH_IN_k)|^2` at the line. Report in dB.
2. **Through rejection**: power at the continuation of the channel guide past
   the ring divided by the dropped power at that line, in dB.
3. **Resonance**: find the local maximum of the drop response near the comb
   line and fit a Lorentzian to get the centre and Q. Require
   `|lambda_res - lambda_line| <= 0.020 nm` (20 pm), and report the fitted Q
   against `ring_q = 263`.

The same extraction from both launch ports checks the mirror-path balance: the
drop-launch and bus-launch `other_right` columns must agree within the numerical
tolerance. The imported matrix is reciprocal by construction (channel-to-bus and
its transpose); the bus-launch check does not turn it into a four-port import.

## Files

- `scripts/prepare_t3d_mux.py`: builds the ring GDS files and all six specs,
  validates them locally, and writes the setup and cost estimate.
- `scripts/upload_t3d_mux_drafts.py`: uploads the six specs as drafts in the
  `pta_mux` folder. It reuses one existing task with the same name and rejects
  an ambiguous match before uploading, so it cannot create a duplicate draft.
- `artifacts/tidy3d_mux/tidy3d_mux_setup.json`: setup summary and ring table.
- `artifacts/tidy3d_mux/tidy3d_mux_cost_estimate.json`: cost estimate.
- `artifacts/tidy3d_mux/mux_add_drop_k{0,1,2}.gds`: local ring cells.
- `artifacts/tidy3d_mux/tidy3d/tidy3d_mux_k{0,1,2}_in_{bus,drop}.json`:
  Tidy3D specs.

## Next steps

1. Submit the six tasks after FlexCredits are available.
2. Fit each ring resonance; apply the small heater residual trim or adjust the
   ring radius offset if the residual is above the heater reach.
3. Extract the mux S-matrix with `pta import-mux` from the solved results or
   from extracted `mux_k<k>_in_drop.npz` archives. It writes
   `artifacts/mux_smatrix.npz` with backend `tidy3d`; the next layout build
   labels the mux block `em_verified`, and `pta em-blocks` checks the artifact
   against `configs/em_blocks.yaml` (`wdm_mux: mux_npz`).
4. Compare the imported response with `smodels.mux_model` on the comb lines.

MIT, © 2026 Dave Cook. See `LICENSE` in the repository root.
