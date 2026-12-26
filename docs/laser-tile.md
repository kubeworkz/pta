# Stage-3 in-package laser tile and fibre feedthrough

**Status: plan and checked local layout.** No package, laser tile, fibre feedthrough or
measurement exists yet. Stage 1 ([`docs/bench-system.md`](bench-system.md)) measures the
chip on a bench. Stage 2 ([`docs/module-card.md`](module-card.md)) plans the electrical
card around it and keeps the light sources external. Stage 3 puts the light source on the
package: an in-package laser tile and a fibre feedthrough that carries the tile outputs
to the chip edge couplers. This is option C in
[`docs/gpu-pta-integration.md`](gpu-pta-integration.md) §3.

This page, [`configs/laser_tile.yaml`](../configs/laser_tile.yaml) and the report written
by `pta laser-tile` are the stage-3 plan. The report reuses the package link budget in
[`docs/compact-model.md`](compact-model.md) §2.2 and `pta cpo`; it does not invent a
second loss model. Every number is a model output or a marked local assumption
(`status: local`), not a measurement.

A local package assembly drawing is also built. `pta laser-package` reads
[`configs/laser_package.yaml`](../configs/laser_package.yaml), the stage-3 plan card and
`artifacts/layout_manifest.json`, then writes `pta_laser_package.gds`,
`pta_laser_package.svg` and `laser_package_report.json`. This is a placeholder local
layout drawing, not a package vendor's drawing, a built assembly or a measurement.

## 1. What stage 3 changes

| Function | Stage 2 module/card | Stage 3 in-package plan |
|---|---|---|
| Light sources | External combs, 12 signal + 4 LO fibres | 3 CW seed lasers on the tile, one per comb line, split to 12 signal + 4 LO outputs |
| Package entry | External fibres enter the chip edge | Fibre feedthrough inside the package carries 16 fibres: 12 signal to the left edge, 4 LO to the right edge |
| Detectors | 4 balanced pairs on die, 8 PD planes | Same: 8 detector planes stay on die and need 0 fibre |
| Link loss | `pta cpo` package assumption 3.30 dB | Same cpo budget, reused by the `link` check |

The chip itself does not change. It still has 24 optical ports: 16 light inputs (12
signal and 4 LO) and 8 on-die detector planes. The `PD_*` ports are detector planes, not
fibre ports, so the feedthrough carries 16 fibres, not 24. If the detectors move off the
die, the 8 `PD` ports need 8 return fibres and a return loss budget that the cpo model
does not have.

## 2. Port and fibre map

The golden build is `N = 4` lanes and `K = 3` comb lines. The stage-3 report checks both
the contract port table and, when one is supplied, `artifacts/layout_manifest.json`:

| Connection | Count | Feedthrough |
|---|---:|---|
| Signal inputs `COMB_SIG_IN_{i}_{k}` | 12 | Left edge (x = 0), 12 fibres, launch 4.00 mW per port |
| LO inputs `COMB_LO_IN_{i}` | 4 | Right edge (x = 11 889 µm), 4 fibres, launch 47.77 mW per port |
| Detector planes `PD_POS_{i}` / `PD_NEG_{i}` | 8 | On die, 0 fibres |
| Total optical ports | 24 | 16 fibres in the feedthrough |

The manifest check holds every contract port name, the total port count and the input
directions: signal ports enter at 0° and LO ports at 180°. A missing port or a changed
direction fails the `ports` check and names the port. With no manifest the plan is still
built from the contract, and the report says the ports were not checked against a build.

## 3. Laser tile

```
   3 CW seed lasers: 1545 nm, 1550 nm, 1555 nm
                |
        per-line splitter network
          |                   |
   12 signal outputs      4 LO combiners (3 lines each)
   (4 lanes x 3 lines)   (1 LO comb per lane)
          |                   |
   12 signal fibres       4 LO fibres
          \                   /
       16 fibres to the feedthrough
       16 monitor taps: 1 per output
```

The card's tile block is a local plan choice: one CW seed laser per comb line, split on
the tile into the signal and LO networks, with one monitor tap per output. The card holds
the counts; the report reads launch powers and wall-plug power from the model and
`pta.cpo`:

| Item | Golden plan | Basis |
|---|---|---|
| Seed lasers | 3 CW | One per comb line, `tile.source: cw_laser_per_line`, `lasers_per_line: 1` |
| Signal launch | 4.00 mW per port; 48.00 mW signal total | 12 signal ports from `laser_mw_per_line` via `pta.cpo` |
| LO launch | 47.77 mW per port (15.92 mW per line); 191.09 mW LO total | +6 dB per line over signal, 3 lines combined per LO lane |
| Optical launch total | 239.09 mW | 48.00 mW signal + 191.09 mW LO |
| Optical power per laser | 79.70 mW | Total optical launch divided by 3 lasers |
| Wall-plug power | 1.195 W | Optical launch divided by `laser_wpe` 20%; matches the system model's laser line |
| Waste heat | 0.956 W | Wall-plug power minus optical launch; must leave the tile |
| LO combiners | 4 | One 3-to-1 combiner per lane |
| Monitor taps | 16 | One per output; tap loss and photodiode power are not modelled |

These are local assumptions, not a measured laser tile. The 20% wall-plug efficiency is
the model's `laser_wpe`, not a part data sheet. The tile's control loop, wavelength
stabilisation, monitor tap loss and laser linewidth are not modelled.

## 4. Fibre feedthrough

| Item | Golden plan | Basis |
|---|---|---|
| Fibres | 16 | 12 signal + 4 LO + 0 detector fibres |
| Signal fibres | 12 | Left chip edge, 127 µm fibre pitch |
| LO fibres | 4 | Right chip edge, 127 µm fibre pitch |
| Detector fibres | 0 | 8 detector planes stay on die |
| Fibre type | Single-mode fibre | Local placeholder in the card |
| Ferrule | MT-class multi-fibre ferrule | Local placeholder in the card |
| Pitch | 127 µm | Card value, checked against the chip's `fiber_pitch` (127 µm) |
| Face temperature limit | 80 °C | Local card limit, compared with the 65 °C optics target |
| Thermal isolation | null | No thermal resistance, fibre heating or CTE model exists |

The feedthrough is a dual-edge assembly: 12 signal fibres go to the left edge and 4 LO
fibres go to the right edge. The 8 detector planes are on-die and add no fibre.
`carry_detector_fibres: true` fails the `feedthrough` check because the cpo budget has no
return optical path. A feedthrough pitch that differs from the chip's fibre pitch also
fails the check.

The local package assembly drawing (§6.1) places the tile and two feedthrough blocks and
routes the 16 fibres. It is a placeholder drawing, not a package design. Fibre attach,
hermetic seal, bend-radius limit, alignment tolerance and CTE model do not exist yet. The
80 °C limit is a local assumption, not a measured ferrule or fibre rating, and the thermal
isolation row stays null.

## 5. Link budget from `pta cpo`

The tile plan does not derive its own loss. The report copies the budget from
`pta.cpo.build` and checks that each segment still equals its config field:

| Segment | Loss | Source |
|---|---:|---|
| Tile to package waveguide (`cpo_tx_coupling_db`) | 1.50 dB | Config assumption |
| Feedthrough package route (`cpo_package_path_db`) | 0.60 dB | Config assumption |
| Package to chip edge coupler (`cpo_rx_coupling_db`) | 1.20 dB | Config assumption |
| Total one-way | 3.30 dB | Sum of the three segments |

At the golden launch power the chip ports receive 2.72 dBm signal and 13.49 dBm LO. The
link costs 2.80 dB of SNR at that point: ENOB drops from 7.68 -> 7.21 bits. More laser per
line recovers the on-chip point: 8.55 mW/line raises the total wall-plug power by 1.36 W
(to 3.98 W total in the cpo recovery case). Back-reflection, connector repeatability and
polarisation are not modelled. The package loss is an assumption, not a measured link.

## 6. Report and checks

`pta laser-tile` reads [`configs/laser_tile.yaml`](../configs/laser_tile.yaml), the build
configuration, the `pta.cpo` link budget and, when present,
`artifacts/layout_manifest.json`. It writes `artifacts/laser_tile_report.json`. `pta all`
runs the same step and adds the report to the portal bundle.

```bash
pta laser-tile
pta laser-tile --card configs/laser_tile.yaml --manifest artifacts/layout_manifest.json
```

| Check | What it holds |
|---|---|
| `ports` | 24 optical ports = 12 signal + 4 LO + 8 on-die detector planes; 16 feedthrough fibres; manifest port names, count and input directions agree when supplied |
| `tile` | 3 CW seed lasers, launch powers from `pta.cpo`, wall-plug power equal to the system model's laser power (1.195 W), 0.956 W waste heat, 16 monitor taps |
| `feedthrough` | 16 fibres: 12 signal left and 4 LO right, 0 detector fibres, 127 µm pitch matches the chip pitch, ferrule and fibre type echoed from the card |
| `thermal` | 65 °C optics target against the local 80 °C feedthrough face limit (15 K headroom); tile waste heat 0.956 W; thermal isolation null with its reason |
| `link` | 3.30 dB one-way equals the config segment sum (1.5 + 0.6 + 1.2 dB); per-port power, ENOB cost and recovery are read from `pta.cpo`; back-reflection and polarisation not modelled |

A bad card fails with a clear error: an unknown tile source, a non-positive count, pitch
or face limit, a non-boolean detector-fibre flag or a missing section is refused before a
report is written. A manifest with a missing port, a wrong port direction, a pitch that
does not match the chip, detector fibres requested, or an optics target above the local
face limit writes a report with `passes: false` and the failing check named.

### 6.1 Local package assembly drawing

`pta laser-package` reads [`configs/laser_package.yaml`](../configs/laser_package.yaml),
[`configs/laser_tile.yaml`](../configs/laser_tile.yaml) and
`artifacts/layout_manifest.json`. It writes `pta_laser_package.gds`,
`pta_laser_package.svg` and `laser_package_report.json`. `pta all` runs the same step and
adds all three files to the portal bundle. The drawing is local geometry in chip-manifest
micrometres (`status: local`), not a package vendor's rules.

The drawing places the tile to the left of the chip. It draws 3 laser blocks, 4 LO
combiners and 16 monitor taps inside the tile. The 12 signal fibres run straight from the
tile right edge to the left-edge chip ports at the same y. The 4 LO fibres run above the
chip and drop down the right side to the right-edge chip ports. The left feedthrough block
sits between the tile and the left chip edge; the right feedthrough block sits just right
of the right chip edge. All 16 fibres cross their block. The package border encloses the
chip, tile, both blocks, components and fibres. The drawing uses six local layers:
40/0 package, 41/0 chip, 42/0 tile, 43/0 feedthrough, 44/0 fibre and 45/0 component.

```bash
pta laser-package
pta laser-package --card configs/laser_package.yaml --manifest artifacts/layout_manifest.json
```

| Check | What it holds |
|---|---|
| `ports` | 24 optical ports in the manifest: 16 light inputs (12 signal left, 4 LO right) and 8 on-die detector planes; port names, centers and directions agree |
| `tile` | tile rectangle left of the chip; 3 laser blocks, 4 LO combiners and 16 monitor taps drawn inside the tile |
| `feedthrough` | left and right feedthrough blocks drawn; all 16 fibres cross their block; 127 µm card pitch matches the chip pitch and the drawn fibre spacing; 0 detector fibres |
| `fibres` | 16 fibre polygons drawn in the GDS; every start at the tile edge and every end at its manifest chip port; no fibre enters the chip interior and no two fibres cross; route lengths are reported as geometry only |
| `outline` | four package border bars make a closed border and enclose the chip, tile, feedthrough blocks, components and fibres |
| `layers` | six card layers only, none a design layer and none the reserved 0/0 layer |

The route lengths are local drawing geometry. The optical loss stays the `pta cpo` 0.60 dB
feedthrough package-path assumption; the drawing does not scale loss by fibre length. A
bad layout card, a missing manifest port or a broken drawing fails with the check named.

## 7. Open items before a package

| # | Open item | Why it blocks a package |
|---|---|---|
| 1 | No tile or package part exists | The 3 CW seed lasers, 4 LO combiners, 16 monitor taps and the package assembly are local planning choices and a local drawing. No laser, combiner, monitor photodiode or package substrate has been designed or built |
| 2 | Laser source choice and efficiency | One CW laser per line is a placeholder; a comb generator is not modelled. The 20% wall-plug efficiency and the 1.195 W tile power are model assumptions, not measured parts |
| 3 | Feedthrough optics are assumptions | The 3.30 dB package path, 127 µm pitch and MT-class ferrule are placeholders. No fibre array, ferrule, edge coupler or connector has been measured, and back-reflection and polarisation are absent |
| 4 | Feedthrough mechanics are a local drawing only | The dual-edge 16-fibre layout is a local drawing; the attach, alignment, bend radius, hermetic seal, strain relief and CTE matching have no tolerance budget or measured part |
| 5 | Thermal plan is a limit, not a model | The 65 °C optics target and 80 °C face limit are local values. The 0.956 W waste heat has no thermal resistance, isolation, fibre heating or cooling path, so the 15 K headroom is not a verified design margin |
| 6 | Detector partition is assumed on die | The plan gives the 8 detector planes 0 fibres. If detectors move off die, the feedthrough needs 8 return fibres and a return-path loss budget that is not modelled |

## 8. Not in stage 3

* The stage-2 module/card electronics and its host link and local DRAM memory plan
  ([`docs/module-card.md`](module-card.md)).
* A host-side optical transmitter or optical data modulation: the electrical operand path
  is unchanged and only CW light crosses the package path.
* HBM-class memory, a wider accelerator, on-chip LO distribution and tighter thermal
  control (plan in [`docs/larger-accelerator.md`](larger-accelerator.md)); this page
  covers the golden build only.
* Multi-chip scale-out (see [`docs/gpu-pta-integration.md`](gpu-pta-integration.md) and
  `pta throughput`).
* Foundry DRC/LVS sign-off, package qualification and measured selection of real laser,
  fibre, ferrule or feedthrough parts.

MIT, © 2026 Dave Cook. See `LICENSE` in the repository root.
