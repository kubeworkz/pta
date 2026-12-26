# Larger accelerator: HBM-class memory, on-chip LO distribution and tighter thermal control

**Status: plan and checked local bank layout.** No larger chip, HBM stack, cooling part
or measured splitter exists. This is the next step after stages 1–3: stage 1 measures the golden chip
on a bench ([`docs/bench-system.md`](bench-system.md)), stage 2 plans the module/card
around it ([`docs/module-card.md`](module-card.md)), and stage 3 plans and draws the
in-package laser tile and fibre feedthrough ([`docs/laser-tile.md`](laser-tile.md)). The
larger accelerator keeps the PTA's photonic compute path and adds only the functions the
PTA uses: more lanes, more comb lines, a faster rate, a memory interface that can carry
the raw streams, on-chip LO distribution and tighter thermal control. It does not copy
GPU blocks that the PTA does not use.

This page, [`configs/larger_accelerator.yaml`](../configs/larger_accelerator.yaml) and
`larger_accelerator_report.json` written by `pta larger-accelerator` are the plan. The
report reuses the models in `metrics.evaluate`, `layout.die_envelope_um`,
`cpo.build`, `cpo.thermal_budget`, `smodels.lo_splitter_model`, the stage-2 converter
rules and the throughput limits; it does not state a second set of hand-written numbers.
Every figure is a model output or a marked local assumption (`status: local`), not a
measurement.

## 1. Selected larger build

The card selects **16 lanes, 8 comb lines and 40 GBd**, the same scale as the
`lanes_16_baud_40` option in
[`configs/throughput_options.yaml`](../configs/throughput_options.yaml). The comb lines
keep the base 5 nm grid (1545–1580 nm). The golden build is 4 lanes, 3 lines and 25 GBd.

| Item | Golden build | Larger plan | Basis |
|---|---:|---:|---|
| Lanes `N` | 4 | 16 | Card `scale.lanes` |
| Comb lines `K` | 3 | 8 | Card `scale.lines` |
| Symbol rate | 25 GBd | 40 GBd | Card `scale.baud_ghz`, an assumption |
| Throughput | 2.40 TOPS | 163.84 TOPS | `metrics.evaluate`: `2·N²·K·baud` |
| Model power | 2.62 W | 31.59 W | `metrics.evaluate` |
| Efficiency | 0.92 TOPS/W | 5.19 TOPS/W | `metrics.evaluate` |
| ENOB | 7.68 bits | 7.34 bits | `metrics.evaluate` |
| Die envelope | 11.89 × 2.25 mm | 12.61 × 19.98 mm = 251.97 mm² | `layout.die_envelope_um` |
| Dies per 200 mm wafer | 1025 | 99 gross | `layout.dies_per_wafer` |
| Limits | — | 150 W, 600 mm² | `configs/throughput_options.yaml` |

The larger build stays inside the same 150 W and 600 mm² limits the throughput card
uses. Every figure is a model output at the assumed 40 GBd; the 40 GBd rate is not
measured. The local 16-lane bank placement and LO fan-out drawing is in §6.1; the
freeform core and full-chip layout do not exist.

## 2. Memory interface: HBM-class

The raw sample streams grow with the lane, line and baud counts. The stage-2 converter
rules (`configs/module_card.yaml`) give 128 DAC channels and 128 ADC channels at 8 bits,
one per `(lane, line)`. At 40 GS/s each direction needs **5 120 GB/s**, so the shared
memory interface must carry **10 240 GB/s** (10.24 TB/s).

| Option | Where | Bandwidth | Capacity | Local power | Fits 10 240 GB/s? |
|---|---|---:|---:|---:|---|
| `local_dram` | LPDDR5X-class local DRAM (stage-2 baseline) | 640 GB/s | 4 GB | 1.0 W | No |
| `hbm3_class` | HBM3-class shared memory interface | 3 350 GB/s | 16 GB | 4.0 W | No |
| `hbm4_class` | HBM4-class shared memory interface | 16 000 GB/s | 64 GB | 8.0 W | Yes |

The card selects `hbm4_class`. The report checks the selected option against the raw
input plus output stream and reports the other options beside it. The 64 GB capacity
holds 6.25 ms at full rate and easily holds the 2048 B weight set. All three options are
local placeholders: the HBM bandwidth, capacity and power are planning assumptions, not
a chosen HBM PHY, controller, stack or measurement. The stage-2 local DRAM does not fit
this larger build, so the memory interface must change.

## 3. On-chip LO distribution

The golden chip feeds one LO fibre to each hybrid and delivers the LO comb off chip.
The larger plan puts one **1×16 MMI star splitter** on chip and feeds it with **one LO
feedthrough fibre**. The splitter column faces the hybrid ports, with output order
matched to lane order, so the fan-out is monotonic and crossing free in plan.

| Item | Golden plan | Larger plan |
|---|---:|---:|
| External LO fibres | 4 | 1 |
| On-chip LO splitter | Standalone 1×N block, not in chip | 1×16 MMI star splitter |
| Feedthrough fibres | 16 | 129 (128 signal + 1 LO) |
| Optical ports | 24 | 161 (128 signal + 1 LO + 32 on-die detector planes) |
| Split loss | — | 12.04 dB splitting + 0.200 dB excess = 12.24 dB |
| LO launch per hybrid output | 47.77 mW | 127.39 mW |
| LO launch into splitter | — | 2 134.37 mW |
| Off-chip LO fibres removed | — | 15 |

The split amplitude, excess loss and launch power are read from
`smodels.lo_splitter_model` and `pta.cpo`. The on-chip splitter replaces 16 external LO
fibres with one feedthrough fibre and adds the 0.20 dB excess loss of the standalone
model. The 8 on-die detector planes per 4 lanes stay on die: at 16 lanes that is 32
detector planes and 0 detector fibres. The local bank layout draws the 1×16 splitter
and its fan-out in §6.1; no measured splitter or foundry DRC exists.

## 4. Tighter thermal control

The base build targets 65 °C and has a 15 K headroom to the local 80 °C feedthrough
face limit. The larger plan tightens the target to **50 °C** with a **1 K** control
tolerance, one control zone and temperature sensor per lane (16 zones, 16 sensors), and
a 20 K minimum headroom rule.

| Item | Larger plan | Basis |
|---|---:|---|
| Optics target | 50 °C | Card `thermal_control.optics_target_c`, 15 K below the base 65 °C |
| Feedthrough face limit | 80 °C | Stage-3 card local limit |
| Headroom | 30 K | 80 − 50; local minimum 20 K |
| Control tolerance | 1 K | Card local limit; maximum 1 K |
| Heater channels | 304 | `2·N·K + 3·N` from the model |
| Trimmer power | 0.76 W | 304 heaters at 2.5 mW |
| Trim at operating point | 0.084 mW per heater | `cpo.thermal_budget` at 50 °C |
| Derated trim headroom | 2.99× | `cpo.thermal_budget` at 50 °C |
| Tile wall-plug power | 12.75 W | `metrics.evaluate` laser line |
| Tile waste heat | 10.20 W | 12.75 W × (1 − 20% wall-plug efficiency) |
| Model plus local card power | 41.74 W | 31.59 W model + 10.15 W local estimates |
| Local cooling capacity | 60 W | Card local placeholder |

The report checks that the target is tighter than the base point, that target and
tolerance stay inside the local limits, that the trimmer power agrees with the model and
that the operating-point trim and derated headroom stay inside the 2.5 mW budget. It also
checks tile waste heat and total card power against the local 60 W cooling placeholder.
Transient response, lateral crosstalk, sensor accuracy and a cooling part are not
modelled; the thermal model stays `null` with that reason.

## 5. Blocks kept and blocks not copied

The PTA computes in light. The card therefore requires exactly the blocks the PTA uses:
`photonic_core`, `mzm_bank`, `ring_mux_bank`, `homodyne_hybrids`, `photodiodes`,
`lane_heaters`, `dac_array`, `adc_array`, `driver_amplifiers`, `tia_receivers`, `clock`,
`control_mcu`, `host_link`, `memory_interface`, `on_chip_lo_splitter` and
`thermal_control_loop`.

GPU-only blocks that the PTA does not use are listed as excluded and must not be copied:
`tensor_core`, `shader_core`, `l1_cache`, `l2_cache`, `rasterizer`, `display_engine`,
`video_codec` and `ray_tracing_unit`. The report fails if a required PTA function is
missing, if an extra block is added, or if a required block is also an excluded GPU block.

## 6. Report and checks

`pta larger-accelerator` reads [`configs/larger_accelerator.yaml`](../configs/larger_accelerator.yaml),
[`configs/module_card.yaml`](../configs/module_card.yaml),
[`configs/laser_tile.yaml`](../configs/laser_tile.yaml) and
[`configs/throughput_options.yaml`](../configs/throughput_options.yaml). It writes
`artifacts/larger_accelerator_report.json`. `pta all` runs the same step and adds the
report to the portal bundle.

```bash
pta larger-accelerator
pta larger-accelerator --card configs/larger_accelerator.yaml
```

| Check | What it holds |
|---|---|
| `scale` | 16 lanes, 8 lines and 40 GBd are larger than the base; TOPS, power, TOPS/W, ENOB and die envelope come from the model; power and area sit inside the 150 W / 600 mm² limits |
| `memory` | Raw streams from the stage-2 converter rules are 5 120 GB/s in + 5 120 GB/s out = 10 240 GB/s; the selected HBM-class option fits; the stage-2 local DRAM and HBM3-class options do not; capacity, hold time and power are local placeholders |
| `lo_distribution` | One on-chip 1×16 MMI star splitter fed by one LO fibre; split loss and launch power come from `smodels.lo_splitter_model` and `pta.cpo`; 129 feedthrough fibres and 161 optical ports; placement faces hybrids; lane order kept |
| `thermal` | Optics target 50 °C is 15 K below the base 65 °C, 30 K below the 80 °C face limit and at least the local 20 K headroom; tolerance is at most 1 K; 304 heaters use 0.76 W; operating trim and derated headroom fit the budget; tile waste heat and card power fit 60 W local cooling; transient, crosstalk and cooling hardware are null with a reason |
| `architecture` | Exactly the 16 PTA blocks are required; the 8 GPU-only blocks are excluded; no missing PTA block, extra block or copied GPU block |

A bad card fails with a clear error: a non-positive scale count or rate, a missing
memory option, an unknown selected memory option, a topology or placement other than the
supported on-chip star splitter facing hybrids, a zone rule other than `per_lane`, a
non-positive thermal target or limit, or an overlap between required and excluded blocks
is refused before a report is written. A selected memory option that does not fit,
a thermal target outside the local limits, or an extra or missing block writes a report
with `passes: false` and the failing check named.

### 6.1 Local bank placement and LO fan-out drawing

`pta larger-layout` reads [`configs/larger_layout.yaml`](../configs/larger_layout.yaml),
[`configs/larger_accelerator.yaml`](../configs/larger_accelerator.yaml) and the build
configuration. It writes `pta_larger_bank.gds`, `pta_larger_bank.svg` and
`larger_layout_report.json`. `pta all` runs the same step and adds all three files to the
portal bundle. The card gives local placement offsets in micrometres (`status: local`).

The drawing places the 16-lane bank with the project's model cells at the floorplan
columns: 128 TFLN MZM cells at 127 µm line pitch within each lane, 16 ring muxes and 16
homodyne hybrids, with the lanes at 1266 µm pitch (y = −9495 to +9495 µm). A placeholder
18 × 124 µm slab marks the freeform core site on the grown region (the golden build stays
at 20 µm); the 16-lane core scatterer is not solved. The 1×16 MMI star
splitter sits at x = 10569 µm, 300 µm right of the core output, with its 16 outputs
facing the hybrid LO_IN column at x = 12399 µm. One LO feedthrough route enters at the
top edge at x = 10369 µm and turns through a 40 µm bend into the splitter input.

16 monotonic S-bend routes connect splitter output `i` to hybrid `i` over a 1670 µm
horizontal run, so lane order is preserved. The report reads the saved GDS back: it
checks every top-level cell reference origin and transform, measures the fan-out
routes from their drawn `sin_core` polygons, and measures the LO feedthrough route from
its drawn `sin_core` polygon (endpoints, bend radius, length, envelope check, and drawn
polygon clearance of 101.10 µm to the core site and touch at the splitter input with no
overlap). The measured geometry has 0 crossings,
12.0 µm minimum adjacent centreline spacing (11.20 µm polygon edge gap), 105.0 µm
minimum bend radius and 89.75 mm total route length. The bank has 161 optical ports =
128 signal inputs + 1 LO feedthrough + 32 on-die detector planes, 129 feedthrough fibres
and 0 off-chip LO fibres, counted from placed GDS references. The GDS uses design layers
1/0, 2/0, 10/0, 12/0 and 22/0 only, never the reserved 0/0 layer.

| Check | What it holds |
|---|---|
| `bank` | GDS places all 16 lanes × 8 lines at 1266 µm lane pitch and 127 µm line pitch: 128 MZM, 16 mux, 16 hybrid, 1 core-site placeholder and their inter-cell routes at the planned origins with identity transforms; measured hybrid lane centres occupy −9495 to +9495 µm; GDS bounds stay inside the plan envelope 12.609 × 19.983 mm; envelope matches `larger_accelerator_report.json` |
| `splitter` | The placed 1×16 splitter cell is at its expected origin with 1 input and 16 outputs facing the measured hybrid column; the LO feedthrough route measured from its drawn GDS `sin_core` polygon starts at the top edge, ends at the placed splitter input, has a 40 µm measured bend radius, stays inside the envelope, keeps 101.10 µm drawn polygon clearance to the core site and touches the splitter input with no polygon overlap |
| `fanout` | Drawn GDS route polygons give 16 measured centrelines whose endpoints land on the placed splitter output `i` and hybrid LO_IN `i`; measured lane order is kept; 0 centreline crossings; no overlapping polygons; measured polygon edge gap 11.20 µm, above the 0.25 µm minimum; measured centreline bend radius 105.0 µm, above 40 µm; routes stay inside the envelope and outside the measured core site and hybrid bodies |
| `plan` | 161 optical ports, 128 signal inputs, 1 LO input, 32 detector planes, 129 feedthrough fibres and 0 off-chip LO fibres measured from placed GDS references match the plan report; port centres and directions match; 16 lanes × 8 lines at 40 GBd |
| `layers` | Design layers from the config only; no reserved 0/0 layer |

A bad layout card fails with a clear error: a non-positive offset, a feed offset that
reaches or passes the splitter gap, or a bend radius that leaves no straight run before
the splitter input is refused before a drawing is written. A fan-out run too short for the
40 µm bend rule, a feed bend below 40 µm, a missing bank cell or fan-out route, a moved,
rotated or swapped GDS cell reference, a shortened route polygon, a missing drawn
`sin_core` polygon, a clearance overlap, a stray layer or a plan count mismatch writes a
report with `passes: false` and the failing check named. Drawn route lengths and bend
radii are local geometry; the splitter loss and launch stay the plan model. The core site
is a placeholder; this is not a solved 16-lane core or full-chip DRC sign-off.

## 7. Open items before a larger chip

| # | Open item | Why it blocks a larger chip |
|---|---|---|
| 1 | No solved 16-lane core or full-chip DRC | The local bank drawing places 16 lanes and the LO fan-out (§6.1), but the freeform core is a placeholder slab only. No 16-lane freeform core solve, full-chip routing or foundry DRC/LVS exists |
| 2 | 40 GBd is an assumption | Modulator EO S21, driver, DAC/ADC and skew at 40 GBd are unmeasured. The model output is not a measured rate |
| 3 | HBM option is a placeholder | 16 000 GB/s and 64 GB are local assumptions, not a chosen HBM PHY, controller, stack or package. No memory power or thermal model exists |
| 4 | On-chip LO splitter is a block and a local route | The splitter uses the standalone block model and the fan-out is drawn locally; no measured splitter loss, bend loss, fabrication tolerance or foundry DRC exists for the larger bank |
| 5 | Thermal control is a limit only | The 50 °C target, 1 K tolerance, 16 zones and 60 W cooling placeholder are local choices. No sensor, loop, transient, crosstalk or cooling part is designed or measured |
| 6 | Block partition is a plan | The required and excluded lists state what the PTA uses. No RTL, ASIC or package has been built from them |

## 8. Not in this plan

* The golden chip layout, its bench carrier, module/card and stage-3 laser tile plan
  ([`docs/laser-tile.md`](laser-tile.md)) remain separate plans.
* A solved 16-lane freeform core or full-chip layout: §6.1 is a local placement and
  fan-out drawing with model cells, not a foundry-clean chip.
* A GPU or GPU-like block set: tensor cores, shader cores, caches, rasterizer, display
  or media engines and ray tracing units are not part of the PTA.
* A multi-chip package, network or host system beyond the host link and memory interface.
* Foundry DRC/LVS sign-off, measured parts and a fabricated larger chip.

MIT, © 2026 Dave Cook. See `LICENSE` in the repository root.
