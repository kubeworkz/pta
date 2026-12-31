# PTA — coherent frequency-comb photonic tensor accelerator

Golden-build implementation of [`docs/pta-tiny3d.md`](docs/pta-tiny3d.md): a 4×4 signed
photonic matrix multiplier on three WDM comb lines, laid out with **PhotonForge 2.2** and
handed off to **Tidy3D** for electromagnetic verification and inverse design.

The whole flow runs locally: `pta all` designs the core, assembles the chip, routes it,
checks DRC, solves the circuit, verifies the signed MVM and writes the portal bundle.

```
COMB_SIG_IN_i,k ──► TFLN MZM ──► ring WDM mux ──► freeform core ──► 180° hybrid ──► balanced PD
   (12 fibres)      (V=Vπ eval)     (3 rings)       (4×4, 18×20 µm)     ▲
                                                                        │
                                              COMB_LO_IN_i (off-chip LO comb)
```

## Golden-build results

| Metric | Value |
|---|---|
| Chip | 11.889 × 2.251 mm, 21 blocks, 24 ports, 24 routes |
| Kernel | 4×4 signed complex, K = 3 lines @ 1545/1550/1555 nm |
| Signed MVM error | **0.51 %** worst line (0.06 / 0.10 / 0.51 %) |
| Throughput | 2.4 TOPS at 25 GBd |
| Power / efficiency | 2.62 W, 0.92 TOPS/W, 2184 fJ/MAC |
| Receiver | 48.0 dB SNR, 7.68-bit ENOB |
| DRC | core 140 nm pass; chip 800/250 nm pass — 0.7998 µm width, 0.2988 µm gap measured |

**The throughput, efficiency (TOPS/W) and energy per MAC are model outputs at the assumed
`baud_ghz`, not measurements.** The modulator bandwidth, pair-to-pair skew and DAC/ADC
resolution rows that decide that rate are **TBD** in
[`docs/compact-model.md`](docs/compact-model.md) §2.1.1–§2.1.2, and
[`docs/gpu-pta-integration.md`](docs/gpu-pta-integration.md#confirming-the-speed) states what
would confirm each. No latency is modelled.

## Install

```bash
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Requires Python ≥ 3.10 and `photonforge`, `tidy3d`, `gdstk`, `numpy`, `scipy`, `pyyaml`.

## Quick start

```bash
pta all                      # design → layout → DRC → verify → metrics → bundle
pta all --no-drc             # skip the polygon DRC (faster iteration)
pta design --set N=8 --set wavelengths_um=[1.54,1.55,1.56,1.57]
pta layout && pta verify && pta metrics
pta bundle                   # repackage existing artifacts
pta bundle --touchstone      # repackage, exporting and bundling the Touchstone files too
pta bundle --veriloga        # repackage, bundling the Verilog-A sources and their provenance
pta touchstone               # per-line Touchstone S-params from the existing chip npz (no solve)
pta veriloga                 # Verilog-A network, hybrid, MZM and photodiode modules (no solve; OSDI)
pta veriloga --compile       # the same modules, compiled with openvaf, source hash recorded
pta host-interface           # the electrical contract the host die must provide (JSON, no solve)
pta cpo                      # the in-package optical link to the host GPU chiplet (JSON, no solve)
pta deck                     # electrical DRC and LVS deck on the chip GDS (no solve)
pta submission               # layer map and device list for a fab, checked (no solve)
pta frame                    # die frame: seal ring, die edge and fill, checked (no solve)
pta test-structures          # optical test structures: rings, cutbacks, kerf, marks (no solve)
pta bench-carrier            # probe-card/carrier fan-out for the 80 pads, checked (no solve)
pta pdk                      # cell library: every device against its cell, checked (no solve)
pta em-blocks                # which block models came from an EM solve, checked (no solve)
pta em-plan                  # the order the EM solves the build still needs (no solve)
pta g6                       # score the 2 % MVM gate and EM/surrogate agreement (no solve)
pta throughput               # scaling options: TOPS, power and die per lever, checked (no solve)
pta module-card              # stage-2 module/card: driver, TIA, data, clock, MCU, link, memory (no solve)
pta laser-tile               # stage-3 in-package laser tile and fibre feedthrough plan, checked (no solve)
pta laser-package            # stage-3 package drawing: tile, feedthrough, fibres and border, checked (no solve)
pta larger-accelerator       # larger-accelerator plan: HBM-class memory, on-chip LO, thermal control (no solve)
pta larger-layout            # larger bank drawing: 16 lanes, 1x16 LO fan-out, geometry checks
pytest                       # regression suite
```

Options are accepted before or after the subcommand: `--config FILE`, `--set KEY=VALUE`
(repeatable), `--out DIR`, `--inputs FILE.npz`, `--core FILE.npz`, `--seed N`, `--no-drc`.
`--out DIR` also moves the portal bundle, which `pta bundle` writes there and falls back
to `dist` only when `--out` is omitted.

Point the pipeline at an electromagnetic core with `pta all --core artifacts/core_smatrix.npz`;
the schema is the one `pta design` writes, so the Tidy3D S-matrix drops in without code
changes. The shipped `artifacts/core_smatrix.npz` is the 2-input Meep replica on its 6 x 6 um
region, not a golden 4 x 4 core, so the golden config refuses its density -- expected shape
(450, 500), got (150, 150) -- and it needs that geometry on the command line:

```bash
pta all --core artifacts/core_smatrix.npz \
  --set N=2 --set design_lx=6 --set design_ly=6 --set port_pitch=2.0
```

A core from `pta design`, or the golden import below that overwrites that path, is on the
golden 18 x 20 um region (`N = 4`) and needs none of those overrides.

A core file also records the design region it was solved on, as `design_lx`, `design_ly` and
`dl_opt` in um. `--core` refuses a core whose region differs from the config's even when the
density shapes match, and names both regions and pixel steps. A core solved on a different
comb-line count is refused the same way: the error names the core's count, the config's
count and the configured wavelengths, and `--set wavelengths_um=[...]` matches it. Cores
written before those keys existed carry no region and still ingest when their density shape
matches the config grid, since the keys only sharpen that error.

`pta metrics --core artifacts/core_smatrix.npz` takes the same four overrides on the replica;
it counts the pads the build applies and prints that count with the other metrics, without
rebuilding the chip.

```bash
pta import-em --density optimized_density.npy --monitors tidy3d_results/
pta all --core artifacts/core_smatrix.npz
```

The monitor directory holds `verify_in0..N-1.npz`, one per input port, with a complex
`amplitudes` array of shape `(K, N)` (`amplitudes[k, o]` = transmission to `OUT_o` at line
`k`) and optionally `freqs_hz`. The density is a `(cfg.nx, cfg.ny)` map in `[0, 1]`, saved
as `.npy` or as `.npz` with a `density` key. `import-em` checks the grid, assembles the
reciprocal S-matrix, refuses a non-passive result and writes `core_smatrix.npz` with the
density attached. An ingested core is held to the 0.6 µm stub-landing limit rather than the
surrogate's 6 µm, so its ports must reach the access waveguides.

When the solved `SimulationData` files are available, extract and import them directly — no
manual monitor export:

```bash
pta import-em --design-data design.hdf5 \
  --verify-data verify_in0.hdf5 verify_in1.hdf5 verify_in2.hdf5 verify_in3.hdf5
```

The command reads the four verification files' `out_0..N-1` mode monitors (`direction="+"`,
mode 0) and maps the design result's optimised custom medium back to a density. Both
`CustomMedium` and `CustomAnisotropicMedium` are accepted (the `xx` component by default),
as are `InverseDesignResult.sim_last`, `SimulationData` and a raw `Simulation`. The mapping
uses the result's `design_region.eps_bounds`, falling back to the SiO2/SiN values; pass
`--structure-name` if the design data contains more than one custom medium. From Python,
`extract_density` also accepts an explicit density array or an `eps_bounds=` override, and
`import_from_simulation_data` performs the whole import.

## Tidy3D inverse-design chain

`run_design_submit_v8.py` is the runner: it builds and validates the adjoint problem,
optimises the freeform mask, exports the mask as GDS and `SimulationData`, re-runs the four
verification simulations, then calls `pta import-em` and `pta all --core`.

The installed `tidy3d` 2.12 accepts only one frequency per inverse-design metric and rejects
a source-free design simulation, so the comb is an `InverseDesignMulti`: **one simulation
per comb line and input port**, each with its own mode source at that line's frequency and
`out_*` monitors sampled at that line only. One optimiser step updates the density every
simulation shares.

The objective is the per-line, phase-invariant overlap with balanced lane gains. Each
`(line, input)` column contributes its aligned overlap `|<t, g>|` with
`t = W[k][:, j]·e^{iφ_ref[k]}`, and a line scores
`N·(Σ_j |<t_j, g_j>|)² / (Σ_j ‖t_j‖² · Σ_j ‖g_j‖²)`, minus a throughput shortfall. That is what the
receiver can actually see: the verification gate trims each lane's phase and divides every
output by its lane-0 pilot, so a common gain per line and per-lane phase are free, but a
gain difference between lanes is not. By Cauchy-Schwarz the score reaches `N` only when
every column matches its target up to a per-lane phase and all lane gains are equal. The
design region carries the conic filter
(`radius = drc_min_feature = 0.14 µm`) and tanh projection with the advertised beta schedule
(`2.0·1.08^step`, one beta per step), plus an erosion/dilation penalty at the 0.14 µm
freeform scale so the mask is binarised while it is optimised. Every port is seeded with a
0.4 µm landing so the mask stays connected within the 0.6 µm ingested-core limit.

```bash
PTA_STEPS=4 python run_design_submit_v8.py        # epoch count (default 1)
PTA_ESTIMATE_ONLY=1 python run_design_submit_v8.py   # cost estimate, no solve
PTA_RESUME=1 PTA_START_STEP=4 PTA_STEPS=37 python run_design_submit_v8.py   # 3 epochs done; run steps 4-40
```

**Cost.** One epoch bills about **3.9 FlexCredits** (12 simulations at ~0.32 each, adjoint
solve included) and each verification simulation about **1.4**, so the full 40-epoch
schedule plus the four verification runs is roughly **160 credits**. `PTA_ESTIMATE_ONLY=1`
reports only the forward upload of one task (0.074) and understates an epoch by about 4×;
treat 3.9 as the planning number.

Each epoch's per-task `SimulationData` is written to
`artifacts/tidy3d/epochs/epoch_NN/` as the step finishes (about 22 MB per epoch), because
those results are not retrievable from the portal afterwards.

**When the balance runs out**, the API rejects the next task submit with HTTP 400 / code
`4000000009` ("You do not have enough FlexCredits … Balance is X, Y is reserved … expected
to cost Z"). The optimizer aborts and the script exits non-zero. No density, GDS or
verification artifact is written by that attempt — those are produced after the loop — but
the epochs that did finish are in `artifacts/tidy3d/design_v8_history.hdf5`. Top up and
continue with `PTA_RESUME=1 PTA_START_STEP=<completed epochs + 1> PTA_STEPS=<40 - completed epochs>`. Set `PTA_STEPS` explicitly: it defaults to 1, so a resume without it runs one step and then goes on to verification. The 3 saved epochs were scored with the earlier per-task overlap, so their stored objective values use the old score; a resume keeps their design parameters and applies the corrected per-line score from step 4.

Before the full-core solve, upload `tidy3d/tidy3d_validate_straight.json` and work through
[`docs/tidy3d-validation.md`](docs/tidy3d-validation.md): a straight guide must show a
forward amplitude near 1, a weak backward direction and a linear phase slope. Run
`python -m pta.validate_straight <result.hdf5>` for the numeric report.
`notebooks/mode_monitor_normalization.ipynb` reproduces the normalization part of that report:
one slab simulation compares a 2.0 µm and an 8.0 µm monitor on the same plane and fits the
group index from the phase slope.

A straight-guide reading is only as good as the mode that launched it. §7 of
[`docs/compact-model.md`](docs/compact-model.md) refuses to quote this one as attenuation
until the launch is separated from the guide, and
[`notebooks/straight_guide_width_sweep.ipynb`](notebooks/straight_guide_width_sweep.ipynb)
is the test that would separate them: it solves the cross-section at several monitor widths
and predicts what a wide-source run reads. It needs `tidy3d >= 2.10`; the mode-solver half
runs without an account, and the FDTD half is the part that costs credits.

`notebooks/inverse_design_multi_two_line.ipynb` builds the runner's `InverseDesignMulti`
problem at a size that fits a budget — two comb lines, two ports, one shared density — and
stops before any solve: it assembles the jobs, checks that each one is uploadable and prices
an epoch, so the shape of what `run_design_submit_v8.py` submits can be inspected without
spending credits.

## Artifacts (`artifacts/`, zipped into `dist/pta_portal_bundle.zip`)

| File | Portal | Contents |
|---|---|---|
| `pta_chip.gds` | PhotonForge | Full chip: SiN core, TFLN slab, heaters, RF pads, device marker |
| `pta_core.gds` | PhotonForge / Tidy3D | Freeform core only, for the inverse-design loop |
| `lo_splitter.gds` | PhotonForge | 1×N MMI star coupler, standalone |
| `core_smatrix.npz` | — | Core S-matrix, density map, target weights, backend label, solved design region (`design_lx`, `design_ly`, `dl_opt`) |
| `chip_smatrix.npz` | — | Full-chip circuit S-matrix, `(K, P, P)` complex |
| `touchstone/*.s24p` | any circuit simulator | One Touchstone file per comb line; optical complex amplitudes, `R 1` placeholder. Written by `pta touchstone`, not `pta all` |
| `layout_manifest.json` | PhotonForge | Bounding boxes, ports, connections, per-block model status, the drawn electrical/thermal pads (`terminals`) and the net each carries (`nets`), padded-port (core report) warnings |
| `host_interface.json` | host die | The electrical contract of `docs/compact-model.md` §2.1 as data: MZM pairs, heater channels and detector channels naming drawn pads in `terminals`; each detector channel also names its optical detector plane; the parameters the tree does not model stay `null` under `tbd` (the open questions, and what would close each, are the checklist in §2.1.6 of `docs/compact-model.md`). Written by `pta host-interface`, not `pta all` |
| `cpo_link.json` | host package | The co-packaged optical path of `docs/compact-model.md` §2.2: the three one-way package segments (each `source: assumption`, no connector or chiplet exists to measure), the 24-lane port map, the power reaching each signal and LO port, the receiver cost with the laser-power alternative, and the mux trim reach in kelvin at `optics_temperature_c`, at the model's heater and derated to `heater_mw_per_pi_design`. Written by `pta cpo`, not `pta all`; ports are checked against the layout manifest when there is one |
| `drc_core.json`, `drc_chip.json` | PhotonForge | Width, gap, cross-reference spacing, opening, shorts and connectivity defects |
| `layer_map.json`, `device_list.json` (+ `.csv`) | fab | Every layer and datatype `pta_chip.gds` draws, and every instance with its position, size, port count and layers, as the two tables a submission asks for. `submission_report.json` holds the checks (a layer no one mapped, a name two instances share, a drawn box that is not the manifest's). Written by `pta submission`, and by `pta all` too |
| `deck_drc.json`, `deck_lvs.json` | fab | The electrical deck on the built chip: heater and RF width, space and pad size, and the drawn nets against the ones in `layout_manifest.json` (pad on no metal, pad not wired to its device, short, floating metal, opening). The deck file is `configs/electrical_deck.yaml` and its `status` reads `local`: these are our rules, not a foundry deck. Written by `pta deck`, and by `pta all` too |
| `pta_frame.gds`, `frame_report.json` | fab | The die frame drawn around the chip: the seal ring, the die edge and the dummy fill, on three layers of their own. The report checks the die against a shuttle's field, the ring's closure, the design's clearance, the scribe lane, the fill and the frame's layer set. Card is `configs/die_frame.yaml` and its `status` reads `local`. Written by `pta frame`, and by `pta all` too |
| `pta_test_structures.gds`, `test_structure_report.json` | fab | Ring monitors, cutback loss guides, kerf pairs and four alignment marks, drawn on one block beside the die. The report checks each ring's radius, width and bus gap, each guide's length, each kerf pair's gap, the mark count and size, the slot grid, the block's layers and its fit in the field. Card is `configs/test_structures.yaml` and its `status` reads `local`. Written by `pta test-structures`, and by `pta all` too |
| `pta_bench_carrier.gds`, `pta_bench_carrier.svg`, `bench_carrier_report.json` | bench | Probe-card/carrier fan-out for the 80 pads: one 40 × 40 µm die-side footprint and one 300 × 300 µm test point per pad in two rows at 500 µm pitch, one 12 µm leader per pad and a closed carrier border. The SVG is a simple preview of the same drawing with TP labels. The report holds the pad map (pad, net, role, test point, row, column) and checks the pads, test points, leaders, layers and outline. Card is `configs/bench_carrier.yaml` and its `status` reads `local`. Written by `pta bench-carrier`, and by `pta all` too |
| `pdk_report.json` | fab | The cell library the layout is built from: each cell kind's variants with their layers, size and ports, checked against every device: its kind, its layers, its size, its ports on metal, the layer map's names and that each placement is the cell itself. Card is `configs/pdk_cells.yaml` and its `status` reads `local`. Written by `pta pdk`, and by `pta all` too |
| `em_block_report.json` | fab | Which block models came from an EM solve: every block's label held to the artifact that produced it — the core npz's backend string, the manifest's per-kind summary, the core matrix's port count, its reciprocity and its passivity, and the chip matrix's own backend — with the kinds still models listed as gaps. Card is `configs/em_blocks.yaml` and its `status` reads `local`. Written by `pta em-blocks`, and by `pta all` too |
| `em_solve_plan_report.json` | fab | The order in which an EM solve should replace the models: one ranked step per block kind, with the reason for its place, the ports the solve monitors, the solver and the acceptance line the solve has to meet. It is checked against the manifest and the evidence report: a kind with no step, a rank gap, a port pattern the block does not have, or a top step already solved fails. Card is `configs/em_solve_plan.yaml` and its `status` reads `local`. Written by `pta em-plan`, and by `pta all` too |
| `throughput_report.json` | — | What the next TOPS cost: one option per lever (lanes, comb lines, baud, laser efficiency, electrode length), each evaluated by the system model on this build's config with its power, die area and dies per wafer, held to the card's power and area limits, to its own ranking of the best option, and — for the baseline row — to the layout manifest's die, lane and line counts, the same manifest `pta em-plan` reads. The card's `field` section quotes the published parts (`docs/gpu-pta-integration.md` §6) that its `target` options are held to, and the report counts both sides in MACs — this model's TOPS counts a multiply and an add separately — says which basis it used, and fails a target that is behind its part on both throughput and efficiency. It also says how far the target's die sits outside the limits. Every figure is a model output at that option's baud rate, not a measurement. Card is `configs/throughput_options.yaml` and its `status` reads `local`. Written by `pta throughput`, and by `pta all` too |
| `module_card_report.json` | — | Stage-2 module/card plan (`docs/module-card.md`): 12 drive pairs in 2 custom driver chips (10.0 Vpp differential, 0.735 W), 4 balanced pairs in 1 TIA chip, 12 DAC and 12 ADC channels in 3 + 3 chips at 8 bits and 25 GS/s, 36 heaters in 3 heater driver chips, 80 pad count checked against the layout manifest, one shared 25 GHz clock with a 4 ps skew limit, a 63 GB/s per direction host link, and memory choice `local_dram` (640 GB/s shared, 4 GB) over host DRAM (63 GB/s per direction) for the 300 GB/s in + 300 GB/s out raw streams. The power section adds local placeholder estimates for TIA, clock, control MCU, host link and local DRAM (2.850 W total), marked `status: local`, for a whole-card estimate of 4.275 W without laser and 5.47 W with it. Every figure is a plan or model output, not a measurement. Card is `configs/module_card.yaml` and its `status` reads `local`. Written by `pta module-card`, and by `pta all` too |
| `laser_tile_report.json` | — | Stage-3 in-package laser tile and fibre feedthrough plan (`docs/laser-tile.md`): 3 CW seed lasers (one per 1545/1550/1555 nm line), 239.09 mW optical launch (48.00 mW signal + 191.09 mW LO), 1.195 W wall-plug and 0.956 W waste heat, and a 16-fibre feedthrough (12 signal left, 4 LO right; 8 detector planes stay on die). The 3.30 dB one-way package budget, 2.72 dBm signal / 13.49 dBm LO at the chip, ENOB 7.68 -> 7.21 bits and 8.55 mW/line recovery are read from `pta cpo`. The tile partition, monitor taps, ferrule, 127 µm pitch and 80 °C local face limit are marked local assumptions; every figure is a plan or model output, not a measurement. Card is `configs/laser_tile.yaml` and its `status` reads `local`. Written by `pta laser-tile`, and by `pta all` too |
| `pta_laser_package.gds`, `pta_laser_package.svg`, `laser_package_report.json` | — | Stage-3 local package assembly drawing (`docs/laser-tile.md`): chip bounds from `layout_manifest.json`, a tile left of the chip with 3 laser blocks, 4 LO combiners and 16 monitor taps, two feedthrough blocks at the chip edges, 12 straight signal fibres to the left edge, 4 LO fibre routes above the chip and down the right side, and a closed package border on six local layers (40/0–45/0). The GDS is `pta_laser_package.gds` and the SVG is a simple labelled preview. The report checks `ports`, `tile`, `feedthrough`, `fibres`, `outline` and `layers`: 24 optical ports, 16 fibre polygons with manifest endpoints, 0 crossings, 0 chip-interior entries, 127 µm pitch match and 0 detector fibres. Route lengths are local geometry only; the optical loss stays the `pta cpo` 0.60 dB assumption. No package, fibre attach or measurement exists. Card is `configs/laser_package.yaml` and its `status` reads `local`. Written by `pta laser-package`, and by `pta all` too |
| `larger_accelerator_report.json` | — | Larger-accelerator plan (`docs/larger-accelerator.md`): 16 lanes × 8 comb lines at 40 GBd, 163.84 TOPS, 31.59 W model, 5.19 TOPS/W, 7.34-bit ENOB and a 12.61 × 19.98 mm die envelope (251.97 mm², 99 gross dies per 200 mm wafer), inside the 150 W / 600 mm² limits. Raw 8-bit streams are 5 120 GB/s in + 5 120 GB/s out = 10 240 GB/s: the stage-2 local DRAM (640 GB/s) and HBM3-class placeholder (3 350 GB/s) do not fit; the selected `hbm4_class` placeholder (16 000 GB/s shared, 64 GB, 8 W) does. One LO feedthrough fibre feeds an on-chip 1×16 MMI star splitter (12.24 dB split loss from `smodels.lo_splitter_model`; 129 feedthrough fibres, 161 optical ports). Thermal target is 50 °C with 1 K tolerance, 16 lane zones, 304 heaters, 10.20 W tile waste heat and a 60 W local cooling placeholder. Exactly 16 PTA blocks are required; 8 GPU-only blocks (tensor/shader cores, caches, rasterizer, display/media and ray tracing) are excluded. Scale, memory options, LO placement and thermal numbers are local assumptions or model outputs, not measurements. Card is `configs/larger_accelerator.yaml` and its `status` reads `local`. Written by `pta larger-accelerator`, and by `pta all` too |
| `pta_larger_bank.gds`, `pta_larger_bank.svg`, `larger_layout_report.json` | — | Larger-accelerator local bank layout (`docs/larger-accelerator.md` §6.1): 16 lanes × 8 lines at 1266 µm lane pitch and 127 µm line pitch with 128 TFLN MZM cells, 16 ring muxes, 16 homodyne hybrids and a placeholder slab at the unsolved freeform core site; one 1×16 MMI star splitter at x = 10569 µm facing the hybrid LO_IN column; one LO feedthrough from the top edge with a 40 µm bend; 16 monotonic S-bend fan-out routes over 1670 µm. The GDS is `pta_larger_bank.gds`, the SVG is a labelled preview, and the report reads the saved GDS back to check `bank`, `splitter`, `fanout`, `plan` and `layers`: all top-level cell reference origins and transforms are checked against the plan; feedthrough endpoints, bend radius, envelope clearance, drawn polygon clearance to the core site and touch at the splitter input are measured from the placed GDS feedthrough polygon, and fan-out endpoints, lane order, 0 crossings, bend radius and clearance are measured from the placed GDS route polygons. GDS bounds stay inside the plan envelope 12.609 × 19.983 mm (251.97 mm²); measured geometry gives 12.0 µm minimum adjacent centreline spacing (11.20 µm polygon edge gap), 105.0 µm minimum bend radius, 161 optical ports = 128 signal + 1 LO + 32 on-die detector planes counted from placed GDS references, 129 feedthrough fibres, 0 off-chip LO fibres, design layers only (1/0, 2/0, 10/0, 12/0, 22/0; no reserved 0/0). The drawing uses model cells and local offsets; the freeform core is not solved, and no foundry DRC/LVS or measurement exists. Card is `configs/larger_layout.yaml` and its `status` reads `local`. Written by `pta larger-layout`, and by `pta all` too |
| `verification.json` | — | Per-line ideal vs measured MVM, lane calibration, pass flag |
| `metrics.json` | — | TOPS, power breakdown, SNR, ENOB, padded-port count, process-variation margin (`variation`: detuning, trim power, yield) |
| `tidy3d_design_spec.json` | Tidy3D | Adjoint problem: stack, region, grid, targets, conic filter + beta schedule, penalty, objective |
| `tidy3d/tidy3d_verify_in*.json` | Tidy3D | Forward 3D FDTD of the core, one per input port |
| `tidy3d/tidy3d_validate_straight.json` | Tidy3D | Straight SiN waveguide for the direction/normalization check |
| `veriloga/*.va` | any OSDI simulator (openvaf + ngspice) | Chip network (one module per line), homodyne hybrid, push-pull MZM, baseline photodiode (responsivity, junction capacitance, dark current). Written by `pta veriloga`, not `pta all`; in the bundle only with `--veriloga`, as sources |
| `portal_manifest.json`, `README_UPLOAD.md` | both | File index (size and sha256 per file) plus upload checklist and build summary (including `port_pads`) |

The zip keeps `tidy3d/`, `touchstone/` and `veriloga/` as folders, so each `files` entry in
`portal_manifest.json` gives a file's whole path inside the archive
(`tidy3d/tidy3d_verify_in0.json`, `touchstone/pta_chip_line0_1545nm.s24p`); artifacts that
sit directly under `artifacts/` keep their plain names. The manifest declares
`schema: pta.portal_bundle.v1`, the version in which `name` means that archive path.

`touchstone/` and `veriloga/` are the exceptions in this table: `pta all` writes neither, and
the bundle only carries them when asked (`--touchstone`, `--veriloga`). `pta touchstone` converts an existing
`chip_smatrix.npz` into per-line files, so it re-reads a result instead of solving anything and
spends no solve credits -- run `pta all` first, then export. Add `--touchstone` to `pta bundle`
to run that export and pack the files (plus `touchstone_index.json`) into
`dist/pta_portal_bundle.zip` under `touchstone/`; plain `pta bundle` and `pta all` still leave
them out.

`pta veriloga` emits the four modules from the existing `chip_smatrix.npz` and the
configuration, so it also solves nothing. The MZM drive convention it implements is settled in
[`docs/compact-model.md`](docs/compact-model.md) §6. They are OSDI sources, so they compile
and simulate:

```bash
openvaf artifacts/veriloga/pta_homodyne_hybrid.va    # -> pta_homodyne_hybrid.osdi
ngspice -b tests/veriloga_smoke.sp                   # pre_osdi + op, PD_POS/PD_NEG printed
```

`tests/test_veriloga_smoke.py` runs that pair and checks the hybrid's four output nodes
against `smodels`, compiles all four modules, and also simulates the 24-port
`pta_chip_network` from a generated netlist (one `COMB_SIG_IN` pair driven, the rest
grounded, `PD_*` left open) against `chip_smatrix.npz`; it skips when `openvaf` or `ngspice`
is missing. OpenVAF comes from openvaf.semimod.de and ngspice from the SourceForge files; on
this machine they are `%USERPROFILE%\opt\openvaf` and `%USERPROFILE%\opt\ngspice-47\Spice64\bin`,
both on the user PATH. OpenVAF needs the system linker on Windows (`link.exe` on PATH,
`msvcrt.lib` on `LIB`), which the test finds through `vswhere`. `tests/test_veriloga.py` additionally parses
the emitted equations and compares them against `smodels` and `chip_smatrix.npz`, so the
numbers are covered on a machine without a simulator. The network modules drive only the
`PD_*` nodes, because the photodiodes terminate them; drive the `COMB_*_IN` pairs and ground
the ones you leave idle.

An `.osdi` says nothing about the source it came from, so `pta veriloga --compile` records it:
`veriloga/veriloga_build.json` holds the sha256, size and build time of each module's source,
and every `pta veriloga` or `pta bundle --veriloga` afterwards prints a `pta: warning:` for
each binary that no longer matches the `.va` beside it (or has no record at all). It warns rather than fails — the
sources are the deliverable, the binaries are optional — and `--compile` refreshes both.

`pta bundle --veriloga` packs the four `.va` files under `veriloga/` and records their
provenance in `portal_manifest.json` (the `chip_smatrix.npz` name, size and sha256, the comb
lines, the network module names and the constants baked into the modules). It never packs an
`.osdi`, `.lib` or `.exp`: those are one platform's openvaf build, so they go stale on any
other machine — compile the sources where you run them.

## What is verified vs modelled

| Item | Status |
|---|---|
| Chip assembly, routing, port map | **Verified** — PhotonForge circuit solve, 24 ports; no crossings from the gdstk shorts check, and no route nearer than the joint width from cross-reference spacing, both in `src/pta/drc.py` |
| Signed MVM arithmetic | **Verified** — 0.51 % worst error through the full circuit model |
| Reciprocity, passivity | **Verified** — exact by construction, asserted in tests |
| DRC | **Approximate** — exact 140 nm core (width, gap, opening) and 800/250 nm routing checks with declared-joint spacing, not the foundry deck |
| Freeform core S-matrix | **Surrogate** — analytic, reciprocal, passive, 60 mrad phase error; EM solve pending |
| MZM, rings, hybrid, splitter | **Analytic models** — labelled `analytic` in `layout_manifest.json` |
| System metrics | **Model** — laser/RF/conversion/thermal budget, shot-noise-limited receiver |

The core block carries `em_verified` only when a solve produced its S-matrix: the surrogate
golden build labels it `analytic` like every other block, and after the Tidy3D run its
extracted S-matrix replaces the surrogate and the label becomes accurate for the fabricated
mask. `layout_manifest.json`'s `core_backend` records the raw backend either way. `pta em-blocks` holds those labels to the artifacts and writes `em_block_report.json`: on this
build it reports 0 of 4 kinds solve-backed, so the gap is a number in a file and not a caveat in
a paragraph.

## WDM mux solve plan (setup estimates)

The WDM mux setup is an estimate, not a result. The plan uses six Tidy3D tasks: one per ring and
launch port. To place each ring on its comb line (1545, 1550 and 1555 nm), the plan shifts the
radius offsets to +34.6, +81.8 and +129.2 nm from 12.0 µm (radii 12.035, 12.082 and 12.129 µm),
using `ring_q` = 263 from the ring 0 wide-band fit. Verification trials at the final radii
fitted 1545.015 nm (+15.3 pm, Q 251.84) for ring 0, 1549.994 nm (-5.6 pm, Q 248.92)
for ring 1, and 1555.000 nm (+0.3 pm, Q 245.98) for ring 2; all three are within
20 pm of their comb lines. The cost estimate is 11.26 credits for all six
tasks. No mux task has been submitted. See [`docs/mux-em-solve-plan.md`](docs/mux-em-solve-plan.md)
for the plan and acceptance checks.

## Configuration

`configs/pta.yaml` holds the golden-build values; every field of `AcceleratorConfig` can be
overridden with `--set`. Key knobs: `N`, `wavelengths_um`, `mod_length_mm` (mm; the
`mod_length_um` the model quotes is derived from it), `v_pi_l` (V·cm), `ring_q`,
`ring_radius_um`, `baud_ghz`, `laser_mw_per_line`, `lo_boost_db`, `alpha_scale`,
`trim_budget_mw` (power per TiN trimmer), and the DRC rules (`drc_min_width`, `drc_min_gap`,
`drc_freeform_um`). DAC resolution is not among them: there is no `dac_bits` field to set, and
§2.1.1 of `docs/compact-model.md` leaves it TBD for the host.

`target_mode` selects the core target matrices. The default is `shared_hadamard`, and
`configs/pta.yaml` uses it. In this mode every comb line uses the same real orthogonal
matrix: `0.5 * H4` for `N = 4`, a normalized Sylvester Hadamard matrix for other
power-of-two `N`, and a normalized real Hartley matrix for other `N`. To use the legacy
random targets, where each comb line gets a different matrix from the configuration seed,
set `target_mode: random` in `configs/pta.yaml` or pass `--set target_mode=random` on the
command line. G6 and `--core` ingest reject a core whose weights do not match the selected
mode. Use `--set target_mode=random` to ingest an old random-weight core, or re-export the
core for `shared_hadamard`.

`configs/process.yaml` holds the process card the variation margin reads: four effective-index
sensitivities (per µm of geometry, per K) and the six 1σ tolerances plus the trimmer's
efficiency sigma. They are order-of-magnitude placeholders, not EM or fab data, which is why
they are a file and not constants -- an EM sweep or a corner lot is a YAML edit, and
`metrics.json`'s `variation.assumptions.source` records which card produced the numbers. The
card is resolved next to `src/`, not in the working directory, so `pta metrics` quotes the
same margin from anywhere; every command that runs the pipeline (`design`, `layout`,
`verify`, `metrics`, `all`) accepts `--process PATH` to point at another card -- it changes
the `variation` block in `metrics.json` only, never the geometry -- and a path that does not
exist is an error rather than a quiet fallback to the placeholders.

The per-trimmer power budget is **not** a process assumption and is not in the card: it is
`trim_budget_mw` in `configs/pta.yaml`, charged once in the power table and used as the yield
criterion, so the two cannot disagree about what a trimmer may burn. `metrics.json` records
where it came from under `variation.tuning.budget_source`. The layout draws each heater at
nominal geometry and does not size it from the budget -- there is no measured π-per-mW or
length dependence to size against yet (see §6 of `docs/compact-model.md`).

## Repository layout

```
configs/pta.yaml        golden-build configuration
configs/process.yaml    placeholder process card: sensitivities + 1σ tolerances
docs/                   design document + this implementation plan
src/pta/
  config.py             frozen config, YAML round-trip, artifact names
  weights.py            target matrices, quantization, tiling
  core.py               core S-matrix, density map, fidelity, physics report
  polygons.py           density → GDSII polygons
  pdk.py                PhotonForge technology and layers
  blocks.py             MZM, ring mux, hybrid, splitter, S-bend connector
  smodels.py            per-block S-matrices and DataModels
  layout.py             floorplan, routing, chip assembly, GDSII export
  drc.py                width, gap, spacing, opening, shorts, connectivity
  verify.py             homodyne reconstruction, calibration, signed MVM
  g6.py                 gate G6: 2 % MVM limit and surrogate kernel agreement
  metrics.py            TOPS, power, SNR, ENOB, Pareto sweep
  throughput.py         scaling options: TOPS, power and die per lever
  module_card.py        stage-2 module/card plan: driver, TIA, data, clock, MCU, link, memory
  laser_tile.py         stage-3 in-package laser tile and fibre feedthrough plan
  laser_package.py      stage-3 package assembly drawing: tile, feedthrough, fibres, border
  larger_accelerator.py larger-accelerator plan: HBM-class memory, on-chip LO, thermal, block list
  larger_layout.py      larger bank layout: 16 placed lanes, 1x16 splitter fan-out, geometry checks
  variation.py          process-variation margin, closed form from the process card
  t3d.py                Tidy3D design spec, inverse-design chain, verification sims
  em_import.py          solved-core import from density + monitor data
  bundle.py, io.py      portal bundle, npz interchange
  pipeline.py, cli.py   orchestration and command line
run_design_submit_v8.py Tidy3D adjoint -> import-em -> four verification runs
tests/                  config, physics, DRC, pipeline regression tests
```

## Limitations

* The freeform core is an analytic surrogate until the adjoint converges: the current run has
  3 of the spec's 40 epochs, and the EM-imported kernel still fails the 2 % MVM gate.
  `run_design_submit_v8.py` resumes from `artifacts/tidy3d/design_v8_history.hdf5`.
* DRC is morphological, not the foundry deck; re-run the PDK rules before tapeout.
* The LO comb is delivered off chip to each hybrid (24 ports); the on-chip 1×N splitter is
  delivered separately because its fan-out cannot be routed crossing-free in this floorplan.
* Driver/TIA ASICs are out of scope for v0.1. The stage-2 module/card plan is
  [`docs/module-card.md`](docs/module-card.md), and no board, module or ASIC exists. The
  package is a budget, not a design: `pta cpo` states the in-package path to a GPU optical
  chiplet with three assumed segment losses (`docs/compact-model.md` §2.2). The stage-3
  laser tile and fibre feedthrough have a checked local assembly drawing (`pta
  laser-package`; [`docs/laser-tile.md`](docs/laser-tile.md)), but no connector, fibre
  array, laser tile, feedthrough part or chiplet exists. The next larger-accelerator plan
  is [`docs/larger-accelerator.md`](docs/larger-accelerator.md), with a local 16-lane bank
  and LO fan-out drawing in §6.1; no solved 16-lane core, foundry-clean chip, HBM-class
  memory interface, measured splitter or cooling part exists.

See [`docs/implementation-plan.md`](docs/implementation-plan.md) for phases, gates, the
decision log and the risk register.

## Licence

MIT, © 2026 Dave Cook. See [`LICENSE`](LICENSE).
