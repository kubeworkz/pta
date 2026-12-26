# Stage-1 bench system

Status: **plan only**. No board, probe card, fibre array or measurement exists yet. The pad fan-out drawing `artifacts/pta_bench_carrier.gds` is generated from the layout
manifest; it maps the 80 pads to 80 test points for the DC probe test (§4). Its SVG
preview `artifacts/pta_bench_carrier.svg` shows the same pad map and test point rows
without a GDS viewer. This document
defines the first bench: the photonic chip plus bench instruments, bench DAC/RF boards
and TIA/ADC evaluation boards, with no custom electronics. Stage 2 is the custom
driver/TIA module. Every number below is read from `configs/pta.yaml`,
`artifacts/layout_manifest.json`, `artifacts/host_interface.json` and
`artifacts/bench_carrier_report.json` of the golden build.

## 1. What stage 1 proves

Stage 1 closes the four open measurements of `docs/gpu-pta-integration.md`
("What the bench has to measure"), in this order:

1. Heater efficiency at temperature (25, 40, 65 °C).
2. EO `S21` and `V_π` at the drive rate.
3. The twelve-pair eye at 25 GBd.
4. End-to-end latency.

It also proves the optical chain (signal comb in, mux, core, hybrid, detection) and the
lane-trim sequence at 25 GBd. It does **not** shrink the chip, and it does not replace the
foundry DRC/LVS deck.

## 2. DUT as the bench sees it

| Item | Value |
|---|---|
| Die | 11.889 × 2.251 mm, 21 blocks, 24 optical ports |
| Signal comb input | 12 edge ports `COMB_SIG_IN_{i}_{k}` on the left edge (x = 0), TE, 0.8 µm SiN |
| Signal comb power | 4 mW per line at the port, lines at 1545 / 1550 / 1555 nm |
| LO comb input | 4 ports `COMB_LO_IN_{i}` on the right edge (x = 11 889.0 µm) |
| LO comb power | +6 dB per line over signal = 16 mW per line at the port |
| Photodiodes | On-die balanced pair in each `HOMODYNE_HYBRID_L{i}` cell; drawn 14 × 4.8 µm absorber with baseline model: 0.970 A/W responsivity, 25.04 fF total capacitance, 44.32 nA dark current at −1 V; not measured or solved yet |
| Detector pads | 8 pads `PD_POS_{i}`, `PD_NEG_{i}` on RF metal (x = 11 869.0 µm, y = lane_y ± 30 µm), 40 × 40 µm |
| Detector ports | 8 optical ports `PD_POS_{i}`, `PD_NEG_{i}` at x = 11 819.0 µm: on-die detector planes, **not fibre ports** |
| Pad fan-out drawing | `artifacts/pta_bench_carrier.gds`: 80 test points TP01–TP80, one per pad, 300 × 300 µm at 500 µm pitch; pad map in §4 |
| MZM drive | 12 differential pairs at 25 GBd, 10 V peak-to-peak differential, 50 Ω per terminal, null at 0 V |
| RF pads | 12 GSG pad sets, 40 × 40 µm pads: P at x = 4970, N at 4920, G at 5040 µm |
| Heater pads | 36 TiN pads, 40 × 40 µm, 2.5 mW model budget each (25 mW/π design heater) |
| Thermal point | 25 °C nominal, 40 °C and 65 °C required test points |

All 24 optical ports, 80 terminals (72 drive and heater pads plus 8 detector pads) and their
nets are listed in `artifacts/layout_manifest.json`. `artifacts/host_interface.json` is the
electrical contract: it names each pad, each pair and each `tbd` row.

## 3. Fibre map

Signal input, left edge (x = 0), 127 µm pitch. Lane `i` centre `y = (i − 1.5) · 631 µm`.
Line `k = 0, 1, 2` is 1545, 1550, 1555 nm and sits at `y = lane_y + (1 − k) · 127 µm`.

| Lane | 1545 nm | 1550 nm | 1555 nm |
|---|---|---|---|
| 0 | −819.5 | −946.5 | −1073.5 |
| 1 | −188.5 | −315.5 | −442.5 |
| 2 | 442.5 | 315.5 | 188.5 |
| 3 | 1073.5 | 946.5 | 819.5 |

Detector pads, electrical, right side of each lane (x = 11 869.0 µm). No fibre couples here:
the photodiodes sit inside the hybrid cells and the bench wires to these pads.

| Lane | `PD_POS` pad y (µm) | `PD_NEG` pad y (µm) |
|---|---|---|
| 0 | −916.5 | −976.5 |
| 1 | −285.5 | −345.5 |
| 2 | 345.5 | 285.5 |
| 3 | 976.5 | 916.5 |

The 8 optical `PD_*` ports stay at x = 11 819.0 µm (12 µm pair pitch) inside the hybrid
cells. They are the optical model's detector planes, not edge ports, so the right edge
needs no lens or pitch adapter for them.

LO inputs, right edge (x = 11 889.0 µm), 80 µm below each lane's `PD_NEG` port plane. The
chip carries an edge route `ROUTE_LO_L{i}` from that edge port under the hybrid and into its
`LO_IN` port:

| Lane | `COMB_LO_IN` y (µm) |
|---|---|
| 0 | −1032.5 |
| 1 | −401.5 |
| 2 | 229.5 |
| 3 | 860.5 |

The right edge now carries only the 4 LO optical ports; the 8 PD ports are detector planes
inside the die. The LO ports share the 631 µm lane pitch; each LO port is 80 µm below the
lane's `PD_NEG` port plane.

## 4. Pad map and test points

`artifacts/pta_bench_carrier.gds`, `artifacts/pta_bench_carrier.svg` and
`artifacts/bench_carrier_report.json` are the bench fan-out drawing, written by
`pta bench-carrier` (and by `pta all`). The SVG is a simple preview of the drawing: it
shows the carrier border, the die box, all leaders, the die-side footprints and every
test point with its TP number. The card is `configs/bench_carrier.yaml` and its `status`
reads `local`.

The drawing covers all 80 pads at 40 × 40 µm: the 72 drive and heater pads and the 8
detector pads. Each pad has one 40 × 40 µm die-side footprint on layer 30/0, one 300 ×
300 µm test-point pad on layer 31/0, and one 12 µm leader from the footprint centre to the
test-point centre. Layer 32/0 is a closed 50 µm border around the 22.800 × 6.451 mm
carrier, 1.000 mm outside the die and test-point rows. The drawing is a probe-card needle
map: the 80 leaders include 188 plan-view crossings. Crossings are allowed for needles
and are not shorts. For a bonded carrier, each test point is a 300 µm bond or probe pad.

Test points are in two rows outside the die, at 500 µm pitch. The gap between adjacent
test points is 200 µm. Column `k` in a row is `x = x_first + (k − 1) · 500` µm.

| Row | Test points | Count | y (µm) | x_first (µm) | x_last (µm) |
|---|---|---|---|---|---|
| Top | TP01–TP38 | 38 | 2103.5 | −3305.5 | 15 194.5 |
| Bottom | TP39–TP80 | 42 | −2047.5 | −4305.5 | 16 194.5 |

The divider between the top and bottom rows is the die centreline y = 28.0 µm: a pad
above it goes to the top row, and a pad below it goes to the bottom row. Within a row,
test points run left to right, and pads in one x column run nearest the row first. Every
pad net is `NET_<pad name>` in `layout_manifest.json`. `bench_carrier_report.json` →
`pad_map` holds each pad's centre, role, net and test-point coordinates.

### 4.1 RF pad map — 36 pads, 12 GSG sets

| Lane | Line | P pad | N pad | G pad | P test point | N test point | G test point |
|---|---|---|---|---|---|---|---|
| 0 | 0 | `RF_P_MZM_L0_C0` | `RF_N_MZM_L0_C0` | `RF_G_MZM_L0_C0` | TP47 | TP41 | TP59 |
| 0 | 1 | `RF_P_MZM_L0_C1` | `RF_N_MZM_L0_C1` | `RF_G_MZM_L0_C1` | TP46 | TP40 | TP58 |
| 0 | 2 | `RF_P_MZM_L0_C2` | `RF_N_MZM_L0_C2` | `RF_G_MZM_L0_C2` | TP45 | TP39 | TP57 |
| 1 | 0 | `RF_P_MZM_L1_C0` | `RF_N_MZM_L1_C0` | `RF_G_MZM_L1_C0` | TP50 | TP44 | TP62 |
| 1 | 1 | `RF_P_MZM_L1_C1` | `RF_N_MZM_L1_C1` | `RF_G_MZM_L1_C1` | TP49 | TP43 | TP61 |
| 1 | 2 | `RF_P_MZM_L1_C2` | `RF_N_MZM_L1_C2` | `RF_G_MZM_L1_C2` | TP48 | TP42 | TP60 |
| 2 | 0 | `RF_P_MZM_L2_C0` | `RF_N_MZM_L2_C0` | `RF_G_MZM_L2_C0` | TP10 | TP04 | TP22 |
| 2 | 1 | `RF_P_MZM_L2_C1` | `RF_N_MZM_L2_C1` | `RF_G_MZM_L2_C1` | TP11 | TP05 | TP23 |
| 2 | 2 | `RF_P_MZM_L2_C2` | `RF_N_MZM_L2_C2` | `RF_G_MZM_L2_C2` | TP12 | TP06 | TP24 |
| 3 | 0 | `RF_P_MZM_L3_C0` | `RF_N_MZM_L3_C0` | `RF_G_MZM_L3_C0` | TP07 | TP01 | TP19 |
| 3 | 1 | `RF_P_MZM_L3_C1` | `RF_N_MZM_L3_C1` | `RF_G_MZM_L3_C1` | TP08 | TP02 | TP20 |
| 3 | 2 | `RF_P_MZM_L3_C2` | `RF_N_MZM_L3_C2` | `RF_G_MZM_L3_C2` | TP09 | TP03 | TP21 |

### 4.2 Heater pad map — 36 pads

| Pad | Role | Test point |
|---|---|---|
| `HEAT_LO_0` | LO arm | TP75 |
| `HEAT_LO_1` | LO arm | TP76 |
| `HEAT_LO_2` | LO arm | TP34 |
| `HEAT_LO_3` | LO arm | TP33 |
| `HEAT_RING_L0_C0` | mux ring | TP63 |
| `HEAT_RING_L0_C1` | mux ring | TP65 |
| `HEAT_RING_L0_C2` | mux ring | TP67 |
| `HEAT_RING_L1_C0` | mux ring | TP64 |
| `HEAT_RING_L1_C1` | mux ring | TP66 |
| `HEAT_RING_L1_C2` | mux ring | TP68 |
| `HEAT_RING_L2_C0` | mux ring | TP26 |
| `HEAT_RING_L2_C1` | mux ring | TP28 |
| `HEAT_RING_L2_C2` | mux ring | TP30 |
| `HEAT_RING_L3_C0` | mux ring | TP25 |
| `HEAT_RING_L3_C1` | mux ring | TP27 |
| `HEAT_RING_L3_C2` | mux ring | TP29 |
| `HEAT_ROUTE_IN_0` | route lead | TP69 |
| `HEAT_ROUTE_IN_1` | route lead | TP70 |
| `HEAT_ROUTE_IN_2` | route lead | TP32 |
| `HEAT_ROUTE_IN_3` | route lead | TP31 |
| `HEAT_ROUTE_MZM_L0_C0` | route lead | TP53 |
| `HEAT_ROUTE_MZM_L0_C1` | route lead | TP52 |
| `HEAT_ROUTE_MZM_L0_C2` | route lead | TP51 |
| `HEAT_ROUTE_MZM_L1_C0` | route lead | TP56 |
| `HEAT_ROUTE_MZM_L1_C1` | route lead | TP55 |
| `HEAT_ROUTE_MZM_L1_C2` | route lead | TP54 |
| `HEAT_ROUTE_MZM_L2_C0` | route lead | TP16 |
| `HEAT_ROUTE_MZM_L2_C1` | route lead | TP17 |
| `HEAT_ROUTE_MZM_L2_C2` | route lead | TP18 |
| `HEAT_ROUTE_MZM_L3_C0` | route lead | TP13 |
| `HEAT_ROUTE_MZM_L3_C1` | route lead | TP14 |
| `HEAT_ROUTE_MZM_L3_C2` | route lead | TP15 |
| `HEAT_ROUTE_OUT_0` | route lead | TP74 |
| `HEAT_ROUTE_OUT_1` | route lead | TP73 |
| `HEAT_ROUTE_OUT_2` | route lead | TP72 |
| `HEAT_ROUTE_OUT_3` | route lead | TP71 |

### 4.3 Detector pad map — 8 pads, 4 pairs

| Pad | Role | Test point |
|---|---|---|
| `PD_NEG_0` | PD NEG | TP77 |
| `PD_NEG_1` | PD NEG | TP79 |
| `PD_NEG_2` | PD NEG | TP38 |
| `PD_NEG_3` | PD NEG | TP36 |
| `PD_POS_0` | PD POS | TP78 |
| `PD_POS_1` | PD POS | TP80 |
| `PD_POS_2` | PD POS | TP37 |
| `PD_POS_3` | PD POS | TP35 |

### 4.4 DC probe test points (bring-up step 0)

| Test point group | Pads | Count | What to check at the test point | Pass when |
|---|---|---|---|---|
| All test points | TP01–TP80 | 80 | Continuity from the test point to the chip pad on a bonded carrier, or from the test point pad to its needle tip on a probe card; insulation to neighbouring test points | every test point reaches its pad and net; no short |
| RF | `RF_P/N/G_MZM_L{i}_C{k}` | 36 | Probe P, N and G of each GSG set: P and N reach their pads, G reaches ground; P-to-G and N-to-G are open at DC; adjacent sets are insulated | no RF pad short to ground, no open to its pad |
| Heater | `HEAT_*` (mux ring, route lead, LO arm) | 36 | Probe each test point to its heater pad; measure resistance to the bench ground return; check adjacent heaters are insulated | every heater pad reached, no short; record resistance in Ω (no pass limit until blocker 5 is closed) |
| Detector | `PD_POS_{i}`, `PD_NEG_{i}` | 8 | Probe each test point: POS and NEG reach their pads; the four pairs are insulated from each other and from the RF pads | every detector pad reached, no short; dark current and response are measured in step 1 |

Record each result with the probe card or carrier used, the temperature and the meter
settings. A pass closes the pad-map part of blocker 4. The physical carrier or probe card
is still a bench build item.

## 5. What has to be on the bench

| Subsystem | Required capability | Source of the number |
|---|---|---|
| Signal comb source | Three coherent CW lines at 1545 / 1550 / 1555 nm, TE polarised, 4 mW per line at the port after coupling | `configs/pta.yaml` |
| LO comb source | Coherent with the signal comb (same source split and amplified is simplest), 16 mW per line at the LO port, one copy per lane | `lo_boost_db = 6` |
| Left fibre access | 12-channel edge-coupling array at 127 µm pitch on TE SiN, with alignment stages and coupling-loss reference | port table |
| Right fibre access | 4-channel edge-coupling array at 631 µm lane pitch for the 4 LO ports at x = 11 889.0 µm; no 12 µm pitch adapter is needed | port table |
| Detector readout | 8 coax connections to the `PD_POS_{i}`/`PD_NEG_{i}` pads, or a probe card; 4 balanced pairs read differentially; ≥ 18.75 GHz bandwidth, CMRR ≥ 25 dB, responsivity 0.85 A/W in the link model (baseline diode gives 0.970 A/W), so measure responsivity and bandwidth | `compact-model.md` §2.1.2, §5.8 |
| TX electrical | 12-channel bench DAC/pattern generator, 25 GBd, 10 Vpp differential into 50 Ω per terminal: requires RF amplifiers or driver evaluation boards behind the DAC | §2.1.1 |
| RX electrical | 4-channel (or 12-channel if one per line) TIA/ADC evaluation boards at 25 GS/s, ENOB ≥ 7.68 bits, input noise ≤ 12 pA/√Hz | `metrics.json`, §2.1.2 |
| Heater drive | 36 adjustable current sources, one per pad, with current and voltage readback; start at the 2.5 mW budget and stay below the 25 mW/π design point | `trim_budget_mw`, `heater_mw_per_pi_design` |
| Thermal control | Thermal chuck or stage at 25, 40 and 65 °C | `optics_temperature_c` |
| RF test | VNA and fast photodiode for EO `S21`; PRBS/BERT for the 12-pair eye; sampling scope for eye and skew | bench rows 2 and 3 |
| Optical test | Power meter and optical spectrum analyser for coupling, resonance and line balance | bench row 1 |
| Pad fan-out / probe card | Probe card or bonded carrier built from `pta_bench_carrier.gds`: 80 test points TP01–TP80, 300 × 300 µm at 500 µm pitch; test point map in §4 | `bench_carrier_report.json` |
| DC probe | Probe station with ohmmeter or SMU for step 0, landing on TP01–TP80: continuity, insulation, heater resistance, RF pad to ground | `bench_carrier_report.json` |
| Control | PC or MCU to set DAC codes, heater currents and read the 4 detector pairs | `verify.lane_trim` sequence |

The line-separation question stays open: each PD pair carries all 3 lines, so the bench
must pick per-line filters ahead of one ADC, or 3 ADCs per pair (`host_interface.json →
tbd → line_separation`).

## 6. Bring-up order

| Step | Action | Pass when |
|---|---|---|
| 0 | DC probe test on the chip through `pta_bench_carrier.gds`: probe or bond at TP01–TP80 (§4). Check continuity, heater resistance, pad-to-pad insulation, RF P and N to G | each test point reaches its pad and net, no short |
| 1 | Couple the signal comb into the left edge; with the LO off, read the detector pads and align all 12 fibres | all 12 signal paths transmit with a stable spectrum, and each of the 8 detector pads responds |
| 2 | Heater efficiency at temperature (bench row 1): sweep one mux-ring heater against resonance shift at 25, 40, 65 °C | trim at 65 °C stays inside 2.5 mW (`thermal.headroom_derated` ≥ 1) and the mW/K curve is recorded |
| 3 | EO `S21` and `V_π` on one MZM (bench row 2), VNA with fast PD, all other pairs idle | 3 dB point ≥ 25 GHz; measured `V_π` picks the 5, 10 or 20 mm modulator |
| 4 | Twelve-pair eye (bench row 3): PRBS 25 GBd on all 12 pairs, pair delay against a reference pair at the pads | eye open at 1e-12 BER; skew ≤ 0.1 UI = 4 ps at 25 GBd |
| 5 | Lane trim and MVM: load weights on the DACs, run the `verify.lane_trim` order on the heaters, read the 4 detector pairs | signed MVM error within the model's 2 % gate (golden model: 0.51 %) |
| 6 | Latency (bench row 4): drive pads to ADC output group delay, with uncertainty | recorded delay and uncertainty |

A pass retires a `tbd` row. A fail changes the assumption and the model together; record
each result with the temperature, bias and fibre alignment it was taken at.

## 7. Blockers to fix before a bench build

| # | Blocker | Why it stops the bench |
|---|---|---|
| 1 | Photodiode model is not measured | The on-die photodiode has a baseline model from the drawn 14 × 4.8 µm absorber (0.970 A/W, 25.04 fF total, 44.32 nA at −1 V), not a measured or solved device. Responsivity, capacitance, dark current, bias dependence and readout bandwidth must be measured on the bench |
| 2 | LO comb needs a 1×4 split | One LO input per lane; the split must be coherent across all 4 lanes, with equal power |
| 3 | Row 1 needs a heated ring test site | The test-structure rings in `pta_test_structures.gds` are passive. Row 1 must either use a mux ring on the chip or add a dedicated heater test ring |
| 4 | Heater, RF and detector bond-out | `pta_bench_carrier.gds` maps all 80 pads (72 drive/heater plus 8 detector) to TP01–TP80, but no physical carrier PCB or probe card exists yet. Its needles, bonds and RF launches are part of the bench build |
| 5 | Heater drive range is unknown | No heater resistance is drawn or measured; the 2.5 mW budget is a model value, not a drive point |

## 8. Not in stage 1

* Custom driver and TIA ASICs (stage 2; module/card plan in
  [`docs/module-card.md`](module-card.md)).
* An in-package laser tile and fibre feedthrough (stage 3 / CPO; plan and local package
  drawing in [`docs/laser-tile.md`](laser-tile.md)).
* Foundry DRC/LVS sign-off and packaging.

MIT, © 2026 Dave Cook. See `LICENSE` in the repository root.
