# Stage-1 bench system

Status: **plan only**. No board, probe card, fibre array or measurement exists yet.
This document defines the first bench: the photonic chip plus bench instruments, bench
DAC/RF boards and TIA/ADC evaluation boards, with no custom electronics. Stage 2 is the
custom driver/TIA module. Every number below is read from `configs/pta.yaml`,
`artifacts/layout_manifest.json` and `artifacts/host_interface.json` of the golden build.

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
| Die | 11.819 × 2.251 mm, 21 blocks, 24 optical ports |
| Signal comb input | 12 edge ports `COMB_SIG_IN_{i}_{k}` on the left edge (x = 0), TE, 0.8 µm SiN |
| Signal comb power | 4 mW per line at the port, lines at 1545 / 1550 / 1555 nm |
| LO comb input | 4 ports `COMB_LO_IN_{i}` on the right edge (x = 11 819.0 µm) |
| LO comb power | +6 dB per line over signal = 16 mW per line at the port |
| Detector ports | 8 ports `PD_POS_{i}`, `PD_NEG_{i}` on the right edge (x = 11 819.0 µm) |
| Photodiodes | **None drawn on the die**; use external balanced detectors |
| MZM drive | 12 differential pairs at 25 GBd, 10 V peak-to-peak differential, 50 Ω per terminal, null at 0 V |
| RF pads | 12 GSG pad sets, 40 × 40 µm pads: P at x = 4970, N at 4920, G at 5040 µm |
| Heater pads | 36 TiN pads, 40 × 40 µm, 2.5 mW model budget each (25 mW/π design heater) |
| Thermal point | 25 °C nominal, 40 °C and 65 °C required test points |

All 24 optical ports, 72 terminals and their nets are listed in
`artifacts/layout_manifest.json`. `artifacts/host_interface.json` is the electrical
contract: it names each pad, each pair and each `tbd` row.

## 3. Fibre map

Signal input, left edge (x = 0), 127 µm pitch. Lane `i` centre `y = (i − 1.5) · 631 µm`.
Line `k = 0, 1, 2` is 1545, 1550, 1555 nm and sits at `y = lane_y + (1 − k) · 127 µm`.

| Lane | 1545 nm | 1550 nm | 1555 nm |
|---|---|---|---|
| 0 | −819.5 | −946.5 | −1073.5 |
| 1 | −188.5 | −315.5 | −442.5 |
| 2 | 442.5 | 315.5 | 188.5 |
| 3 | 1073.5 | 946.5 | 819.5 |

Detector outputs, right edge (x = 11 819.0 µm), light leaves toward −x. The pair sits
12 µm apart, not 127 µm:

| Lane | `PD_POS` y (µm) | `PD_NEG` y (µm) |
|---|---|---|
| 0 | −940.5 | −952.5 |
| 1 | −309.5 | −321.5 |
| 2 | 321.5 | 309.5 |
| 3 | 952.5 | 940.5 |

LO inputs, right edge (x = 11 819.0 µm), 80 µm below each lane's `PD_NEG` port. The chip
carries an edge route `ROUTE_LO_L{i}` from that edge port under the hybrid and into its
`LO_IN` port:

| Lane | `COMB_LO_IN` y (µm) |
|---|---|
| 0 | −1032.5 |
| 1 | −401.5 |
| 2 | 229.5 |
| 3 | 860.5 |

The right edge now carries the 8 PD ports and the 4 LO ports. The LO ports share the 631 µm
lane pitch; each LO port is 80 µm below the lane's `PD_NEG` port.

## 4. What has to be on the bench

| Subsystem | Required capability | Source of the number |
|---|---|---|
| Signal comb source | Three coherent CW lines at 1545 / 1550 / 1555 nm, TE polarised, 4 mW per line at the port after coupling | `configs/pta.yaml` |
| LO comb source | Coherent with the signal comb (same source split and amplified is simplest), 16 mW per line at the LO port, one copy per lane | `lo_boost_db = 6` |
| Left fibre access | 12-channel edge-coupling array at 127 µm pitch on TE SiN, with alignment stages and coupling-loss reference | port table |
| Right fibre access | 8-channel access at a 12 µm POS/NEG pair pitch and 631 µm lane pitch: pitch adapter, lens or free-space optics | port table |
| External detectors | 4 balanced pairs (or 8 single PDs) on the PD ports; ≥ 18.75 GHz bandwidth, CMRR ≥ 25 dB, responsivity 0.85 A/W assumed | `compact-model.md` §2.1.2 |
| TX electrical | 12-channel bench DAC/pattern generator, 25 GBd, 10 Vpp differential into 50 Ω per terminal: requires RF amplifiers or driver evaluation boards behind the DAC | §2.1.1 |
| RX electrical | 4-channel (or 12-channel if one per line) TIA/ADC evaluation boards at 25 GS/s, ENOB ≥ 7.68 bits, input noise ≤ 12 pA/√Hz | `metrics.json`, §2.1.2 |
| Heater drive | 36 adjustable current sources, one per pad, with current and voltage readback; start at the 2.5 mW budget and stay below the 25 mW/π design point | `trim_budget_mw`, `heater_mw_per_pi_design` |
| Thermal control | Thermal chuck or stage at 25, 40 and 65 °C | `optics_temperature_c` |
| RF test | VNA and fast photodiode for EO `S21`; PRBS/BERT for the 12-pair eye; sampling scope for eye and skew | bench rows 2 and 3 |
| Optical test | Power meter and optical spectrum analyser for coupling, resonance and line balance | bench row 1 |
| Control | PC or MCU to set DAC codes, heater currents and read the 4 detector pairs | `verify.lane_trim` sequence |

The line-separation question stays open: each PD pair carries all 3 lines, so the bench
must pick per-line filters ahead of one ADC, or 3 ADCs per pair (`host_interface.json →
tbd → line_separation`).

## 5. Bring-up order

| Step | Action | Pass when |
|---|---|---|
| 0 | DC probe test on the chip: heater resistance, pad-to-net continuity, pad-to-pad insulation, RF pad to ground | each pad reaches its net, no short |
| 1 | Couple the signal comb into the left edge; measure output power at the PD ports; align all 12 fibres | all 12 signal paths transmit with a stable spectrum |
| 2 | Heater efficiency at temperature (bench row 1): sweep one mux-ring heater against resonance shift at 25, 40, 65 °C | trim at 65 °C stays inside 2.5 mW (`thermal.headroom_derated` ≥ 1) and the mW/K curve is recorded |
| 3 | EO `S21` and `V_π` on one MZM (bench row 2), VNA with fast PD, all other pairs idle | 3 dB point ≥ 25 GHz; measured `V_π` picks the 5, 10 or 20 mm modulator |
| 4 | Twelve-pair eye (bench row 3): PRBS 25 GBd on all 12 pairs, pair delay against a reference pair at the pads | eye open at 1e-12 BER; skew ≤ 0.1 UI = 4 ps at 25 GBd |
| 5 | Lane trim and MVM: load weights on the DACs, run the `verify.lane_trim` order on the heaters, read the 4 detector pairs | signed MVM error within the model's 2 % gate (golden model: 0.51 %) |
| 6 | Latency (bench row 4): drive pads to ADC output group delay, with uncertainty | recorded delay and uncertainty |

A pass retires a `tbd` row. A fail changes the assumption and the model together; record
each result with the temperature, bias and fibre alignment it was taken at.

## 6. Blockers to fix before a bench build

| # | Blocker | Why it stops the bench |
|---|---|---|
| 1 | No on-die photodiodes | There is no detector device and no detector pad. The bench must use external balanced detectors on the PD ports |
| 2 | PD port pitch is 12 µm | A standard 127 µm fibre array does not match the POS/NEG pair pitch. A pitch adapter or free-space optic is needed for the right edge |
| 3 | LO comb needs a 1×4 split | One LO input per lane; the split must be coherent across all 4 lanes, with equal power |
| 4 | Row 1 needs a heated ring test site | The test-structure rings in `pta_test_structures.gds` are passive. Row 1 must either use a mux ring on the chip or add a dedicated heater test ring |
| 5 | Heater and RF bond-out | 72 pads at 40 µm sit on the top metal with no bus, probe card or bond pattern. A carrier PCB or probe card is part of the bench build |
| 6 | Heater drive range is unknown | No heater resistance is drawn or measured; the 2.5 mW budget is a model value, not a drive point |

## 7. Not in stage 1

* Custom driver and TIA ASICs (stage 2).
* An in-package laser tile and fibre feedthrough (stage 3 / CPO).
* Foundry DRC/LVS sign-off and packaging.
