# Stage-2 module/card system

**Status: plan only.** No board, card, package, ASIC or measurement exists yet. Stage 1
([`docs/bench-system.md`](bench-system.md)) measures the photonic chip on a bench with
instruments. Stage 2 is the module or card around the chip: custom driver and TIA chips,
DACs and ADCs, a clock, a control MCU and a host link, with memory from the host or local
DRAM. Stage 3 moves the laser tile and fibre feedthrough into the package
([`docs/gpu-pta-integration.md`](gpu-pta-integration.md)).

This page, the card [`configs/module_card.yaml`](../configs/module_card.yaml) and the
report written by `pta module-card` are the stage-2 plan. Every number in the report is a
model output or a local planning assumption, not a measured part. The card and report
carry `status: local`.

## 1. What stage 2 changes

| Function | Stage 1 bench | Stage 2 module/card |
|---|---|---|
| MZM drive | Bench pattern generator and RF probes on the pads | 2 custom driver chips, 12 differential channels |
| Detector readout | Bench transimpedance amplifier and oscilloscope on the pads | 1 custom TIA chip, 4 balanced pairs |
| Weight and input samples | Bench digital pattern and capture | 3 DAC chips and 3 ADC chips, 12 channels each at 25 GS/s |
| Timing | Bench clock and trigger distribution | One shared 25 GHz sample clock |
| Heaters | Bench source meter or multi-channel supply | Control MCU plus 3 heater driver chips, 36 channels |
| Host connection | Bench PC and instruments | PCIe Gen5 x16 host link and local DRAM buffer |
| Optical sources | External signal and LO combs | Still external at stage 2: 12 signal and 4 LO fibres |

The chip itself does not change. It is the same 4-lane, 3-comb-line photonic chip with
12 MZM pairs, 4 balanced detector pairs, 36 heater channels and 80 pads
(`docs/compact-model.md` §2.1). Stage 2 replaces the bench instruments with a card that
can hold those channels.

## 2. Interface to the photonic chip

The golden build is `N = 4` lanes and `K = 3` comb lines at 25 GBd. The card connects to
all 80 drawn pads and to 16 external optical fibres:

| Connection | Count | Notes |
|---|---:|---|
| MZM drive pairs | 12 | 36 RF pads: P, N and G for each pair |
| Detector pairs | 4 | 8 detector pads: `PD_POS` and `PD_NEG` per pair |
| Heater channels | 36 | 36 heater pads; 2 per MZM and 3 per lane (`2NK + 3N`) |
| Total pads | 80 | 36 RF + 8 detector + 36 heater, held to `layout_manifest.json` |
| External fibres | 16 | 12 signal inputs and 4 LO inputs |
| Detector planes | 8 | On-die photodiode ports, not external fibres |

The card report checks these counts against the configuration formula. When
`artifacts/layout_manifest.json` is present, it also checks the manifest terminal counts
and kinds, so a pad change in the layout fails the plan.

## 3. Card architecture

```
                      host CPU / GPU / FPGA
                              |
                  PCIe Gen5 x16 host link (63 GB/s per direction)
                              |
                              v
        +---------------------+---------------------+
        |                                           |
        |              card controller              |
        |                                           |
        +------+--------------+--------------+------+
               |              |              |
               v              v              v
          3 x DAC        3 x ADC      control MCU
          12 ch, 8 bit   12 ch, 8 bit  SPI, 36 heater ch
          25 GS/s        25 GS/s             |
               |              ^              v
               v              |       3 x heater driver
           2 x driver    1 x TIA           (12 ch each)
           (6 ch each)   (4 pairs)
               |              ^              |
               v              |              v
          MZM RF pads    PD pads       heater pads
               |              ^              |
               +--------------+--------------+
                              |
                        PTA photonic chip
               + 12 signal fibres + 4 LO fibres (external)
                              |
                    local DRAM (640 GB/s, 4 GB)
```

The "card controller" block is the host-link endpoint and channel scheduler that ties the
converters, clock, MCU and memory to the host. It is a required function of the card, but
this plan gives it no part count or power figure yet.

| Part | Plan on the golden build | Basis |
|---|---|---|
| Custom driver | 2 chips, 6 differential channels each | 12 MZM pairs. 10.0 V peak-to-peak differential (`2V_π`) into 50 Ω, 61.25 mW per pair = 0.735 W total. 3 dB target at or above 25 GHz |
| Custom TIA | 1 chip, 4 balanced pairs | 4 detector pairs. Target at or above 18.75 GHz (`0.75·baud`), input noise at or below 12 pA/√Hz, CMRR at or above 25 dB |
| DAC | 3 chips, 4 channels each | 12 channels, one per drive pair, 8 bits at 25 GS/s |
| ADC | 3 chips, 4 channels each | 12 channels, `per_line` architecture, 8 bits at 25 GS/s; floor is 8 bits from the model's 7.68-bit ENOB |
| Clock | 1 shared sample clock | 25 GHz for 25 GS/s, 40 ps UI. Skew limit 4.00 ps (0.1 UI). Jitter is not modelled |
| Control MCU | 1 MCU, 3 heater driver chips of 12 channels | 36 heater channels at 2.5 mW each = 90 mW. Design heater 25 mW/π. Bus is SPI. Only the 4 detector pairs are calibration observables |
| Host link | PCIe Gen5 x16 | 63 GB/s per direction, a local assumption |
| Local DRAM | LPDDR5X-class local DRAM | 640 GB/s shared, 4 GB capacity, both local placeholders |

The photodiode baseline that the TIA receives is the model's drawn 14 × 4.8 µm absorber:
0.970 A/W responsivity, 25.04 fF total capacitance, 44.32 nA dark current at −1 V and a
127.12 GHz RC bandwidth into the model load. These are model values from
`src/pta/photodiode.py`, not measurements of a fabricated detector.

## 4. Electrical, data and timing budgets

### 4.1 Driver and DAC path

The link model puts `V_π = 5 V`, so the driver must deliver 10.0 V peak-to-peak
differential (0.35·`V_π` RMS per terminal) into 50 Ω per terminal. Each pair then takes
61.25 mW and all 12 pairs take 0.735 W. That is the model's `rf_drive` power, and the
driver check fails if the report and the model disagree.

Six differential channels fit one chip, so the golden build needs two driver chips. The
driver bandwidth target is the bench acceptance line: 3 dB at or above 25 GHz. Driver
linearity, output match, gain and group delay are not modelled yet. The DACs have one
channel per drive pair: 12 channels in 3 chips at 8 bits and 25 GS/s.

### 4.2 TIA and ADC path

The four balanced detector pairs feed one TIA chip with four pairs. The bandwidth target
is `0.75·baud = 18.75 GHz`, with input noise at or below 12 pA/√Hz and CMRR at or above
25 dB. The TIA transimpedance, gain, input capacitance and output swing are still null in
the report: no TIA transfer function exists in the model.

The card chooses `adc_architecture: per_line`: one ADC per `(lane, line)` electrical
channel, so 12 ADC channels in 3 chips. The ADC resolution is 8 bits because the link
model's 7.68-bit ENOB requires at least 8 bits. The card also accepts `per_pair` for one
converter per balanced pair, but that needs separation of the `K` lines after conversion,
and the compact model keeps line separation TBD. DAC and ADC share the model's 2 pJ per
symbol conversion energy: 0.600 W total.

At 8 bits and 25 GS/s the raw sample streams are:

* 12 DAC channels × 25 GS/s × 8 bits = **300 GB/s** into the DACs;
* 12 ADC channels × 25 GS/s × 8 bits = **300 GB/s** out of the ADCs;
* **600 GB/s** total raw I/O, which is 24 bytes per symbol (12 bytes in, 12 bytes out).

The weights themselves are small: `N · N · K = 48` weights at 8 bits = **48 bytes**. The
bandwidth problem is the sample stream, not weight capacity.

### 4.3 Clock and skew

One shared sample clock runs at 25 GHz for the 25 GS/s converters. One UI is 40 ps. The
skew limit is 0.1 UI = 4.00 ps, the same target as the bench 12-pair eye test. The clock
check fails if the card sets a skew limit above 0.1 UI. Clock jitter, phase noise and the
skew distribution across lanes are not modelled.

### 4.4 Control MCU and heaters

The chip has 36 heater channels: 2 per MZM pair and 3 per lane. The card puts 12 channels
on each heater driver chip, so 3 chips serve the chip. The model charges 2.5 mW per
heater, 90 mW total, against a 25 mW/π design heater. The control bus is SPI. The MCU uses
the 4 balanced detector pairs (8 pads) as the only calibration observables; the startup
lane-trim sequence is the one in `verify.lane_trim`.

The heater drive range, heater resistance, settling time and thermal crosstalk are not
modelled. The report leaves settling and drive range null rather than inventing a value.

### 4.5 Host link and memory

The two memory options are evaluated on the raw streams:

| Option | Bandwidth | Topology | Required | Fits |
|---|---:|---|---:|---|
| Host DRAM over host link | 63 GB/s per direction | Per direction | 300 GB/s per direction | No |
| Local DRAM | 640 GB/s shared | Shared | 600 GB/s total | Yes |

The report selects `local_dram`. The host link at 63 GB/s per direction is below the
300 GB/s raw stream in each direction, so host-only memory cannot carry the converters
directly. The local DRAM at 640 GB/s shared covers 600 GB/s total I/O. Its 4 GB capacity
holds 6.67 ms of full-rate traffic, and its bandwidth and capacity are local placeholders,
not a selected part.

The host link still carries control, register writes, weights and buffered batch
transfers. Load of a large sample batch through that link is limited by the 63 GB/s
figure, so the controller must overlap host transfers with the local DRAM stream. Both
memory bandwidths are assumptions until a part or interface is chosen and measured.

## 5. Power

The model charges the electronics it knows: **1.425 W** modelled host share, made of
0.735 W RF drive, 0.600 W DAC/ADC conversion and 0.090 W heater tuning. The whole model
total is 2.62 W with the laser at 1.20 W; the laser is still external at stage 2.

The report adds local placeholder estimates for the five blocks the system model does not
charge. They are local assumptions, not vendor data or measurements, and the report marks
them `status: local` with their source and per-block rules:

| Block | Local estimate | Rule |
|---|---:|---|
| TIA | 0.100 W | 25 mW per balanced pair × 4 pairs |
| Clock | 0.200 W | one shared clock distribution |
| Control MCU | 0.050 W | one MCU and heater driver logic, excluding heater power |
| Host link | 1.500 W | PCIe Gen5 x16 endpoint |
| Local DRAM | 1.000 W | 4 GB, 640 GB/s local DRAM option |
| **Total** | **2.850 W** | Sum of the five local assumptions |

The local estimates are **2.850 W** total. The whole card is **4.275 W** without the laser
and **5.47 W** with the 1.20 W laser. The power check holds the modelled host share to its
parts, the local estimates to their per-block rules, and the whole-card totals to both.
Board losses, power regulation, cooling and thermal design are not modelled. Replace the
card's `power` values with part data or measurements before sizing a supply or heatsink.

## 6. Card, report and checks

`pta module-card` reads [`configs/module_card.yaml`](../configs/module_card.yaml), the
build configuration and, when present, `artifacts/layout_manifest.json`. It writes
`artifacts/module_card_report.json`. `pta all` runs the same step and adds the report to
the portal bundle.

```bash
pta module-card
pta module-card --card configs/module_card.yaml --manifest artifacts/layout_manifest.json
```

The report holds the interfaces, driver, receiver, converters, clock, control, memory and
power sections, both memory options, the source and config provenance, and eight checks.
`pta module-card` prints each check line and returns failure if any check fails.

| Check | What it holds |
|---|---|
| `pads` | 80 pads = 36 RF + 8 detector + 36 heater from the configuration; agrees with the layout manifest terminals when supplied |
| `driver` | 12 pairs in chips of 6, 10.0 V peak-to-peak differential into 50 Ω, driver power equal to the model's 0.735 W, 3 dB target at or above 25 GHz |
| `receiver` | 4 balanced pairs in one chip of 4, 18.75 GHz or more, 12 pA/√Hz or less, CMRR at or above 25 dB, photodiode baseline echoed |
| `converters` | 12 DAC and 12 ADC channels in 3 + 3 chips, 8-bit ADC at or above the ENOB floor, conversion power equal to the model's 0.600 W, raw stream rates |
| `clock` | 25 GS/s shared clock, skew limit at or below 0.1 UI (4.00 ps), jitter reported as not modelled |
| `control` | 36 heaters in 3 chips of 12, 90 mW total, model heater count and power agree, 8 detector pads named as calibration observables, settling reported as null |
| `memory` | The selected option fits the raw streams: local DRAM 640 GB/s or more for 600 GB/s total; host DRAM over the 63 GB/s link fails the 300 GB/s per-direction need |
| `power` | Host share 1.425 W equals RF + DAC/ADC + heaters; local assumptions 2.850 W listed with rules for TIA, clock, control MCU, host link and local DRAM; whole card 4.275 W without laser and 5.47 W with the 1.20 W laser; board, regulation, cooling and thermal design named as not modelled |

A bad card fails with a clear error: a missing key, a non-positive count, an unknown ADC
architecture or an unknown memory option is refused before any report is written. A card
with an ADC below the ENOB floor, a clock skew above 0.1 UI, a selected memory option
that does not fit or a manifest pad mismatch writes a report with `passes: false` and the
failing check named.

## 7. Open items before a board

| # | Open item | Why it blocks a board |
|---|---|---|
| 1 | Driver and TIA chips do not exist | Only targets are set (driver 3 dB at 25 GHz, 10 Vpp into 50 Ω; TIA 18.75 GHz, noise, CMRR). No schematic, silicon or measured S-parameters exist for either chip |
| 2 | Photodiode and TIA interface are models | The photodiode baseline is calculated from drawn geometry, not measured. TIA input capacitance, transimpedance, gain and noise must be chosen together with the detector capacitance |
| 3 | ADC resolution and line separation | The 8-bit choice meets the modelled ENOB floor, but `per_line` needs 12 ADC channels and `per_pair` needs line separation after conversion. Neither architecture has a measured prototype, and clock jitter is not modelled |
| 4 | Clock distribution and skew | The 4 ps skew limit is a target. No clock tree, buffer, PLL or jitter measurement exists |
| 5 | Heater drive and calibration | Heater resistance, drive range, settling time and thermal crosstalk are unknown. Only 8 detector pads are observables, so the calibration procedure needs a prototype and firmware |
| 6 | Host link and memory are placeholders | 63 GB/s per direction and 640 GB/s / 4 GB are assumptions. No host interface, DRAM part, controller or measured throughput exists, and the link limits batch loading |
| 7 | Power budget still rests on local estimates | TIA, clock, MCU, host link and local DRAM now have local placeholder estimates (2.850 W total), giving a whole-card estimate of 4.275 W without the laser and 5.47 W with it. Board losses, power regulation, cooling and thermal design are still not modelled, so the card needs part data and a thermal budget |
| 8 | Assembly and package do not exist | No card floorplan, connector, 16-fibre attach, 80-pad interconnect, RF launch or PD bias network has been drawn or checked |

## 8. Not in stage 2

* An in-package laser tile and fibre feedthrough (stage 3 / CPO; plan and local package
  drawing in [`docs/laser-tile.md`](laser-tile.md), link budget in `pta cpo` and
  [`docs/compact-model.md`](compact-model.md) §2.2).
* A larger accelerator with HBM-class memory, on-chip LO distribution and tighter
  thermal control (plan in [`docs/larger-accelerator.md`](larger-accelerator.md); scale
  bounds in [`docs/gpu-pta-integration.md`](gpu-pta-integration.md) and `pta throughput`).
* Multi-chip scale-out (see [`docs/gpu-pta-integration.md`](gpu-pta-integration.md) and
  `pta throughput`).
* Foundry DRC/LVS sign-off, production packaging and test of a fabricated board.
* Measured selection of real driver, TIA, converter, clock, MCU, DRAM or host-link parts.

MIT, © 2026 Dave Cook. See `LICENSE` in the repository root.
