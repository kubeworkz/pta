# GPU–PTA integration: chiplet roles, link choice and thermal budget

> **Canonical copy.** `docs/gpu-pta-integration.md` is the source of truth for this writeup.
> The Freebuff artifact of the same title (id `01a24d34-58dc-786e-acbd-1fe27943bbc5`) is
> regenerated from it block for block, and `tests/test_gpu_pta_integration.py` holds its
> figures to the model. Edit the file and re-export; an edit made in the artifact is lost
> the next time it is regenerated.

Three questions: which chip is the chiplet, what is the cheapest way to hook the two
together, and can the PTA sit on a hot GPU. Every number below is computed from
`configs/pta.yaml` through the modules that read it (`variation.py`, `metrics.py`, `cpo.py`,
`layout.py`), and `tests/test_gpu_pta_integration.py` rebuilds each figure from those
payloads on every run: the per-point area and die counts come from
`layout.die_envelope_um` and `layout.dies_per_wafer`, the thermal figures from
`cpo_link.json`'s `thermal` block.
Assumptions are marked, and nothing here is a measured part.

## 1. Which chip is the chiplet

**The PTA is the chiplet.** It is an 11.9 × 2.3 mm photonic tile with 24 optical ports on
its edge and 36 heater + 12 differential drive pairs (24 pads) + 8 detector terminals on top —
a chiplet in the ordinary sense: a die that goes on a package next to a host die and talks to
it over a defined interface.

But my §2.2 wording ("GPU optical chiplet (Tx)") implied the *GPU* carries an optical
transmitter and that **data** crosses the optical link. For this design that is wrong, and
the port table says so:

- `COMB_SIG_IN_{i}_{k}` → `MZM_L{i}_C{k}.OPT_IN`: the light enters the **modulator's**
  optical input. It is CW comb, not modulated data.
- The operand arrives **electrically**, on the 12 differential pairs of §2.1.1.
- `PD_POS/NEG` are optical *outputs* that end in on-die balanced detectors: light in,
  electrical out.

So in the build as it stands the optical path into the chip carries **light, not data**. The
"optical chiplet" on the GPU side is a laser/comb-delivery tile plus (if we move detection
off-die) a receiver — and the data interface between the chips is the electrical one in
`host_interface.json`. The CPO budget is still the right arithmetic; the label was wrong.

The optical-chiplet-for-data architecture is a *different chip*: it replaces the input MZM
bank with photodiodes and puts WDM transmitters on the GPU. That is a redesign of the
input encoder, not a package choice. Worth naming explicitly, because it is the fork in the
road (see §3).

## 2. What the two interfaces currently cost

| Path | What crosses | Model number |
|---|---|---|
| Electrical drive (§2.1.1) | 12 differential pairs, 25 GBd each | 0.735 W RF + 0.600 W DAC/ADC = **1.335 W** of the 2.62 W total |
| Optical, per path (§2.2) | CW signal comb + CW LO comb, 16 paths in | **3.3 dB** one-way (assumed package) |
| Detection (§2.1.2) | 8 optical ports → 4 balanced pairs | on-die, no package path |

The electrical side is 51 % of the wall-plug power and 4.45 pJ per driven bit. That number is
dominated by one thing: **V_π = 5 V, so the host must swing 10 V peak-to-peak**. No CMOS
driver does that at 25 GBd; §7 already says a driver ASIC is required and none exists here.

**The baud rate is an input, not a result.** Every figure here is the model evaluated at
`baud_ghz`, and nothing in the tree shows the link reaches it: modulator bandwidth and chirp,
pair-to-pair skew and DAC/ADC resolution are **TBD** in §2.1.1–§2.1.2, and no latency is
modelled anywhere. Read the electrical line above as what the host must drive *if* the assumed
symbol rate holds, and the throughput that implies as a model output at that assumption — not
as this chip's speed.

## 3. Three ways to hook them up

**A. Electrical die-to-die (recommended for this chip).** Keep `host_interface.json` as the
contract: drivers and TIAs on the GPU package (or an interposer bridge), lasers and the comb
delivered from off-package. Costs: the 1.335 W above, and a driver ASIC that can swing 5 V
single-ended. No change to the PTA mask.

The cheapest fix is in the mask, not the package: V_π scales as 1/L, so lengthening the
modulator cuts both the driver swing and the RF power quadratically.

| `mod_length_mm` | V_π | peak differential | RF power (12 pairs) | total power → TOPS/W |
|---|---|---|---|---|
| 5 (today) | 5.00 V | 10.0 V | 0.735 W | 2.62 W → 0.92 |
| 10 | 2.50 V | 5.0 V | 0.184 W | ~2.07 W → ~1.16 |
| 20 | 1.25 V | 2.5 V | 0.046 W | ~1.93 W → ~1.24 |

At 20 mm the drive is CMOS-swingable without a dedicated ASIC, and the saving is ~26 % of
wall-plug. The price is area: 20 mm of electrode alongside an 11.9 mm die means a die 2.26×
wider (60.5 mm² against 26.8 mm²), which places **422 dies on a 200 mm wafer against 1025**
for the 5 mm build — 41 %, not half — and drops silicon efficiency from 0.0342 to 0.0205
TOPS/W/mm². The count is a placement (`layout.dies_per_wafer`: rows along the wafer edge in
both orientations, a die counted only when all four corners are inside the usable radius),
not a square grid drawn around the wafer — that grid claimed 1376 dies, which is more silicon
than a 200 mm wafer holds. Since the chip is not fabricated yet, that is a tapeout trade, not
a respin.

**B. Optical chiplet for data (a new chip).** GPU WDM transmitter → PTA photodiode front end.
Removes the DAC/driver from the PTA side but requires replacing the MZM input encoder,
re-deriving the operand map (`weights.drive_voltages` is a voltage map today), and a new
receiver design on the PTA. This is the only option that makes "optical chiplet" mean what
the phrase usually means — and it is months, not a package decision.

**C. Put the PTA's own light on the package (CPO, as modelled).** Laser/comb tile and fibre
feedthrough on-package, everything else unchanged. That is exactly what `cpo_link.json`
budgets: 3.3 dB assumed, 2.80 dB of SNR at 4 mW/line, recoverable with 8.55 mW/line for
+1.3 W. This is compatible with A — it only changes where the laser sits, not how data
enters.

**Recommendation:** A + C. A lower-V_π modulator and an in-package laser tile; keep the data
path electrical until there is a reason to rebuild the input encoder.

## 4. Can the PTA sit on top of a hot GPU?

The channel that cares is the **mux ring**, not the modulator: TFLN's Pockels effect is not
thermally sensitive, but a SiN ring at Q = 263 has a 5893.5 pm channel. Q = 263 is the
r16 Meep fit value; it is likely limited by the mesh resolution, not a final physical Q.

| Quantity | Value | Source |
|---|---|---|
| Mux channel FWHM | 5893.5 pm | λ/Q at Q = 263 |
| Resonance shift | 10.6 pm/K = **0.002 linewidth/K** | `dn_eff_per_k` 1.5e-5, n_g 2.186 |
| Trim power to track temperature | **3.65 µW/K** per ring | `tuning_power_mw`, π per 2.5 mW |
| Trim reach at the 2.5 mW budget | 7.29 nm ≈ **685 K** | same, `thermal.reach_k` |
| Trim reach if the heater needs 10× the modelled power | **68.5 K** | `heater_mw_per_pi_design` 25 mW/π, `thermal.reach_k_derated` |
| Rise at the 65 °C operating point | **38.1 K** over the 26.85 °C nominal | `thermal.rise_over_nominal_k` |
| Trim per mux ring at that point | **0.139 mW** | `thermal.trim_mw_at_operating` |
| Headroom at the operating point | **1.80×** derated, 18.0× at the assumed heater | `thermal.headroom_derated` / `headroom` |
| Comb channel spacing | 5 nm | config |
| Ring FSR | **14.6 nm** | `variation.fsr_nm`, reported as `thermal.ring_fsr_nm`: λ²/(n_g·2πR) at 1.55 µm, R = 12 µm, n_g = 2.186 |

Read that carefully, because it is reassuring for the wrong reason: the trim range is huge
only because the model's heater is assumed to give π of phase per **2.5 mW**
(`variation.HEATER_MW_PER_PI`). A real TiN heater on a 75 µm ring is nearer 20–30 mW/π, and
the repo now carries that as a named divisor rather than a range:
`heater_mw_per_pi_design = 25 mW/π`, 10× the nominal, reported as its own figure beside the
rosy one so the ceiling cannot be quoted alone. At the 65 °C operating point — 38.1 K over
the 26.85 °C nominal — the shift is 0.406 nm, the trim 0.139 mW per mux ring, the reach
68.5 K and the headroom 1.80×, against 685 K and 18× at the assumed heater. A GPU at 90 °C
against the model's 26.85 °C nominal is a 63 K rise: inside 68.5 K, but only just, and the
margin is entirely an unmeasured heater efficiency. The route-trimmer arithmetic in §2.1.3
(36 trimmers × 2.5 mW) would also have to be rescaled by the same factor, which changes the
90 mW thermal line in the power table.

What is *not* a problem, in-model:

- **Wavelength collisions.** 65 K × 10.6 pm/K = 0.69 nm, far below the 5 nm comb spacing, so
  the three channels do not walk into each other; and 7.29 nm of reach is half the 14.6 nm
  FSR (`thermal.reach_fraction_of_fsr` = 0.50), so the trim stays single-valued rather than
  wrapping onto the next resonance.
- **Uniform temperature.** Every ring shifts together, so a common correction handles it; the
  per-ring heaters handle the gradient across the 1.9 mm mux bank.
- **Dark current.** The receiver is LO-shot-limited, so a hotter diode raises the shot term
  but not the SNR's dominant scale.

What is genuinely open, and outside every model in the repo:

1. **Heater efficiency at temperature** — the whole margin rests on π per 2.5 mW, which §6
   calls a nominal. This is the first thing to measure.
2. **CTE.** SiN/SiO2/TFLN bonded stack on a package that cycles 25–90 °C; no stress or
   delamination model exists here.
3. **Calibration at temperature.** `verify.lane_trim` assumes a startup scan; it must run at
   operating temperature, and the 4 PD pairs are the only observables.
4. **Fibre feedthrough.** 24 ports must leave a hot package; nothing in the tree models the
   connector's thermal isolation, and §2.2's coupling losses are guesses.

**Verdict:** mechanically "PTA on top of the GPU" is a thermal-barrier problem, not a
photonic one, *provided* the mux rings keep a trim path and the calibration runs hot. In this
model it works with 68.5–685 K of trim reach depending on a heater number nobody has
measured; treat 63 K as the design point to prove, not a solved case. A thermal stand-off
that holds the photonics nearer 40–50 °C buys the margin more cheaply than better heaters,
because it also protects Q, loss and the TFLN bond.

## 5. What to change in the repo next

1. §2.2's wording and `cpo_link.json`'s `partition` strings now say explicitly that only light crosses the optical path — `COMB_SIG_IN` feeds the MZM's optical input — and that the operand crosses on the twelve differential pairs. `gpu_chiplet_tx` became `host_light_source`, since no transmitter is part of this budget. Done (`f237238`); the numbers above are unchanged by it.
2. The temperature operating point is now a config field — `optics_temperature_c` = 65 °C, with `heater_mw_per_pi_design` = 25 mW/π as the named divisor — and `pta cpo` reports the reach, headroom and trim power at it, so "can it sit on the GPU" is a number the pipeline prints rather than an argument. Done (`1fc8918`).
3. `pareto_sweep` now takes a `lengths_mm` axis — modulator length is the knob that buys back 26 % of wall-plug — and each point carries the die it costs: area, dies per 200 mm wafer and TOPS/W/mm², with the wafer count a corner-inclusive placement rather than a grid. Done (`4f6e54e`, `b6ef1a2`).

## 6. How the PTA compares with published accelerators

**Read the PTA column as a model output.** Every figure in the row marked *this PTA* comes
from `metrics.evaluate` on `configs/pta.yaml`, the same payload §1–§4 print, and no part
of this chip exists. They are model outputs at the assumed 25 GBd (§3), not measurements.
The rival rows are measured silicon unless the row says otherwise. The rows are also not
like-for-like: the workload, the precision and the power boundary differ from one row to
the next, and where an efficiency is the division of two published figures the row says
so.

**One operation per MAC.** A photonic paper's TOPS counts one operation per
multiply-accumulate; this model's TOPS counts the multiply and the add separately,
the convention a vendor's TFLOPS column uses. `configs/throughput_options.yaml`
says which each borrowed figure counts and halves this model's before comparing, so
the ratios below are the only place the two bases are mixed.

| Design | Throughput | Efficiency | Measured? | Ref |
|---|---|---|---|---|
| **This PTA**, 4 × 4 at 25 GBd | 2.4 TOPS | 0.92 TOPS/W | **no — model output at the assumed 25 GBd** | — |
| **This PTA**, 35 lanes at 25 GBd, 10 % clear of PACE | 183.8 TOPS (91.9 on one operation per MAC) | 8.01 TOPS/W (4.01 on one operation per MAC) | **no — model output at the assumed 25 GBd** | — |
| **This PTA**, 31 lanes at 25 GBd, 10 % clear of Lightmatter | 144.2 TOPS (72.1 on one operation per MAC) | 7.10 TOPS/W (3.55 on one operation per MAC) | **no — model output at the assumed 25 GBd** | — |
| **This PTA**, 40 lanes on 8 lines at 40 GBd, 1.04× the H100's throughput, **635.1 mm² — 35.1 mm² over the card's 600 mm² limit** | 1024.0 TOPS (512.0 on one operation per MAC) | 12.97 TOPS/W (6.48 on one operation per MAC) | **no — model output at the assumed 40 GBd** | — |
| **NVIDIA H100 SXM**, 80 GB HBM3 | 989 TFLOPS fp16 tensor, dense (1,979 with sparsity); 3.35 TB/s memory bandwidth | 1.4 TFLOPS/W (derived) | vendor spec, not measured here | [7] |
| Lightmatter, four 128 × 128 cores | 65.5 TOPS | 0.82 TOPS/W (derived) | measured | [1] |
| Lightelligence PACE, 64 × 64 | 8.19 TOPS | 2.38 TOPS/W with lasers | measured | [2] |
| Taichi, 64 × 64 chiplets | — | 160 TOPS/W, on-chip | measured | [3] |
| Xu et al., vector convolver | 11.3 TOPS vector, 3.8 matrix | — | measured | [4] |
| Q.ANT NPU Gen 2 | 8 GOPS | — | **vendor spec, not measured** | [5] |

**Current status.** Lightmatter's 65.5 TOPS result is a research demo, not a
current compute product. Its write-up presents the work as a photonic AI
acceleration research breakthrough and says the problem to solve today is
interconnecting chips; its current product pages list Passage interconnect and
Guide light engines, with Envise under Research [8]. Q.ANT's NPU Gen 2 is a
shipping PCIe card and server [5]. LRZ tested the Gen 2 cards in operation and
reports 500 Mops/s on each of eight optical channels, about 4 Gops/s in total [9].
Q.ANT's 8 GOPS stays the vendor's product-page figure, not measured here; the
LRZ total is a separate evaluation figure [5][9].

**Against a GPU the gap is two gaps, not one.** The H100 SXM row states 989 TFLOPS of
dense fp16 tensor math, 1,979 with structured sparsity, beside 3.35 TB/s of HBM3
bandwidth [7]. The 2.4 TOPS here is about 400× below the first figure. The second has
no counterpart: this build multiplies in light, its 4 × 4 weights sit in ring heaters,
and no matrix is read from memory, so there is no memory bus to quote — the data path
is the converter, 25 GS/s on each lane. Efficiency is closer than the throughput gap
suggests: 0.92 TOPS/W against about 1.4 TFLOPS/W if the dense fp16 figure is divided
by the 700 W TDP. Both are peak figures at an assumed or a stated clock, and neither
is a measurement of either part.

**Where the PTA is not behind.** Efficiency sits in the same band as the two measured
systems: 0.92 TOPS/W against Lightmatter's 0.82 and PACE's 2.38, and both count their own
lasers the way this writeup counts ours. Lightmatter's 0.82 is my division of its 65.5 TOPS
by 79.6 W (78 W electrical plus 1.6 W optical), not a figure the paper states. Precision is
also in the band: 7.7 ENOB against PACE's 7.6-bit matrix-vector product. Lightmatter counts
its operations as 16-bit block floating point, though each weight cell stores only 7 bits.

**Where it is behind, and why that is a port count.** On one operation per MAC, 1.2 GMAC/s is
55× below Lightmatter's 65.5 and 6.8× below PACE's 8.19; the throughput column here
counts a multiply and an add separately, so comparing 2.4 TOPS with either figure
directly would halve the gap. Throughput is `2·N²·K·baud`, so it grows as the square of
the lane count: the 4 × 4 build is small by design, not by arithmetic. At N = K = 8 the same
model gives 25.6 TOPS at the same 25 GBd. The gap is then one die against a package of four
128 × 128 cores [1] — scale, not efficiency.

**Where the comparison breaks down.** Lightmatter and Taichi claim precision on real
networks; ours is an analog `snr_db` of 47.98 dB with no network run, and the 7.7 ENOB is
that SNR restated, not a converter measurement. Taichi computes with diffraction and
interference rather than wavelength-multiplied weights, so its 160 TOPS/W is a different
kind of operation; the paper's second figure is area efficiency, 879 TMAC/s/mm², not a
throughput, so its row leaves the throughput column empty. Xu et al. spread the vector over
a comb they generate off the chip, so their bench is not a chip area. Q.ANT's 8 GOPS comes from
the vendor's product page.

**What the ratios leave out.** The field's own papers warn that TOPS/W moves with what is
counted. ROCKET, an RNS photonic design, finds the cost of data conversion a serious limit
on the multiply the optics do for free [6]. Our 0.92 TOPS/W does carry a converter budget
— 2 pJ per symbol, split 0.8 pJ DAC and 1.2 pJ ADC — and the trim heaters' 2.5 mW each, so
it is not an optics-only figure. It is still a model's boundary, not a measured one.

**The range behind the margin.** The efficiency column above is also the one that rests on
two terms nobody has measured: the laser's wall-plug efficiency and the trim budget per
heater. `configs/throughput_options.yaml` states a range for both, in an assumptions block
of its own — `laser_wpe` from 10 % to 40 %, `trim_budget_mw` from 1.0 mW to 5.0 mW, with
the model's own 20 % and 2.5 mW between them, and nine corners over the two. Where the
ends come from is written there too, in the block's own `source` line: they are a local
placeholder. A 10 % laser is a poor one and 40 % is a good one; 1 mW of trim per heater is
a lean one and 5 mW is a thirsty one; the range has to bracket the 20 % and 2.5 mW that
`configs/pta.yaml` carries as the nominal guess. No paper, foundry or bench sets either
end, which is why the block is marked local, and the range is a bound on the guesses
rather than on the part.

That range is what the card's compatible target is held to. It states a margin of 10 % over
PACE on both figures, and the sweep check evaluates every corner of the range and reports
the lane count each one needs to hold that margin. The counts run from 18 lanes at 40 %
wall-plug and 1.0 mW of trim to 35 at 10 % and 5.0 mW, and the card carries 35: the worst
corner's count, so the lead is claimed of the part across the range rather than of one
guess of those two terms. At that bank the model gives 184 TOPS at 8.0 TOPS/W, 11.2×
PACE's throughput and 1.7× its efficiency on one operation per MAC. The margin therefore
has a written basis, and the build fails when the card's lane count does not hold it at
every corner. What neither has is a measured one: the two terms stay unmeasured until the
bench in the next section reports a wall-plug efficiency and a trim power at temperature.

**The faster measured part, answered by the same rule.** The table's first measured row is
Lightmatter at 65.5 TOPS and 0.82 TOPS/W, and the card now carries a target for it beside
the PACE target, on the same lane-only lever. `configs/throughput_options.yaml`'s
lightmatter target holds that published four-core part by the same 10 % margin, across the
same nine corners of the assumed range. The bank it finds is 31 lanes, the same number at
every corner, because throughput is the figure this part asks for and lanes are the only
thing the option moves; at that bank the model gives 144 TOPS at 7.10 TOPS/W, which is
1.10× its throughput and 4.31× its efficiency on one operation per MAC, inside the card's
power and area limits. The build fails when the card carries fewer lanes than the hardest
corner needs, which is the rule the PACE target is held to as well. Read the bank and both
ratios as the model's, like every other figure here: they are what the system model and
the card's sweep print at the assumed 25 GBd, the part has not been measured, and a ratio
to a chip someone else measured is not a measurement of this one. The layout draws 4 lanes
and 3 lines, so its 31 lanes on 3 lines are `die_envelope_um` arithmetic, not a build: the
throughput report's build check says the bank needs a freeform core solved for the bank's
lane ports and imported with `pta import-em`; a `layout.build_chip` run, which rebuilds the
mux bank, lane fan-in, pads and routes; core DRC with `drc.check_gds` on the freeform
rules at `drc_freeform_um`, opening test included; chip DRC with `drc.check_gds` on the
waveguide rules, shorts and connectivity, then the electrical deck's DRC and LVS; and
a `layout_manifest.json` with the bank's `IN_*` and `OUT_*` core ports, the build's
`CH_IN_*` line ports, the bank's die bounds and an em_verified core status. The
floorplan check and `configs/em_solve_plan.yaml` read that manifest. The 31 lanes also span
120 µm at the 4 µm `port_pitch`, with 2 µm clear at each edge inside the 124 µm
`design_ly` of `configs/pta_31lane.yaml`, so that config's port row fits its region; the
golden build stays at 20 µm and its throughput report says the region would have to grow
before the bank is drawn. The cell card carries that bank's freeform core variant with 62
ports in a 24 × 130 µm cell, beside the golden 24 × 26 µm core cell, so a 31-lane build
picks its core cell by port count.

**Lightmatter metric mapping.** The table maps the published Lightmatter figures to our report files. "Same definition" means the same operation count and power boundary.

| Lightmatter metric | Lightmatter value and definition | Matching report file and field | Same-definition conversion | Definition gap |
|---|---|---|---|---|
| Throughput | 65.5 TOPS, four 128 × 128 cores, measured, one operation per MAC | `throughput_report.json` → `lightmatter_target` (31 lanes, 3 lines, 25 GBd); `metrics.json` → `tops` | Our `tops` is `2·N²·K·baud` and counts multiply and add separately. Halve it: 144.2 TOPS becomes 72.1 TOPS on one operation per MAC, 1.10× Lightmatter. | Model output at the assumed 25 GBd, not measured. |
| Power | 79.6 W: 78 W electrical plus 1.6 W optical | `metrics.json` → `power_w.total` and its `laser`, `rf_drive`, `dac_adc`, and `thermal_tuning` parts; the same target row in `throughput_report.json` | Use total wall-plug power with electrical and optical power included. | Laser wall-plug efficiency and trimmer power are assumptions; the report sweeps both. |
| Energy efficiency | 0.82 TOPS/W = 65.5 TOPS / 79.6 W | `metrics.json` → `tops_per_w` and `energy_per_mac_fj`; `throughput_report.json` efficiency ratio to Lightmatter | Use the same one-operation-per-MAC count and total power. Halving throughput keeps power the same: 72.1 TOPS / 20.3 W = 3.55 TOPS/W on one operation per MAC. | Model output only; it rests on unmeasured laser wall-plug efficiency and trimmer power. |
| Precision | 16-bit block floating point, 7 bits per weight cell, and accuracy on real networks | `metrics.json` → `snr_db` and `enob_bits`; `verification.json` signed matrix-vector error; `verify_in*.npz` lane amplitudes | No direct conversion. `enob_bits = (snr_db − 1.76) / 6.02` is an analog noise figure, not block floating-point accuracy. | A network-level accuracy result with the same network, bit format, and scoring rule is missing. The golden 4×4 build values (48 dB SNR, 7.68-bit ENOB, and 0.51% error) do not match Lightmatter's precision claim. |

Supporting physical-input reports are `mux_resonance_fit.json` (ring detuning against the 20 pm limit), `mux_smatrix.npz` (imported drop path for drop loss), and `em_block_report.json` (which block models are solve-backed). Through rejection comes from the solved monitor data, not from a field in `mux_smatrix.npz`.

**The GPU target, and the die it costs.** The card's third target answers the fastest row
in the table rather than the measured photonic field: 40 lanes on 8 lines at 40 GBd, which
the model puts at 1024.0 TOPS (512.0 on one operation per MAC) and 12.97 TOPS/W (6.48 on
one operation per MAC). That is 1.04× the H100's throughput on the shared basis and 9.18×
its derived efficiency, and it draws 79.0 W, inside the card's 150 W limit. The cost is the
die: 635.1 mm² against the 600 mm² limit, 35.1 mm² over, which is 15.9 mm² for each of the
40 lanes at that rate. Nothing in the tree has placed or solved the wider bank, so read the
row as the bound the lanes buy, not as a layout: the throughput follows from `2·N²·K·baud`
and the area follows the same lanes. Where the PACE and Lightmatter targets state a margin
and a bank the sweep holds them to, this one states a rate and a lane count the card
carries, and the build guards its die against the limit instead.

**The gap none of these numbers closes.** No rival row here states its throughput at an
*assumed* rate with modulator bandwidth, skew and converter resolution still TBD. Ours does,
and §3 says why: 2.4 TOPS is what the model gives at 25 GBd if that rate holds. A
comparison against measured parts is only as good as that assumption, so read this table as
the model's position among them, not as a result. The comparison that would settle it is a
workload: one network with an accuracy number and a latency that both sides report. We have
neither.

[1] Ahmed et al., "Universal photonic artificial intelligence acceleration", Nature 640,
368–374 (2025). https://doi.org/10.1038/s41586-025-08854-x
[2] Hua et al., "An integrated large-scale photonic accelerator with ultralow latency",
Nature 640, 361–367 (2025). https://doi.org/10.1038/s41586-025-08786-6
[3] Xu et al., "Large-scale photonic chiplet Taichi empowers 160-TOPS/W artificial general
intelligence", Science 384, 202–209 (2024). https://doi.org/10.1126/science.adl1203
[4] Xu et al., "11 TOPS photonic convolutional accelerator for optical neural networks",
Nature 589, 44–51 (2021). https://doi.org/10.1038/s41586-020-03063-0
[5] Q.ANT, "The photonic AI accelerator", product page, accessed 2026.
https://qant.com/photonic-computing
[6] Zhang et al., "ROCKET: an RNS-based photonic accelerator for high-precision and
energy-efficient DNN training", ICS '25, 1020–1033 (2025).
https://doi.org/10.1145/3721145.3734529
[7] NVIDIA, "NVIDIA H100 Tensor Core GPU" datasheet, H100 SXM column: 1,979
TFLOPS fp16 tensor with sparsity (989.4 without), 3.35 TB/s, 80 GB HBM3, up to 700 W
TDP. https://www.nvidia.com/en-us/data-center/h100
[8] Lightmatter, "A New Kind of Computer", blog, 9 April 2025 (describes the 65.5
TOPS work as research and names chip interconnect as today's problem); Lightmatter,
"Passage M-Series Photonic Superchip" product page, accessed 27 December 2026
(lists Passage and Guide as products and Envise under Research).
https://lightmatter.co/blog/a-new-kind-of-computer
https://lightmatter.co/products/m1000
[9] Leibniz-Rechenzentrum (LRZ), "LRZ Puts Photonic Computers to Real World Test",
21 April 2026. https://www.lrz.de/en/news/detail/photonic-computers-in-real-world-test

## Confirming the speed

Nothing here is measured today. These are the criteria that would close the four TBD rows
above and turn the assumed rate into a number; each lands back in the row that is open now, so
the caveat and the model move together.

| TBD | What confirms it | Accept when | Lands in |
|---|---|---|---|
| Modulator bandwidth, chirp | EO `S21` of a standalone MZM — VNA plus a photodiode faster than the drive — then a PRBS eye with all 12 pairs driven at once | the 3 dB point is at or above the assumed baud rate, and the eye is open at 1e-12 BER at that rate | §2.1.1, and a field beside `baud_ghz` |
| Skew between pairs | pair-to-pair delay against one reference pair, measured at the pads | the spread is a tenth of a unit interval or less at the assumed rate, so the 12 pairs still land on one symbol | §2.1.1, same place |
| DAC and ADC resolution | converter ENOB from a sine fit at the sample rate, at the swing the drive needs | the measured ENOB is at least the link model's, so the link rather than the converter sets the bits | §2.1.1 and §2.1.2 |
| Latency | end-to-end group delay from the drive pads to the ADC output, which is also what any timing budget is tested against | a recorded delay with its uncertainty, and a budget here that reproduces it | a timing block this writeup does not have |

Throughput becomes a confirmed figure only after the eye passes: it is the same `2·N²·K·baud`
product with the measured rate in place of `baud_ghz`.

## What the bench has to measure

The acceptance table says what would close each TBD; this one says what has to be on a bench to
produce it, in the order to spend money in. Each row accepts on a number, because a curve that
looks plausible is not a criterion.

| # | Measurement | Bench setup | Accept when |
|---|---|---|---|
| 1 | Heater efficiency at temperature | a thermal-chuck probe station on a mux ring with its heater: bias power against resonance shift at 25, 40 and 65 °C | π per 2.5 mW survives at 65 °C — the operating point's trim stays inside the 2.5 mW budget, so `thermal.headroom_derated` is still at or above 1 — and the mW/K curve the lane trim will use is recorded |
| 2 | EO `S21` | a VNA on a standalone MZM, with a photodiode faster than the drive; the same part gives V_π at the drive's rate | the 3 dB point is at or above the assumed baud rate, and the V_π measured there decides which of the 5, 10 or 20 mm modulators §3 trades |
| 3 | The twelve-pair eye | a PRBS source and BERT driving all 12 differential pairs at once, pair-to-pair delay taken against one reference pair at the pads | the eye is open at 1e-12 BER at the assumed rate, and the pair spread stays inside a tenth of a unit interval |
| 4 | Latency | time-domain group delay from the drive pads to the ADC output, with its uncertainty stated | a recorded delay with its uncertainty, and a timing block here that reproduces it |

Nothing measured on this bench moves a figure in this writeup until it lands in the row that is
open now: a pass retires a TBD, and a fail moves the assumption and the model together.

MIT, © 2026 Dave Cook. See `LICENSE` in the repository root.
