# PhotonForge foundry PDK mapping checklist

Purpose: prepare the layer-map and DRC/LVS-deck mapping from the current local
`status: local` placeholders to the PhotonForge foundry PDK.

This checklist does not edit the layout, regenerate GDS, or start EM solves. Complete
the mapping first, then update the config/code cards and re-run the layout checks in a
separate change.

Use the [foundry question list](photonforge-foundry-questions.md) to ask for the missing
inputs.

## 1. PDK inputs to collect

Record these before filling any mapping cell:

- [ ] Foundry name and process name: `TBD`
- [ ] PhotonForge PDK package name and version: `TBD`
- [ ] DRM / design-rule document revision and date: `TBD`
- [ ] Foundry layer-map file (GDS layer, datatype, layer name, purpose): `TBD`
- [ ] Foundry DRC deck file and version: `TBD`
- [ ] Foundry LVS deck file(s) and version: `TBD`
- [ ] PhotonForge `Technology` name and version: `TBD`
- [ ] Port cross-section names, widths, thicknesses and polarization: `TBD`
- [ ] KLayout / verification-tool version required by the deck: `TBD`
- [ ] Foundry die-frame, seal-ring, fill and test-structure rules: `TBD`

## 2. Local design layers to map

Current source of truth:

- `configs/pta.yaml` → `layers`
- `configs/layer_map.yaml`
- `src/pta/pdk.py`
- `src/pta/config.py` → `DEFAULT_LAYERS`

The chip GDS draws seven layers. `align_mark` is drawn only in the test-structure block.
Fill the foundry target columns from the PDK/DRM.

| Local key | Current GDS | Purpose and drawn use | Foundry layer / datatype | Foundry layer name | Action (keep / rename / replace / remove) | Verified |
|---|---:|---|---|---|---|---|
| `sin_core` | `1/0` | Etched SiN core, routing waveguides, tapers, pads; chip, core, splitter, test structures | TBD | TBD | TBD | [ ] |
| `tfln_slab` | `2/0` | Bonded X-cut TFLN slab over modulator arms; chip and core | TBD | TBD | TBD | [ ] |
| `heater` | `10/0` | TiN thermo-optic heaters, leads and bond pads | TBD | TBD | TBD | [ ] |
| `rf_metal` | `12/0` | Au travelling-wave electrodes, leads and GSG pads | TBD | TBD | TBD | [ ] |
| `photodiode` | `22/0` | On-die photodiode absorber at hybrid outputs (placeholder device) | TBD | TBD | TBD | [ ] |
| `oxide_open` | `70/0` | Passivation opening over a bond pad | TBD | TBD | TBD | [ ] |
| `exclude` | `99/0` | Device marker / DRC exclusion around the freeform core | TBD | TBD | TBD | [ ] |
| `align_mark` | `20/0` | Alignment marks in the test-structure block only | TBD | TBD | TBD | [ ] |
| reserved `0/0` | `0/0` | Reticle frame, scribe lane and shuttle alignment marks; must stay empty in the design GDS | Must stay empty | TBD | Keep empty | [ ] |

Checks for this table:

- [ ] Every drawn layer has one foundry layer/datatype mapping.
- [ ] No two local layers map to the same foundry layer unless the DRM explicitly allows it.
- [ ] The reserved shuttle layers are recorded and are not drawn by any design cell.
- [ ] Layer polarity and purpose are checked: draw layer, grow/etch, slab, recognition/exclusion,
      pad opening, dummy fill and alignment mark.
- [ ] `configs/pta.yaml`, `configs/layer_map.yaml`, `src/pta/config.py` and `src/pta/pdk.py`
      will be updated together after the mapping is approved.
- [ ] `src/pta/pdk.py` layer names and `pf.LayerSpec` limits match the foundry PDK.
- [ ] The `SiN` port spec (`800 nm` strip, `2.8 µm` detection width, TE, target index) is
      checked against the foundry waveguide cross-section and port specification.

## 3. Auxiliary layers outside the chip layer map

These layers are local helper or package layers, not part of the chip PDK map. Check
that none collides with a foundry layer or reserved layer before submission.

| Card / drawing | Current GDS layers | Use | Foundry replacement or keep separate |
|---|---|---|---|
| `configs/die_frame.yaml` | seal `15/0`, outline `16/0`, fill `17/0` | Local die frame, seal ring and dummy fill | TBD; replace with shuttle/foundry frame card |
| `configs/test_structures.yaml` | core `1/0`, mark `20/0` | Local optical monitors, cutbacks, kerfs and marks | TBD; map core to PDK waveguide and marks to foundry align layer |
| `configs/bench_carrier.yaml` | pad `30/0`, metal `31/0`, outline `32/0` | Bench probe carrier only | Keep separate from chip submission unless required |
| `configs/laser_package.yaml` | package `40/0`, chip `41/0`, tile `42/0`, feedthrough `43/0`, fibre `44/0`, component `45/0` | Package assembly drawing only | Keep separate from chip submission |

## 4. DRC and LVS rule mapping

### 4.1 Local optical checks in `src/pta/drc.py`

These rules are currently implemented in code and are not a configurable foundry deck.

| Local check | Current local value | Foundry rule ID / value | Deck action | Verified |
|---|---|---|---|---|
| Freeform core width | `0.140 µm` | TBD | Replace with foundry core/freeform rule | [ ] |
| Freeform core gap | `0.140 µm` | TBD | Replace with foundry core/freeform rule | [ ] |
| Freeform core opening | radius `0.070 µm` at `0.140 µm` rule | TBD | Replace with foundry rule; confirm curve-aware behavior | [ ] |
| Waveguide width | `0.800 µm` | TBD | Replace with foundry single-mode waveguide rule | [ ] |
| Waveguide gap | `0.250 µm` | TBD | Replace with foundry spacing rule | [ ] |
| Cross-reference spacing and declared joints | `0.800 µm` joint width limit; current clearance | TBD | Map to foundry spacing/joint checks | [ ] |
| Shorts and optical connectivity | Positive-area overlaps; per-cell component counts | TBD | Map to foundry connectivity/device-recognition checks | [ ] |
| Port landing / stub repair | `0.600 µm` ingested-core landing limit; port pads recorded | TBD | Confirm foundry port and minimum-feature rules | [ ] |

### 4.2 Electrical deck in `configs/electrical_deck.yaml`

The whole card is `status: local`. Map each rule and replace the file with the foundry
deck (or adapt the loader to the foundry rule format).

| Deck item | Current local rule | Foundry rule / value | Action | Verified |
|---|---|---|---|---|
| `heater` width / space / pad | `1.0 / 1.0 / 30.0 µm` | TBD | Map to foundry heater/metal rules | [ ] |
| `rf_metal` width / space / pad | `4.0 / 4.0 / 30.0 µm` | TBD | Map to foundry RF/metal rules | [ ] |
| `oxide_open` width | `30.0 µm` | TBD | Map to foundry passivation-opening rule | [ ] |
| Pad opening registration | `40.0 µm` opening, `1.0 µm` tolerance | TBD | Map to foundry pad/via/opening rule | [ ] |
| LVS metal layers | `heater`, `rf_metal`; 80 declared nets | TBD | Map to foundry LVS layer names and extracted netlist; check vias/contacts | [ ] |

Open deck questions to resolve with the foundry:

- [ ] Does the foundry stack add via, contact, top-metal or redistribution layers not in the
      current drawing?
- [ ] Does the foundry require a separate recognition or exclusion layer for the freeform core?
- [ ] Are heater, RF and pad openings on the same foundry metal/opening layers as the current
      placeholder names?
- [ ] Does the foundry deck require a source netlist or CDL file for LVS, and how does it map
      to `layout_manifest.json` pads and nets?
- [ ] Are density, dummy-fill, seal-ring, die-edge, alignment-mark and test-structure checks
      supplied by the shuttle or run by the design side?
- [ ] Are minimum width/gap, bend radius, enclosure, notch and curvature rules different at
      the design cells than in the current local checks?

## 5. Validate a filled mapping

Copy `configs/foundry_pdk_mapping.template.yaml`, fill every required foundry field, and run
the validator from the repository root:

```bash
pta foundry-mapping path/to/filled_mapping.yaml
pta foundry-mapping path/to/filled_mapping.yaml \
  --map configs/layer_map.yaml \
  --deck configs/electrical_deck.yaml
```

`--map` and `--deck` select other local layer-map or electrical-deck files. Without them,
the validator uses the repository defaults. The common `--config` option selects another
local PTA configuration for the optical-rule checks. The command exits 0 when the mapping
is valid, or exits 1 and lists every issue in one run.

If the `pta` command is not installed, run the same arguments as
`python -m pta.cli foundry-mapping ...` from the repository root.

## 6. Community and open PDK comparison

These public PDKs show how to package a PhotonForge technology and cell library. None
can fill our foundry mapping or replace the foundry DRC/LVS deck.

| PDK | What it provides | Why it cannot fill our mapping | Reusable for a custom TFLN-on-SiN technology |
|---|---|---|---|
| SiEPIC (`siepic-forge`, `siepic-sin-forge`) | Open Si and SiN PDKs: `ebeam()` technology, layer stack, port specs and `component()` cell library with models | Si 220 nm SOI and SiN processes, not our hybrid stack; layer numbers collide with different meanings (`1/0` Si vs our SiN core, `2/0` Si slab vs our TFLN slab, `12/0` routing metal vs our RF metal); no DRC deck in the package | PDK package layout, port and component examples, and model wiring for a custom technology |
| Luxtelligence (`luxtelligence-lnoi400-forge`, `luxtelligence-ltoi300-forge`) | Standalone x-cut TFLN (400 nm film, 200 nm slab) and lithium tantalate PDKs: EO phase shifters, MZMs, MMIs, couplers, resonators, CPW pads and heaters with Tidy3D/Circuit models | Other material stacks with no SiN core; layer numbers collide (`2/0` LN ridge vs our TFLN slab; `22/0` LTOI M2 vs our photodiode); design rules and KLayout DRC runsets need access from Luxtelligence | TFLN slab/ridge extrusion patterns, EO/MZM cell structure, CPW and edge-coupler utilities, and model setup |
| Cornerstone (`cornerstone-forge`) | Open SOI220P passive 220 nm silicon PDK with heaters, fixed GDS cells and ports; source install; SiN300 listed as coming soon | Silicon process with no TFLN or available SiN platform; its own KLayout DRC rules apply only to Cornerstone; not yet on PyPI | Open PDK packaging structure, technology and component wiring, and KLayout DRC deck organization; watch SiN300 for a future standard SiN process |

Use these packages as design references for a custom TFLN-on-SiN PhotonForge technology:
extrusion specs, port specs, p-cell APIs, models and DRC deck layout. Do not copy their
layer numbers or rule values into the foundry mapping. Our mapping fields stay `TBD`
until the actual foundry PDK, DRM and DRC/LVS deck arrive.

See the [custom TFLN-on-SiN PhotonForge technology plan](custom-tfln-sin-photonforge-plan.md)
for the reuse table, foundry inputs and work sequence.

## 7. Replacement and sign-off sequence

Do this after the mapping table is complete; do not touch the current layout first.

1. [ ] Copy the foundry layer map into the PhotonForge technology and update the local
       `configs/layer_map.yaml` names/numbers.
2. [ ] Update `configs/pta.yaml` layer numbers and `src/pta/pdk.py` layer specs and port
       specifications.
3. [ ] Replace `configs/electrical_deck.yaml` with the foundry deck adapter, or load the
       foundry deck through PhotonForge/KLayout.
4. [ ] Replace local cardinal rules in `src/pta/drc.py` with foundry deck checks or document
       why the code checks remain as pre-checks.
5. [ ] Replace `configs/die_frame.yaml` and `configs/test_structures.yaml` with shuttle/foundry
       cards.
6. [ ] Re-run `pta submission`, `pta deck`, `pta pdk`, `pta frame`, `pta test-structures`
       and the GDS import check with the new mapping.
7. [ ] Only after the layout passes the foundry deck, regenerate GDS and start any required
       EM/EO solves or tapeout submission.

Do not report a foundry pass while the layer map, deck, frame, test-structure or PDK cards
still carry `status: local`.
