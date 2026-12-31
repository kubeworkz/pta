# Custom TFLN-on-SiN PhotonForge technology plan

Goal: build a PhotonForge technology and cell library that matches our hybrid stack:
`300 nm` SiN core, `300 nm` TFLN slab over a `50 nm` gap, heaters, RF metal, photodiode,
passivation opening, device marker and alignment marks.

Keep the current layout and `configs/layer_map.yaml` unchanged until the foundry supplies
its real values.

## What to reuse

| Source | Reuse | Do not reuse |
|---|---|---|
| Luxtelligence `LNOI400` | TFLN slab/ridge extrusion pattern, EO phase-shifter and MZM cell structure, CPW pad and edge-coupler utilities, Tidy3D/Circuit model wiring, parametric technology factory | Layer numbers, `400/200 nm` thicknesses, Luxtelligence DRC rules, design manual values |
| Luxtelligence `LTOI300` | Via and multilayer metal extrusion example, terminated MZM and ring-resonator cell patterns | Tantalate material stack, `20/0`–`23/0` metal layers, its DRC rules |
| SiEPIC `siepic-sin-forge` | Technology and `component()` package structure, SiN port and waveguide examples, cell/model wiring, KLayout DRC runset layout | SiN layer numbers, SiEPIC layer meanings, SiEPIC DRC values |
| SiEPIC `siepic-forge` | `ebeam()` parametric-technology structure, `LayerSpec`/`PortSpec`/`ExtrusionSpec` arrangement, component-library API | Silicon 220 nm stack, SiEPIC layer map, `SiEPIC_EBeam.drc` as our sign-off deck |

Use these packages as **reference code and API patterns**, not as sources of layer numbers
or rule limits.

## What must come from the foundry

1. **Layer map**
   - GDS layer and datatype for `sin_core`, `tfln_slab`, `heater`, `rf_metal`,
     `photodiode`, `oxide_open`, `exclude`, `align_mark` and reserved `0/0`.
   - Polarity, purpose, device-recognition layer and any via, contact, top-metal or
     redistribution layers.

2. **Material stack**
   - SiN thickness, TFLN thickness and slab thickness, oxide thicknesses, etch depths,
     sidewall angle and TFLN orientation.
   - Refractive-index data and dispersion for Tidy3D models.
   - Confirmation of our local assumptions: `t_sin=0.300`, `t_gap=0.050`,
     `t_tfln=0.300`, `wg_width=0.800 µm`.

3. **Port and mode rules**
   - Foundry SiN and TFLN waveguide cross-sections, widths and thicknesses.
   - TE/TM mode specification, edge-coupler port definition, mode-solver data and port
     pitch rules.
   - Confirmation of our local `2.8 µm` detection width and `800 nm` core port spec.

4. **DRC/LVS and deck files**
   - Foundry DRC deck and version, KLayout version, LVS deck, source-netlist format and
     extracted layers.
   - Optical rules for the freeform core and routing, electrical rules for heater, RF and
     pad openings, and density, fill, seal-ring, scribe-lane and alignment rules.

5. **Qualified cells and models**
   - Approved SiN routing cells, bends, tapers, MMI splitter, edge coupler, TFLN MZM or
     phase shifter, heater, GSG pad, photodiode and test structures.
   - Foundry-qualified simulation models or measured data for each cell. Do not copy
     open-PDK cells as tapeout-qualified cells.

## Work plan

1. **Define the technology shell.** Keep a custom `pta` technology module with our local
   layer and port definitions, but mark foundry fields `TBD`. Add tests for layer keys,
   extrusion stack and port specs.

2. **Add the stack and port specs.** Build extrusion specs for SiN, TFLN slab, heater, RF
   metal and photodiode from foundry data. Add SiN and TFLN port specs once the foundry
   confirms the cross-sections.

3. **Adapt p-cells and models.** Port the cell structure from Luxtelligence and SiEPIC only
   where it matches our stack. Start with straight, bend, taper, MMI, edge coupler, MZM,
   heater, RF pad and photodiode. Attach our own models and verify every cell's ports and
   layers.

4. **Adapt the DRC/LVS workflow.** Wrap the foundry KLayout deck, keep `src/pta/drc.py` as
   a pre-check, and replace `configs/electrical_deck.yaml` with the foundry adapter. Fill
   the mapping template and run `pta foundry-mapping`.

5. **Run acceptance gates.** Check:
   - Layer map has no collisions and matches `configs/layer_map.yaml`.
   - Stack cross-section and port spec match the foundry DRM.
   - All cells match their layers, sizes and ports.
   - GDS import passes for chip, core and splitter.
   - Foundry DRC/LVS passes before any EM/EO sign-off or layout update.
   - Frame, test structures and PDK cells match foundry cards.

No files or layout were changed in this plan.
