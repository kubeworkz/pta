# PhotonForge foundry question list

Purpose: questions to send to the PhotonForge foundry for the missing layer map,
DRC/LVS deck, frame, test-structure and port rules. The questions are based on
`docs/photonforge-pdk-mapping-checklist.md` and
`configs/foundry_pdk_mapping.template.yaml`.

Our layout currently uses local placeholder layers and rules.

## Questions

1. **PDK inputs:** Which PDK package, version, DRM revision and layer-map file should we use?
2. **Layer map:** Please map our main local layers to your GDS layer and datatype:
   - SiN core `1/0`
   - TFLN slab `2/0`
   - Heater `10/0`
   - RF metal `12/0`
   - Photodiode `22/0`
   - Passivation opening `70/0`
   - Exclude/device marker `99/0`
   - Alignment mark `20/0`
   - Reserved shuttle layer `0/0` — must it remain empty?
3. **Extra layers:** Does your stack require via, contact, top-metal or redistribution
   layers that we do not draw now?
4. **DRC deck:** Which DRC deck file and version should we run, and which KLayout version
   is required?
5. **LVS deck:** Which LVS deck and version should we use? What source netlist format do
   you need, and which layers are extracted as nets? Our local deck extracts only heater
   and RF metal.
6. **Electrical rules:** Do our heater, RF metal and passivation-opening layers match your
   stack? How do your limits for width, space, pad size and pad-opening size/tolerance
   compare with our local values?
7. **Optical rules:** Which foundry rules apply to the freeform SiN core and routing
   waveguides for minimum width, gap, opening radius, bend radius, spacing, shorts and
   connectivity? Our local values are placeholders.
8. **Device recognition:** Do you need a separate recognition or exclusion layer for the
   freeform core, heaters, RF pads or photodiodes?
9. **Port rules:** What is the required optical port cross-section, width, thickness, mode
   and polarization? Is our local `800 nm` SiN strip port spec compatible, and what port
   pitch or taper rules apply?
10. **Die frame:** Which die field, seal-ring, scribe-lane, dummy-fill, density and
    alignment rules apply? Please send your frame card.
11. **Test structures:** Which monitors, cutbacks, kerfs and alignment marks are required,
    and on which layers? Please send your test-structure card.
12. **Supplied files:** Do you provide the layer-map, DRC/LVS, frame and test-structure
    files directly, or must we adapt our local cards?

Please mark any local placeholder that cannot be mapped directly to your PDK.
