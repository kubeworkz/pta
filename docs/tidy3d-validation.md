# Tidy3D direction, normalization and phase check

`artifacts/tidy3d/tidy3d_validate_straight.json` is a minimal straight SiN waveguide used
to validate the assumptions behind the Tidy3D importer before trusting a full-core result.
It shares the source and monitor builders with `tidy3d_verify_in*.json`; the intended
differences are the straight geometry and the fact that only lane 0 is populated.

## What is simulated

- A 21 µm SiN strip (`design_lx + 2*stub_len`) on the SiO2 cladding, with the TFLN slab
  above it. The strip is drawn from −10.5 to +10.5 µm, matching the core access stubs, and
  stops 1.2 µm short of the PML; the slab spans the full 24 µm domain and runs through the
  absorber. The background is solid SiO2, so nothing in the volume ends in air.
- Mode source at `x = -design_lx/2 - 1 = -10 µm`, `y = port_y(0)`, forward `"+"`. The guide
  starts 0.5 µm before the source plane, so the source launches the guided SiN mode.
- `out_0` mode monitor at `x = +10 µm`. It is 20 µm from the source and 0.5 µm before the end
  of the strip, mirroring the monitor position inside the core output stub.
- `refl_0` mode monitor 0.4 µm before the source. The source launches forward only, so this
  plane sees the reflected wave alone.
- The same source as the core verification specs: size, pulse, mode spec, frequency grid and
  PML boundaries. The output and reflection monitors are widened to 8.0 µm in y, with the
  TFLN slab matched to them, because the 2.0 µm per-lane window used by the core files is
  narrower than the guided mode's tails: on an identical guide it reads 0.826 where the
  8.0 µm monitor reads 0.931. Both of those readings sit downstream of the same 2.5 µm mode
  source, though, so their ratio is what the two windows do *together* with that launch, not
  two independent monitor widths — step 3 covers what that leaves open. Direction, mode spec,
  frequency grid and monitor names stay shared.
  The simulation is centred on lane 0, so the guide sits in the middle of the domain.

The group-index fit needs the **source-to-output-monitor distance**, 20 µm, not the 21 µm
physical guide length. The checker reads both centres from the `SimulationData`, so there is
no length to pass or get wrong.

## Run it end to end

From the project root, configure the Tidy3D API key once (or set `TIDY3D_API_KEY`):

```bat
.venv\Scripts\tidy3d.exe configure
```

With the venv active, submit the spec and download the result:

```python
import tidy3d as td
import tidy3d.web as web

sim = td.Simulation.from_file("artifacts/tidy3d/tidy3d_validate_straight.json")
web.run(
    sim,
    task_name="pta_straight_validation",
    folder_name="pta",
    path="artifacts/tidy3d/tidy3d_validate_straight.hdf5",
)
```

`web.run` prints the task URL and estimated FlexCredit cost, then writes the HDF5. Run the
checker:

```bash
python -m pta.validate_straight artifacts/tidy3d/tidy3d_validate_straight.hdf5
```

It prints the forward and backward powers at each comb line, the reflection-monitor power
and the group index fitted over the derived source-to-monitor distance.

## Checklist

1. **Load the result.** `td.SimulationData.from_file(...)` succeeds and exposes `out_0` and
   `refl_0` with `direction`, `f` and `mode_index` dimensions.
2. **Forward direction.** For `out_0`, `amps.sel(direction="+", mode_index=0)` is the strong
   signal and `direction="-"` is the numerical floor: the straight run reads 0.93 forward
   against ≈2e-4 backward, a 36 dB split. Nothing in the volume reflects at a percent level
   (step 4 measures that floor), so require at least 20 dB and treat a `"-"` within 10 dB of
   `"+"` as a label, monitor-size or source-direction error. If `"+"` is dark and `"-"` carries
   the power, the importer's direction convention is reversed — stop and fix it before importing
   a core.
3. **Absolute normalization — open until a wide-source run exists.** The forward power `|a|²`
   is close to 1, and over the 20 µm path the propagation loss is under 0.001 dB. The straight
   run measures 0.9304 / 0.9299 / 0.9294 at 1545 / 1550 / 1555 nm with these 8.0 µm monitors,
   and **that deficit is not yet attributed**. The source plane is 2.5 µm, and a local mode
   solve of the same cross-section puts only ≈94 % of the guided flux inside a plane that
   narrow (`notebooks/straight_guide_width_sweep.ipynb`), so the launch alone could account
   for it whatever the monitor width. Until a run with a wide (≥ 8 µm) source exists, do not
   read ≈0.93 as propagation, coupling or facet loss — and do not quote 0.93–0.95 as the
   expected value either: the expectation is ≈0.93 if the source truncation is the limit and
   ≈1.0 if it is not. A value near 0.25 or 2 means the portal data needs a source-amplitude or
   power normalization before it can be used as an S-matrix. The 2.0 µm monitor reading of
   ≈0.83 against the 8.0 µm one is confounded the same way, because both sat downstream of the
   one narrow source: it shows the monitor plane matters but not by how much.
4. **Reflection monitor — a floor, not a facet reflectance.** `refl_0` sits upstream of a
   forward-only source, so its backward `direction="-"` amplitude is the reflected wave and
   nothing else: the straight run measures 2.6e-4 at the first comb line falling to 1.7e-4,
   −36 to −38 dB. That is two orders below the 1–2 % a plane-wave Fresnel estimate at the
   SiN/SiO2 step would suggest, because at the strip end most of the mode travels in the slab
   and cladding; `out_0`'s backward wave is the same reflection read 20 µm further on
   (≈2.2e-4). Use the number for three things only. The two monitors must agree on it, which
   checks that both extract the same backward wave. It is a regression canary: a jump to 1e-3
   or above means the model changed — a structure clipped, a monitor crossing a material
   edge, too thin a PML — not that the guide began reflecting. And it fixes the level at
   which the straight guide may be treated as reflection-free when the portal data is turned
   into a reciprocal S-matrix. It is **not** an independent direction test: with a
   forward-only source behind it, this plane reads small numbers under either label, so a
   swapped convention would look identical here. Direction is decided by `out_0` in step 2.
   Do not quote this number as a device reflectance; one run cannot separate the strip-end
   reflection from the absorber's residue.
5. **Phase.** Unwrap `angle(out_0.amps)` along the comb and fit it against angular frequency.
   The slope should be linear and give a sensible group index via
   `n_g = +c * dφ/dω / L`, where the script takes `L = 20 µm` from the source and monitor
   centres. The sign follows Tidy3D's `e^{-iωt}` convention, in which a forward wave has
   `exp(+ikx)` and its phase increases with frequency. The absolute phase is not meaningful
   (source phase and monitor reference are arbitrary); the slope and the relative phase
   across the three comb lines are.
6. **Record the numbers.** Keep the forward/backward powers, reflection level and fitted
   group index with the result, then repeat the same checks on a full-core verify result.
   The current straight result: forward `|a|²` 0.9304 / 0.9299 / 0.9294, backward ≈2.2e-4,
   reflection ≈2.6e-4 falling to 1.7e-4, `n_g` ≈ 2.186.

The script selects `direction="+"` and mode 0 for the forward output, `direction="-"` for
the backward output, and `direction="-"` on `refl_0` for the reflection. It centres the
frequency axis before fitting so the ~1e15 Hz values do not lose precision.

If steps 2–3 fail, do not import a full-core result: the reciprocal reconstruction would be
built on a wrong direction or scale. If they pass, the same `out_*` extraction can be used
for the four core verification runs.

To reproduce the normalization and the group index, `notebooks/mode_monitor_normalization.ipynb`
runs one slab simulation with a 2.0 µm and an 8.0 µm `ModeMonitor` on the same plane: it returns
the 8.0 µm forward power above, 0.797 for the 2.0 µm monitor, and `n_g = 2.186` from the same
data, so the power the narrow window misses does sit outside it. That is where the power sits,
not what the window alone costs: both readings come from the one 2.5 µm source, so the 14 % gap
belongs to the window and the launch together (step 3). The layout comparison is no cleaner —
≈0.83 on the full-core slab against 0.80 here changes the geometry as well as the window — and
neither number is a window-only correction to carry onto another result.

MIT, © 2026 Dave Cook. See `LICENSE` in the repository root.
