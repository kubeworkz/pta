"""Probe the solid-slab split: is the +10% weak-lane error the 2 um monitor window?

One forward solve of the filled-solid design region at 100 nm -- the geometry STRAIGHT_AMP was
measured on -- with, on the shared output plane at x = +4 um:

  * mode monitors on each lane at 2.0, 2.5 and 3.0 um window width,
  * a flux monitor over each 2.0 um lane window,
  * a flux monitor over the whole non-PML plane.

For a pure mode |a|^2 equals the power through its window, so |a|^2 / flux (per lane, same
window) measures how much of what the window sees is not the detected mode. The discriminator is
the split ratio across widths: if it walks from 0.379 to tidy3d's 0.345 as the window widens, the
error is the mode projection; if it is flat, the fields themselves differ, and the anisotropic
slab through Meep's PML (or the 100 nm subpixel edge) is the suspect.

    micromamba run -n meep python meep/solid_probe.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import epoch1 as E  # noqa: E402  (needs the path above)

import meep as mp  # noqa: E402

RES = 10.0
LINE, INPUT = 0, 0
WIDTHS = (2.0, 2.5, 3.0)
X_PLANE = E.DESIGN_LX / 2 + 1.0
FREQ = float(E.FREQS_MEEP[LINE])
RUN = E.PERIODS / FREQ
TIDY3D = (0.7445320292625228, 0.2571220764492853)   # STRAIGHT_AMP[0], 1550 nm

weights = np.ones(E.grid_shape(RES))
sim, monitors = E.build_simulation(LINE, INPUT, weights, RES, input_monitor=True)
named = [("in", monitors[0]), ("out0_w2.0", monitors[1]), ("out1_w2.0", monitors[2])]

for width in WIDTHS[1:]:
    for out in range(E.N):
        named.append(
            (
                f"out{out}_w{width}",
                sim.add_mode_monitor(
                    FREQ,
                    0,
                    1,
                    mp.ModeRegion(
                        center=mp.Vector3(X_PLANE, E.port_y(out), 0.0),
                        size=mp.Vector3(0.0, width, E.T_SIN + 1.5),
                    ),
                    yee_grid=False,
                ),
            )
        )

lane_flux = [
    sim.add_flux(
        FREQ,
        0,
        1,
        mp.FluxRegion(
            center=mp.Vector3(X_PLANE, E.port_y(out), 0.0),
            size=mp.Vector3(0.0, 2.0, E.T_SIN + 1.5),
        ),
    )
    for out in range(E.N)
]
plane_flux = sim.add_flux(
    FREQ,
    0,
    1,
    mp.FluxRegion(
        center=mp.Vector3(X_PLANE, 0.0, 0.0),
        size=mp.Vector3(0.0, E.CELL[1] - 1.6, E.CELL[2]),
    ),
)

sim.init_sim()
started = time.time()
sim.run(until=RUN)
elapsed = time.time() - started

amps = {}
for label, mon in named:
    alpha = np.asarray(sim.get_eigenmode_coefficients(mon, [1]).alpha)
    amps[label] = complex(alpha[0, 0, 0])

# pymeep's accessor is the module function mp.get_fluxes(flux); Simulation has no such method.
flux = {
    "lane0": float(mp.get_fluxes(lane_flux[0])[0]),
    "lane1": float(mp.get_fluxes(lane_flux[1])[0]),
    "plane": float(mp.get_fluxes(plane_flux)[0]),
}
a_in = abs(amps["in"])

# dump the raw numbers before formatting, so a print-side bug cannot cost another 12-minute solve
Path(__file__).with_name("solid_probe_raw.json").write_text(
    json.dumps(
        dict(incident=a_in, flux=flux, amps={k: [v.real, v.imag] for k, v in amps.items()}),
        indent=1,
    )
)

print(
    f"meep {mp.__version__} | solid design region, line{LINE}_in{INPUT}, "
    f"resolution {RES:.0f} px/um, {elapsed:.0f} s | incident |a| {a_in:.4f}"
)
print(
    f"  flux  lane0 {flux['lane0']:.4f}  lane1 {flux['lane1']:.4f}  plane {flux['plane']:.4f}"
    f" | lane/plane {flux['lane0'] / flux['plane']:.4f}, {flux['lane1'] / flux['plane']:.4f}"
)
print(
    f"  flux split ratio (amplitude) {(flux['lane1'] / flux['lane0']) ** 0.5:.4f}"
    f" | power ratio {flux['lane1'] / flux['lane0']:.4f} | tidy3d 0.3453"
)
print("  width |   |a0|   |a1|  ratio  | |a0|^2/flux0 |a1|^2/flux1 |   |t0|   |t1|")
rows = {}
for width in WIDTHS:
    a0 = abs(amps[f"out0_w{width}"])
    a1 = abs(amps[f"out1_w{width}"])
    t0, t1 = a0 / a_in, a1 / a_in
    rows[f"{width:.1f}"] = dict(
        a0=a0, a1=a1, ratio=a1 / a0, t0=t0, t1=t1,
        a0_over_flux=a0**2 / flux["lane0"], a1_over_flux=a1**2 / flux["lane1"],
    )
    print(
        f"  {width:5.1f} | {a0:6.4f} {a1:6.4f} {a1 / a0:6.4f} |"
        f" {a0**2 / flux['lane0']:11.4f} {a1**2 / flux['lane1']:11.4f} |"
        f" {t0:6.4f} {t1:6.4f}"
    )
print(f"  tidy3d STRAIGHT_AMP[0] {TIDY3D[0]:.4f} {TIDY3D[1]:.4f}  ratio {TIDY3D[1] / TIDY3D[0]:.4f}")

out = Path(__file__).with_name("solid_probe.json")
out.write_text(json.dumps(dict(incident=a_in, flux=flux, widths=rows), indent=1))
print(f"  wrote {out}")