"""Photonic tensor accelerator (PTA) golden build.

A coherent frequency-comb, signed-weight photonic matrix-vector multiplier built from a
Tidy3D inverse-designed freeform SiN core bonded to an X-cut TFLN slab, assembled into a
full tapeout layout in PhotonForge.

Pipeline stages (see ``docs/implementation-plan.md``):

``design``   target weights -> freeform core S-matrix (+ optional Tidy3D job spec)
``import-em`` Tidy3D density + monitor amplitudes -> core_smatrix.npz
``layout``   core polygons -> DRC-clean PhotonForge chip -> GDSII
``verify``   circuit-level coherent homodyne matrix-vector multiplication check
``metrics``  TOPS/W, SNR and ENOB system model
``bundle``   portal upload manifest + zip archive
"""

from __future__ import annotations

from typing import Any

__version__ = "0.1.0"

__all__ = ["AcceleratorConfig", "load_config", "__version__"]


def __getattr__(name: str) -> Any:
    """Load the configuration names on first use, so the numpy modules import alone.

    ``pta.verify`` is pure numpy and has to import where the Meep solves run, and that
    environment has no ``yaml``: importing ``pta.verify`` must not pull in ``pta.config``.
    ``from pta import AcceleratorConfig`` and ``load_config`` still work, and are cached
    on first use.
    """
    if name in ("AcceleratorConfig", "load_config"):
        from . import config

        value = getattr(config, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
