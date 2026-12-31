"""G6-aligned entry penalty for the shared-Hadamard 4x4 target draft.

The 4x4 default objective uses a per-line coherent cosine.  That metric is
blind to a few bad matrix entries and to a weak column.  Gate G6 is a per-entry
limit after one complex scale fit per line: phase <= 60 mrad and amplitude <=
0.2 dB.  This helper adds an L8 norm of those two normalized errors so the worst
matrix entry gets most of the penalty.
"""

from __future__ import annotations

import numpy as np

G6_PHASE_LIMIT_RAD = 0.060
G6_AMPLITUDE_LIMIT_DB = 0.2
# 0.2 dB as a natural-log field-amplitude ratio: exp(x) = 10**(0.2/20).
G6_AMPLITUDE_LIMIT_NP = G6_AMPLITUDE_LIMIT_DB * np.log(10.0) / 20.0
G6_POWER = 4
G6_PENALTY_WEIGHT = 0.25
_G6_EPS = 1e-24


def g6_entry_penalty(G, T, xp=None):
    """Return a smooth worst-entry penalty for one line's matrix ``G``.

    ``G`` and ``T`` are ``(N, N)`` complex matrices indexed ``[out, in]``.
    One complex scale is fitted in the same way as ``pta.g6``.  Pass
    ``xp=autograd.numpy`` to differentiate the result.

    The phase term uses the wrapped principal angle from ``arctan2(imag, real)``
    of the normalized complex ratio, squared and scaled by the 60 mrad limit.
    Unlike ``2 * (1 - cos(phase))``, it keeps a nonzero slope near +/-pi, so a
    sign-flipped entry is pushed away from the branch point instead of stalling
    there.  A small floor keeps the amplitude logarithm finite at a zero ratio.
    """
    xp = np if xp is None else xp
    T = xp.asarray(T, dtype=complex)
    inner = xp.sum(xp.conj(T) * G)
    norm_t2 = xp.sum(xp.abs(T) ** 2)
    scale = inner / (norm_t2 + 1e-30)
    ratio = G / (scale * T + 1e-30)
    real_ratio = xp.real(ratio)
    imag_ratio = xp.imag(ratio)
    abs_ratio = xp.sqrt(real_ratio ** 2 + imag_ratio ** 2 + 1e-24)
    phase = xp.arctan2(imag_ratio, real_ratio)
    phase_err2 = (phase / G6_PHASE_LIMIT_RAD) ** 2
    log_amp = xp.log(abs_ratio + 1e-6)
    err2 = phase_err2 + (log_amp / G6_AMPLITUDE_LIMIT_NP) ** 2
    base = _G6_EPS ** (1.0 / (2.0 * G6_POWER))
    # L_(2*G6_POWER) norm of the normalized entry error.  The small floor
    # keeps the derivative finite at an exact fit; subtracting ``base`` makes
    # the penalty zero there.
    return (xp.mean(err2 ** G6_POWER) + _G6_EPS) ** (1.0 / (2.0 * G6_POWER)) - base
