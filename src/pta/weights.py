"""Signed weight matrices for the tensor core.

Target sources:

* :func:`target_matrices` - the golden build uses the same real orthogonal matrix on
  every comb line when ``cfg.target_mode == "shared_hadamard"`` (Sylvester H4/2 for
  N=4, following the 2x2 Hadamard precedent). ``target_mode == "random"`` keeps the
  old seed-driven independent matrices.
* :func:`shared_target_matrix` - one column-balanced real orthogonal matrix for N.
* :func:`tile_weights` - a real trained layer, quantized and split into ``K`` ``N x N``
  hardware tiles, each spectrally normalized so the passive core can realize it
  (``||W_tile||_2 <= 1``). The per-tile scale is applied digitally after the ADC.
"""

from __future__ import annotations

import numpy as np

from .config import AcceleratorConfig


def spectral_norm(matrix: np.ndarray) -> float:
    return float(np.linalg.norm(matrix, ord=2))


def shared_target_matrix(n: int) -> np.ndarray:
    """Return one column-balanced real orthogonal target matrix for all lines.

    For power-of-two N this is a normalized Sylvester Hadamard matrix: N=4 gives
    exactly ``0.5 * [[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]]``, with every
    column norm 1 and every target entry amplitude 0.5 before alpha/loss scaling.
    Other N use the normalized real Hartley orthogonal matrix, which also has equal
    column norms and unit spectral norm.
    """
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError("target matrix size must be a positive integer")
    if n & (n - 1) == 0:
        matrix = np.array([[1.0]], dtype=float)
        while matrix.shape[0] < n:
            matrix = np.block([[matrix, matrix], [matrix, -matrix]])
        return matrix / np.sqrt(n)
    index = np.arange(n, dtype=float)
    angle = 2.0 * np.pi * index[:, None] * index[None, :] / n
    return (np.cos(angle) + np.sin(angle)) / np.sqrt(n)


def target_matrices(cfg: AcceleratorConfig) -> np.ndarray:
    """Return ``K`` signed target matrices of shape ``(K, N, N)`` with unit spectral norm."""
    if cfg.target_mode == "shared_hadamard":
        base = shared_target_matrix(cfg.N)
        return np.broadcast_to(base, (cfg.K, cfg.N, cfg.N)).copy()
    if cfg.target_mode != "random":
        raise ValueError(f"unknown target_mode {cfg.target_mode!r}")
    rng = np.random.default_rng(cfg.seed)
    matrices = rng.uniform(-1.0, 1.0, size=(cfg.K, cfg.N, cfg.N))
    norms = np.linalg.norm(matrices, ord=2, axis=(1, 2), keepdims=True)
    return matrices / norms


def weights_match_target(weights: np.ndarray, cfg: AcceleratorConfig,
                         atol: float = 1e-12) -> bool:
    """True when ``weights`` equals the target matrices selected by ``cfg``."""
    weights = np.asarray(weights, dtype=float)
    try:
        expected = target_matrices(cfg)
    except ValueError:
        return False
    return (weights.shape == expected.shape
            and bool(np.allclose(weights, expected, rtol=0.0, atol=atol)))


def quantize(matrix: np.ndarray, bits: int = 8) -> tuple[np.ndarray, float]:
    """Symmetric uniform quantization; returns the quantized matrix and its de-scaling factor."""
    if bits < 2:
        raise ValueError("bits must be >= 2")
    q_max = float(2 ** (bits - 1) - 1)
    peak = float(np.max(np.abs(matrix)))
    if peak <= 0.0:
        return np.zeros_like(matrix), 1.0
    return np.round(matrix / peak * q_max) / q_max, peak


def tile_weights(
    weights: np.ndarray, cfg: AcceleratorConfig, bits: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    """Split a trained layer into ``K`` passive ``N x N`` tiles.

    Args:
        weights: real matrix of shape ``(out_dim, in_dim)``.
        cfg: hardware configuration supplying ``N`` and ``K``.
        bits: weight quantization width.

    Returns:
        ``(tiles, scales)`` with ``tiles`` of shape ``(K, N, N)`` and ``scales`` of shape
        ``(K,)``. Multiply the measured photocurrents by ``scales`` after the ADC to
        recover the unnormalized layer output.
    """
    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 2:
        raise ValueError("weights must be a 2D matrix")
    n, k = cfg.N, cfg.K

    quantized, peak = quantize(weights, bits)
    pad_rows = (-quantized.shape[0]) % n
    pad_cols = (-quantized.shape[1]) % n
    padded = np.pad(quantized, ((0, pad_rows), (0, pad_cols)), mode="constant")
    n_tiles = (padded.shape[0] // n) * (padded.shape[1] // n)
    if n_tiles < k:
        raise ValueError(
            f"layer of shape {weights.shape} yields {n_tiles} tiles of {n}x{n}, "
            f"fewer than K={k} comb lines"
        )

    tiles = np.zeros((k, n, n), dtype=float)
    scales = np.zeros(k, dtype=float)
    index = 0
    for row in range(padded.shape[0] // n):
        for col in range(padded.shape[1] // n):
            if index >= k:
                break
            block = padded[row * n : (row + 1) * n, col * n : (col + 1) * n]
            sigma = max(spectral_norm(block), 1e-12)
            tiles[index] = block / sigma
            scales[index] = sigma * peak
            index += 1

    return tiles, scales


def scale_inputs(inputs: np.ndarray, peak: float | None = None) -> tuple[np.ndarray, float]:
    """Normalize a batch of signed input vectors into ``[-1, 1]`` for the MZM drive."""
    inputs = np.asarray(inputs, dtype=float)
    peak = float(np.max(np.abs(inputs))) if peak is None else float(peak)
    if peak <= 0.0:
        return inputs.copy(), 1.0
    return inputs / peak, peak


def drive_voltages(inputs: np.ndarray, cfg: AcceleratorConfig) -> np.ndarray:
    """Map signed inputs in ``[-1, 1]`` to push-pull drive voltages about the null.

    A push-pull MZM whose null sits at ``V = 0`` imparts ``E_out = sin(pi V / (2 V_pi))``, so
    inverting that relation yields the bipolar drive that encodes the sign in the optical
    phase. Nothing is held under the drive: ``x = 0`` maps to 0 V, not to a bias point.
    """
    normalized = np.clip(np.asarray(inputs, dtype=float), -1.0, 1.0)
    return (2.0 * cfg.v_pi / np.pi) * np.arcsin(normalized)
