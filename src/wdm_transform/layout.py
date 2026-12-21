"""Lossless layout conversions for the critically sampled Meyer transform."""

from __future__ import annotations

from typing import Any

import numpy as np

from .backends import Backend, get_backend
from .windows import validate_transform_shape


def _array(data: Any, backend: str | Backend | None, grid: bool):
    if backend is None:
        # Do not transfer JAX tracers or device arrays to the host.
        library = type(data).__module__.split(".")[0]
        backend = {"jaxlib": "jax", "jax": "jax", "cupy": "cupy"}.get(library)
    resolved = get_backend(backend)
    values = resolved.asarray(data)
    if values.ndim not in (2, 3) or values.dtype.kind not in "fiub":
        raise ValueError("Expected a real (nt, columns) array with optional batch.")
    nt, width = values.shape[-2:]
    validate_transform_shape(nt, width - int(grid))
    return values, resolved.xp


def unpack_wdm(packed: Any, *, backend: str | Backend | None = None) -> Any:
    """Expand (..., nt, nf) to (..., nt, nf+1), zeroing odd edge rows."""
    p, xp = _array(packed, backend, False)
    pairs = p[..., 0].reshape(*p.shape[:-2], -1, 2)
    edges = xp.stack((pairs, xp.zeros_like(pairs)), axis=-2).reshape(*p.shape[:-1], 2)
    return xp.concatenate((edges[..., :1], p[..., 1:], edges[..., 1:]), axis=-1)


def pack_wdm(grid: Any, *, backend: str | Backend | None = None) -> Any:
    """Pack a structural-zero grid. Column zero is DC(0), Nyq(0), DC(2), ...

    Odd edge rows must vanish. Invalid edges raise eagerly. During JAX tracing
    invalid floating-point grids produce NaNs, so validate external data before
    tracing. Do not use this function to convert duplicated pre-revision edges.
    """
    g, xp = _array(grid, backend, True)
    valid = xp.all(g[..., 1::2, 0] == 0) & xp.all(g[..., 1::2, -1] == 0)
    edges = xp.stack((g[..., ::2, 0], g[..., ::2, -1]), axis=-1)
    packed = xp.concatenate((edges.reshape(*g.shape[:-1], 1), g[..., 1:-1]), axis=-1)
    if xp.__name__ == "jax.numpy":
        from jax.core import Tracer

        if isinstance(valid, Tracer):
            if g.dtype.kind != "f":
                raise TypeError("Traced grids must be floating point.")
            return xp.where(valid, packed, xp.nan)
    if not bool(valid):
        raise ValueError("Odd edge rows must be zero. For v0.6 use convert_legacy_wdm.")
    return packed


def convert_legacy_wdm(coeffs: Any) -> np.ndarray:
    """Migrate full v0.6 Meyer arrays to packed unit coefficients offline.

    Input must have duplicated half-norm edges. Recompute from the original
    samples if the copies were edited independently. Never use for Gaussian
    coefficients, subbands or arrays produced by unpack_wdm.
    """
    old, _ = _array(coeffs, "numpy", True)
    nt, width = old.shape[-2:]
    nf = width - 1
    half = nt // 2
    edges = old[..., [0, -1]]
    # A fixed absolute tolerance would accept arbitrary strain-scale data.
    # Bound roundoff relative to each series and edge, including near its zeros.
    scale = np.max(np.abs(edges), axis=-2, keepdims=True)
    if not np.allclose(
        edges[..., :half, :], edges[..., half:, :], rtol=0, atol=1e-9 * scale
    ):
        raise ValueError("Expected duplicate v0.6 Meyer edge rows.")
    out = np.array(old[..., :-1], dtype=float, copy=True)
    out[..., 1::2, 1::2] *= -1
    out[..., 0] = edges[..., :half, :].reshape(*old.shape[:-1]) * np.sqrt(2.0)
    return out / np.sqrt(nt * nf)
