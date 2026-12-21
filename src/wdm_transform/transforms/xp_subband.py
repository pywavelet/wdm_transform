"""Compact Meyer analysis and synthesis on a one-sided Fourier grid.

Only the touched span is materialised. Indices are physical channel numbers,
so compact results match slices of the unpacked structural-zero grid. A
coefficient block never multiplexes DC and Nyquist in a single column.
"""

from __future__ import annotations

from math import sqrt
from typing import Any

from ..backends import Backend
from ..windows import phi_window, validate_window_params
from ._subband import (
    _require_integer_span,
    dt_from_df,
    fourier_span_from_wdm_span,
    wdm_span_from_fourier_span,
)
from .xp_backend import _edge_analysis, _interior_analysis, _interior_synthesis


def _edge_column(samples: Any, window: Any, backend: Backend) -> Any:
    """Interleave retained edge values with exact zeros at odd physical rows."""
    xp = backend.xp
    values = _edge_analysis(samples, window, backend)
    return xp.stack((values, xp.zeros_like(values)), axis=1).reshape(1, -1)


def _forward_values(
    spectrum: Any,
    window: Any,
    nf: int,
    mmin: int,
    width: int,
    pad: tuple[int, int],
    backend: Backend,
) -> Any:
    xp = backend.xp
    nt = window.shape[0]
    # Complete just the support of the touched channels.
    spectrum = xp.pad(spectrum, pad) / sqrt(nt * nf)
    half = nt // 2
    stop = mmin + width
    bands = []
    if mmin == 0:
        bands.append(_edge_column(spectrum[:half], window, backend))
    first = max(mmin, 1)
    if first < min(stop, nf):
        interior = spectrum[:-1] if stop > nf else spectrum
        bands.append(_interior_analysis(interior, first, window, backend))
    if stop > nf:
        bands.append(_edge_column(spectrum[: -half - 1 : -1].conj(), window, backend))
    return xp.concatenate(bands, axis=0).T


def forward_wdm_subband(
    data: Any,
    *,
    df: float,
    nfreqs_fourier: int,
    kmin: int,
    nfreqs_wdm: int,
    ntimes_wdm: int,
    a: float,
    d: float,
    backend: Backend,
    kernel: Any = _forward_values,
) -> tuple[Any, int]:
    """Analyse ordinary rFFT samples on [kmin, kmin + len(data))."""
    xp = backend.xp
    nt, nf = ntimes_wdm, nfreqs_wdm
    validate_window_params(a, d)
    dt = dt_from_df(df=df, nfreqs_fourier=nfreqs_fourier)
    spectrum = backend.asarray(data, dtype=xp.complex128)
    if spectrum.ndim != 1:
        raise ValueError("Input Fourier sub-band data must be one-dimensional.")

    grid = dict(nfreqs_fourier=nfreqs_fourier, nfreqs_wdm=nf, ntimes_wdm=nt)
    _require_integer_span(**grid, kmin=kmin)
    mmin, width = wdm_span_from_fourier_span(
        **grid, kmin=kmin, lendata=spectrum.shape[0]
    )
    start, length = fourier_span_from_wdm_span(**grid, mmin=mmin, nf_sub_wdm=width)
    window = phi_window(backend, nt, nf, dt, a, d)
    pad = (kmin - start, start + length - kmin - spectrum.shape[0])
    return kernel(spectrum, window, nf, mmin, width, pad, backend), mmin


def _edge_fft(column: Any, backend: Backend) -> Any:
    """Reject unused edge cells instead of silently discarding old data."""
    xp = backend.xp
    valid = xp.all(column[1::2] == 0)
    if backend.name == "jax":
        from jax.core import Tracer

        if isinstance(valid, Tracer):
            return backend.fft.fft(xp.where(valid, column[::2], xp.nan))
    if not bool(valid):
        raise ValueError("Odd Meyer edge rows must be zero.")
    return backend.fft.fft(column[::2])


def inverse_wdm_subband(
    coeffs: Any,
    *,
    df: float,
    nfreqs_fourier: int,
    mmin: int,
    nfreqs_wdm: int,
    ntimes_wdm: int,
    a: float,
    d: float,
    backend: Backend,
) -> tuple[Any, int]:
    """Reconstruct the ordinary rFFT span touched by physical channels."""
    xp = backend.xp
    nt, nf = ntimes_wdm, nfreqs_wdm
    validate_window_params(a, d)
    dt = dt_from_df(df=df, nfreqs_fourier=nfreqs_fourier)
    w = backend.asarray(coeffs)
    if w.ndim != 2 or xp.iscomplexobj(w):
        raise ValueError("WDM sub-band coefficients must be a real 2-D array.")
    if w.shape[0] != nt:
        raise ValueError(f"WDM sub-band coeffs must have ntimes_wdm={nt} rows.")
    w = w.astype(xp.float64, copy=False)
    grid = dict(nfreqs_fourier=nfreqs_fourier, nfreqs_wdm=nf, ntimes_wdm=nt)
    _require_integer_span(**grid, mmin=mmin)
    kmin, _ = fourier_span_from_wdm_span(**grid, mmin=mmin, nf_sub_wdm=w.shape[1])

    window = phi_window(backend, nt, nf, dt, a, d)
    half = nt // 2
    first = max(mmin, 1)
    stop = mmin + w.shape[1]
    # The first upper lobe and last lower lobe belong to the edges, or
    # are zero when those channels are outside the requested sub-band.
    dc = xp.zeros(half, dtype=xp.complex128)
    nyq = xp.zeros_like(dc)
    endpoint = dc[:0]
    if mmin == 0:
        dc = _edge_fft(w[:, 0], backend) * window[:half]
    if stop > nf:
        edge = _edge_fft(w[:, -1], backend)
        nyq = edge * window[half:]
        endpoint = edge[:1] * window[0]

    if first < min(stop, nf):
        interior = w[:, first - mmin : min(stop, nf) - mmin]
        mid = _interior_synthesis(interior.T, first, window, backend)
        upper = xp.concatenate((dc, mid[:, :half].reshape(-1)))
        lower = xp.concatenate((mid[:, half:].reshape(-1), nyq))
        span = upper + lower
    else:
        span = dc + nyq
    return xp.concatenate((span, endpoint)) * sqrt(nt * nf), kmin
