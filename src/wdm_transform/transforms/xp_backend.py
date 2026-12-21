"""Orthonormal Meyer analysis and synthesis for NumPy, CuPy and JAX.

The kernels use a unitary DFT internally. The public Fourier arrays retain
the ordinary (unnormalised forward) FFT convention. With N = nt * nf,
the real coefficients preserve time-domain energy. Equivalently the unit
Fourier atoms are sqrt(2/nt) times the unit-height-window atoms and the
coefficients are the projections of FFT(x)/sqrt(N) onto those atoms.

Packed shape is (batch, nt, nf). Column 0 holds DC at rows 2*k and
Nyquist at rows 2*k+1, both at physical time 2*k. Columns 1 through nf-1
are the corresponding interior channels. Physical edge rows 2*k+1 vanish.
"""

from __future__ import annotations

from math import sqrt
from typing import Any

from ..backends import Backend
from ..windows import (
    cnm,
    phi_window,
    validate_transform_shape,
    validate_window_params,
)


def _edge_analysis(samples: Any, window: Any, backend: Backend) -> Any:
    """Analyse either edge, sampled outwards from its centre.

    For n = 2*k, exp(2πi n l/nt) has period nt/2 in l. Add the reflected
    half by taking twice the real part, counting the centre just once.
    """
    half = window.shape[0] // 2
    weighted = samples * window[:half]
    values = backend.fft.ifft(weighted, axis=-1).real
    return (2 * half) * values - weighted[..., :1].real


def _interior_analysis(
    spectrum: Any, first_m: int, window: Any, backend: Backend
) -> Any:
    """Analyse consecutive channels from their contiguous Fourier support."""
    xp = backend.xp
    nt = window.shape[0]
    half = nt // 2
    # Adjacent bands overlap by exactly a half-block. Put the centre at
    # index zero. The shift exp(iπmn) cancels the atom's (-1)^(mn).
    chunks = spectrum.reshape(*spectrum.shape[:-1], -1, half)
    blocks = xp.concatenate((chunks[..., 1:, :], chunks[..., :-1, :]), axis=-1)
    values = backend.fft.ifft(blocks * window, axis=-1)
    m = xp.arange(first_m, first_m + values.shape[-2])[:, None]
    even = (m + xp.arange(nt)) % 2 == 0
    # Re(conj(C) * z) selects Re(z) or Im(z).
    return (nt * sqrt(2)) * xp.where(even, values.real, values.imag)


def _interior_synthesis(
    coeffs: Any, first_m: int, window: Any, backend: Backend
) -> Any:
    """Synthesize centred positive-frequency lobes for adjacent channels."""
    xp = backend.xp
    n = xp.arange(window.shape[0])
    m = xp.arange(first_m, first_m + coeffs.shape[-2])[:, None]
    values = backend.fft.fft(coeffs * cnm(backend, n, m), axis=-1)
    return values * (window / sqrt(2))


def _analyse(spectrum: Any, nt: int, nf: int, window: Any, backend: Backend) -> Any:
    """Project one-sided unitary spectra, vectorising over batch and channels."""
    xp = backend.xp
    half = nt // 2
    dc = _edge_analysis(spectrum[:, :half], window, backend)
    nyq = _edge_analysis(spectrum[:, : -half - 1 : -1].conj(), window, backend)
    edges = xp.stack((dc, nyq), axis=-1).reshape(spectrum.shape[0], 1, nt)
    mid = _interior_analysis(spectrum[:, :-1], 1, window, backend)
    return xp.concatenate((edges, mid), axis=1).swapaxes(1, 2)


def _synthesise(coeffs: Any, a: float, d: float, dt: float, backend: Backend) -> Any:
    """Reconstruct one-sided unitary spectra from packed coefficient batches."""
    xp = backend.xp
    w = backend.asarray(coeffs)
    if w.ndim not in (2, 3):
        raise ValueError("WDM coefficients must be a two- or three-dimensional array.")
    if xp.iscomplexobj(w):
        raise ValueError("Meyer coefficients must be real.")
    if w.ndim == 2:
        w = w[None, ...]
    nt, nf = w.shape[-2:]
    if nf % 2:
        raise ValueError(
            "Expected packed Meyer coefficients with even width nf. "
            "Convert legacy arrays or pack a structural-zero grid first."
        )
    validate_transform_shape(nt, nf)
    validate_window_params(a, d)
    w = w.astype(xp.float64, copy=False)
    window = phi_window(backend, nt, nf, dt, a, d)
    half = nt // 2
    mid = _interior_synthesis(w[:, :, 1:].swapaxes(1, 2), 1, window, backend)
    # Edge atoms use the full window, without the interior 1/sqrt(2).
    edges = backend.fft.fft(w[:, :, 0].reshape(-1, half, 2), axis=1)
    dc = edges[:, :, 0] * window[:half]
    nyq = edges[:, :, 1] * window[half:]
    # Every half-block receives the upper lobe of one channel and the
    # lower lobe of the next. Nyquist itself is a separate real endpoint.
    upper = xp.concatenate((dc[:, None, :], mid[..., :half]), axis=1)
    lower = xp.concatenate((mid[..., half:], nyq[:, None, :]), axis=1)
    positive = (upper + lower).reshape(w.shape[0], nt * nf // 2)
    return xp.concatenate((positive, edges[:, :1, 1] * window[0]), axis=1)


def _inputs(data: Any, nt: int, nf: int, backend: Backend, domain: str) -> Any:
    validate_transform_shape(nt, nf)
    samples = backend.asarray(data)
    if samples.ndim not in (1, 2):
        raise ValueError(f"Input {domain}-domain data must be one- or two-dimensional.")
    if samples.shape[-1] != nt * nf:
        raise ValueError(
            f"Input length {samples.shape[-1]} must equal nt*nf={nt * nf}."
        )
    return samples[None, :] if samples.ndim == 1 else samples


def from_time_to_wdm(
    data: Any, *, nt: int, nf: int, a: float, d: float, dt: float, backend: Backend
) -> Any:
    """Analyse real samples, returning packed (batch, nt, nf) coefficients."""
    samples = _inputs(data, nt, nf, backend, "time")
    validate_window_params(a, d)
    if backend.xp.iscomplexobj(samples):
        raise ValueError("Meyer time-domain samples must be real.")
    spectrum = backend.fft.rfft(
        samples.astype(backend.xp.float64, copy=False), axis=-1, norm="ortho"
    )
    window = phi_window(backend, nt, nf, dt, a, d)
    return _analyse(spectrum, nt, nf, window, backend)


def from_freq_to_wdm(
    data: Any, *, nt: int, nf: int, a: float, d: float, dt: float, backend: Backend
) -> Any:
    """Analyse a full FFT, projecting to the spectrum of its real inverse."""
    samples = _inputs(data, nt, nf, backend, "frequency")
    validate_window_params(a, d)
    samples = samples.astype(backend.xp.complex128, copy=False)
    size = nt * nf // 2
    dc = samples[:, :1].real
    positive = 0.5 * (samples[:, 1 : size + 1] + samples[:, : size - 1 : -1].conj())
    spectrum = backend.xp.concatenate((dc, positive), axis=1) / sqrt(nt * nf)
    window = phi_window(backend, nt, nf, dt, a, d)
    return _analyse(spectrum, nt, nf, window, backend)


def from_wdm_to_time(
    coeffs: Any, *, a: float, d: float, dt: float, backend: Backend
) -> Any:
    """Synthesize real samples from packed Meyer coefficients."""
    spectrum = _synthesise(coeffs, a, d, dt, backend)
    return backend.fft.irfft(spectrum, axis=-1, norm="ortho")


def from_wdm_to_freq(
    coeffs: Any, *, a: float, d: float, dt: float, backend: Backend
) -> Any:
    """Return the ordinary unnormalised, Hermitian FFT of the synthesis."""
    spectrum = _synthesise(coeffs, a, d, dt, backend)
    positive = spectrum * sqrt(2 * (spectrum.shape[-1] - 1))
    return backend.xp.concatenate((positive, positive[:, -2:0:-1].conj()), axis=1)
