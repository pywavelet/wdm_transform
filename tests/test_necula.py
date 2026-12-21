"""Direct finite Wilson projections without package window or FFT-block helpers."""

import numpy as np
import pytest

from wdm_transform import get_backend, transforms
from wdm_transform.windows import gnmf

GRIDS = [(2, 2), (8, 8), (16, 8), (12, 6), (32, 4)]
TOL = 3e-13


def atoms(nt, nf, a):
    """Unit Fourier atoms in packed row order, using global DFT indices."""
    n_total = nt * nf
    ell = np.arange(n_total)
    n = np.arange(nt)[:, None]
    m = np.arange(nf)[None, :]
    # Packed odd-row edge slots represent Nyquist at the preceding time.
    time = np.where(m == 0, n - n % 2, n)[..., None]
    band = np.where(m == 0, nf * (n % 2), m)[..., None]

    def phi(indices):
        wrapped = (indices + n_total // 2) % n_total - n_total // 2
        u = (2 * np.abs(wrapped) / nt - a) / (1 - 2 * a)
        shape = np.cos(np.pi * np.clip(u, 0, 1) / 2)
        return np.where(u >= 1, 0, shape) * np.sqrt(2 / nt)

    c = np.where((time + band) % 2, 1j, 1)
    norm = np.where((band == 0) | (band == nf), 0.5, 1 / np.sqrt(2))
    phase = (-1) ** (time * band) * np.exp(-2j * np.pi * time * ell / nt)
    centre = band * (nt // 2)
    return norm * phase * (c * phi(ell - centre) + c.conj() * phi(ell + centre))


@pytest.mark.parametrize(("nt", "nf"), GRIDS)
@pytest.mark.parametrize("a", [0.12, 0.25, 1 / 3])
def test_dense_orthonormality_and_atom_api(nt, nf, a):
    size = nt * nf
    g = atoms(nt, nf, a)
    basis = g.reshape(size, size)
    np.testing.assert_allclose(basis @ basis.conj().T, np.eye(size), atol=TOL)
    np.testing.assert_allclose(basis.conj().T @ basis, np.eye(size), atol=TOL)
    dt = 1.1
    freqs = np.fft.fftfreq(size, dt)
    for n in range(nt):
        for m in range(nf + 1):
            actual = gnmf(get_backend("numpy"), n, m, freqs, dt * nf, nf, a, 1)
            if m in (0, nf) and n % 2:
                np.testing.assert_array_equal(actual, 0)
            else:
                expected = g[n + 1, 0] if m == nf else g[n, m]
                np.testing.assert_allclose(actual, expected, atol=TOL)


@pytest.mark.parametrize(("nt", "nf"), GRIDS)
@pytest.mark.parametrize("a", [0.12, 0.25, 1 / 3])
def test_direct_projection_and_synthesis(nt, nf, a, backend_name):
    size = nt * nf
    g = atoms(nt, nf, a)
    opts = dict(dt=1.1, a=a, d=1, backend=backend_name)
    rng = np.random.default_rng(731 * size)
    k = np.arange(size)
    # Include both signs of the phase and both edge-adjacent channels.
    phase = 2 * np.pi * (nt / 2 + 0.35) * k / size
    x = np.stack(
        [
            np.ones(size),
            (-1.0) ** k,
            np.sin(phase - 0.7),
            np.sin(phase + 0.7),
            rng.normal(size=size),
            np.fft.ifft(g[1, 1], norm="ortho").real,
            np.fft.ifft(g[-1, -1], norm="ortho").real,
        ]
    )
    spectrum = np.fft.fft(x)
    expected = np.einsum("bl,nml->bnm", spectrum / np.sqrt(size), g.conj())
    np.testing.assert_allclose(expected.imag, 0, atol=TOL)
    coeffs = transforms.from_time_to_wdm(x, nt=nt, nf=nf, **opts)
    assert coeffs.shape == (len(x), nt, nf)
    assert coeffs.dtype == np.float64
    np.testing.assert_allclose(coeffs, expected.real, atol=TOL, rtol=0)
    np.testing.assert_allclose(
        transforms.from_freq_to_wdm(spectrum, nt=nt, nf=nf, **opts),
        expected.real,
        atol=TOL,
        rtol=0,
    )
    np.testing.assert_allclose(
        np.sum(np.asarray(coeffs) ** 2, axis=(1, 2)), np.sum(x**2, axis=1), atol=TOL
    )
    np.testing.assert_allclose(transforms.from_wdm_to_time(coeffs, **opts), x, atol=TOL)
    # Independent synthesis input, unrelated to any forward calculation.
    w = rng.normal(size=(3, nt, nf))
    ref = np.einsum("bnm,nml->bl", w, g)
    np.testing.assert_allclose(
        transforms.from_wdm_to_freq(w, **opts) / np.sqrt(size),
        ref,
        atol=TOL,
        rtol=0,
    )
    np.testing.assert_allclose(
        transforms.from_wdm_to_time(w, **opts),
        np.fft.ifft(ref, norm="ortho").real,
        atol=TOL,
        rtol=0,
    )


@pytest.mark.parametrize("a", [np.float16(0.1), np.float32(0.1)])
def test_low_precision_rolloff_preserves_orthonormality(a, backend_name):
    x = np.random.default_rng(0).normal(size=128)
    kw = dict(dt=1.0, a=a, d=1, backend=backend_name)
    w = transforms.from_time_to_wdm(x, nt=16, nf=8, **kw)
    g = atoms(16, 8, float(a))
    expected = g.conj() @ np.fft.fft(x, norm="ortho")
    np.testing.assert_allclose(w[0], expected, atol=TOL, rtol=0)
    np.testing.assert_allclose(np.linalg.norm(w), np.linalg.norm(x), atol=TOL, rtol=0)
    np.testing.assert_allclose(
        transforms.from_wdm_to_time(w, **kw)[0], x, atol=TOL, rtol=0
    )


@pytest.mark.parametrize("start,stop", [(0, 3), (30, 33), (0, 33), (32, 33)])
def test_compact_edges(start, stop, backend_name):
    opts = dict(
        nfreqs_fourier=33,
        ntimes_wdm=8,
        nfreqs_wdm=8,
        df=1 / 64,
        backend=backend_name,
    )
    y = np.fft.rfft(np.random.default_rng(71).normal(size=64))
    y[:start] = y[stop:] = 0
    w, m = transforms.from_freq_to_wdm_subband(y[start:stop], kmin=start, **opts)
    z, k = transforms.from_wdm_to_freq_subband(w, mmin=m, **opts)
    np.testing.assert_allclose(z, y[k : k + len(z)], atol=TOL)
    invalid = np.array(w, copy=True)
    edge = 0 if m == 0 else -1
    np.testing.assert_array_equal(invalid[1::2, edge], 0)
    invalid[1, edge] = 1
    with pytest.raises(ValueError, match="Odd Meyer edge"):
        transforms.from_wdm_to_freq_subband(invalid, mmin=m, **opts)


def test_jax_adjoint_gradients_and_vmap():
    jax = pytest.importorskip("jax")
    opts = dict(dt=1.1, a=0.25, d=1, backend=get_backend("jax"))
    rng = np.random.default_rng(129)
    x = rng.normal(size=72)
    w = rng.normal(size=(12, 6))
    g = atoms(12, 6, 0.25)
    basis = np.fft.ifft(g, norm="ortho").real

    def forward(data):
        return transforms.from_time_to_wdm(data, nt=12, nf=6, **opts)[0]

    def inverse(coeffs):
        return transforms.from_wdm_to_time(coeffs, **opts)[0]

    dx = jax.jit(jax.grad(lambda v: (forward(v) * w).sum()))(x)
    dw = jax.jit(jax.grad(lambda v: (inverse(v) * x).sum()))(w)
    np.testing.assert_allclose(dx, np.einsum("nm,nmk->k", w, basis), atol=TOL)
    np.testing.assert_allclose(dw, basis @ x, atol=TOL)
    batch = np.stack((x, -x))
    mapped = jax.jit(jax.vmap(forward))(batch)
    np.testing.assert_allclose(mapped, np.einsum("bk,nmk->bnm", batch, basis), atol=TOL)
    np.testing.assert_allclose(jax.vmap(inverse)(mapped), batch, atol=TOL)


@pytest.mark.parametrize("bad", [0, -2, 3, 4.0, True])
def test_bad_dimension(bad, backend_name):
    for nt, nf in [(bad, 4), (4, bad)]:
        with pytest.raises(ValueError, match="nt and nf must both be even"):
            transforms.from_time_to_wdm(
                np.ones(16), nt=nt, nf=nf, dt=1, a=0.25, d=1, backend=backend_name
            )
