import numpy as np
import pytest

from wdm_transform import convert_legacy_wdm, pack_wdm, unpack_wdm


@pytest.mark.parametrize("shape", [(8, 8), (2, 12, 6), (3, 32, 4), (2, 2)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_grid_is_lossless(shape, dtype):
    p = np.arange(np.prod(shape), dtype=dtype).reshape(shape)
    g = unpack_wdm(p)
    assert g.shape == (*shape[:-1], shape[-1] + 1)
    assert g.dtype == dtype == pack_wdm(g).dtype
    np.testing.assert_array_equal(g[..., 1:-1], p[..., 1:])
    for col, start in [(0, 0), (-1, 1)]:
        np.testing.assert_array_equal(g[..., ::2, col], p[..., start::2, 0])
        assert not g[..., 1::2, col].any()
    np.testing.assert_array_equal(pack_wdm(g), p)
    g[..., 1, -1] = 1
    with pytest.raises(ValueError, match="Odd edge"):
        pack_wdm(g)
    with pytest.raises(ValueError, match="duplicate"):
        convert_legacy_wdm(g)


def test_jax_grid():
    jax = pytest.importorskip("jax")
    x = jax.numpy.arange(64, dtype="float32").reshape(8, 8)
    f = jax.jit(lambda p: pack_wdm(unpack_wdm(p)))
    np.testing.assert_array_equal(f(x), x)
    np.testing.assert_array_equal(jax.grad(lambda p: f(p).sum())(x), np.ones_like(x))
    bad = unpack_wdm(x).at[1, 0].set(3)
    assert np.isnan(jax.jit(pack_wdm)(bad)).all()
    with pytest.raises(ValueError, match="Odd edge"):
        pack_wdm(bad)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_public_layout(backend):
    if backend == "jax":
        pytest.importorskip("jax")
    from wdm_transform import (
        TimeSeries,
        transforms,
        wdm_inner_product,
        wdm_noise_variance,
    )

    x = np.random.default_rng(487).normal(size=(2, 128))
    kw = dict(a=0.2, d=1, backend=backend, dt=0.25)
    w = TimeSeries(x, dt=0.25, backend=backend).to_wdm(nt=16, a=0.2)
    for fn, data in [
        (transforms.from_time_to_wdm, x),
        (transforms.from_freq_to_wdm, np.fft.fft(x)),
    ]:
        g = fn(data, nt=16, nf=8, layout="grid", **kw)
        np.testing.assert_allclose(g, w.grid, atol=2e-14)
        np.testing.assert_allclose(g[:, ::2, 0], w.dc_channel, atol=2e-14)
        np.testing.assert_allclose(g[:, ::2, -1], w.nyquist_channel, atol=2e-14)
        np.testing.assert_allclose(
            transforms.from_wdm_to_time(g, layout="grid", **kw), x, atol=2e-14
        )
        np.testing.assert_allclose(
            transforms.from_wdm_to_freq(g, layout="grid", **kw),
            np.fft.fft(x),
            atol=5e-14,
        )
        with pytest.raises(ValueError, match="packed"):
            transforms.from_wdm_to_time(g, **kw)
    for layout, a in [("grid", w.grid), ("packed", w.coeffs)]:
        var = wdm_noise_variance(np.ones(9), nt=16, nf=8, dt=0.25, layout=layout)
        assert np.isfinite(var).sum() == 112
        np.testing.assert_allclose(
            wdm_inner_product(a, a, var), np.sum(np.asarray(w.coeffs[..., 1:]) ** 2) / 2
        )


def test_migration_rejects_mismatched_strain_scale_edges():
    old = np.zeros((2, 8, 9))
    old[0, :, 0] = 1
    old[1, :, -1] = 1e-23
    convert_legacy_wdm(old)
    old[1, 0, -1] = 0
    with pytest.raises(ValueError, match="duplicate"):
        convert_legacy_wdm(old)


def test_jax_pixel_variance_and_mask_gradients():
    jax = pytest.importorskip("jax")
    from wdm_transform import get_backend, wdm_inner_product, wdm_noise_variance

    xp = get_backend("jax").xp

    def quadratic(x, psd):
        var = wdm_noise_variance(psd, nt=8, nf=8, dt=0.5)
        return wdm_inner_product(x, x, var)

    x = xp.arange(64.0).reshape(8, 8)
    dx, ds = jax.jit(jax.grad(quadratic, argnums=(0, 1)))(x, xp.ones(9))
    np.testing.assert_array_equal(dx[:, 0], 0)
    np.testing.assert_array_equal(dx[:, 1:], 2 * x[:, 1:])
    np.testing.assert_array_equal(ds[1:-1], -xp.sum(x[:, 1:] ** 2, axis=0))
    np.testing.assert_array_equal(ds[::8], 0)
