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
