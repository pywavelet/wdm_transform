"""Check WDM cell registration in physical time and frequency coordinates."""

import matplotlib
import numpy as np
import pytest

from wdm_transform import WDM


@pytest.fixture
def plt():
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as pyplot

    return pyplot


def _check_centres(image, wdm):
    left, right, bottom, top = image.get_extent()
    rows, columns = image.get_array().shape
    times = left + (np.arange(columns) + 0.5) * (right - left) / columns
    freqs = bottom + (np.arange(rows) + 0.5) * (top - bottom) / rows
    np.testing.assert_allclose(times, wdm.time_grid, atol=1e-13)
    np.testing.assert_allclose(freqs, wdm.freq_grid, atol=1e-13)


@pytest.mark.parametrize("shape", [(2, 2), (2, 6, 8)])
def test_wdm_plot_registers_all_physical_cells(plt, shape):
    wdm = WDM(np.arange(np.prod(shape)).reshape(shape), dt=0.3)
    fig, axes = wdm.plot(show_colorbar=False)
    try:
        for index, axis in enumerate(axes):
            image = axis.images[0]
            _check_centres(image, wdm)
            np.testing.assert_array_equal(image.get_array(), wdm.grid[index].T)
            np.testing.assert_allclose(axis.get_xlim(), image.get_extent()[:2])
            np.testing.assert_allclose(axis.get_ylim(), image.get_extent()[2:])
    finally:
        plt.close(fig)


@pytest.mark.parametrize("scale", ["linear", "log"])
def test_wdm_zoom_to_one_cell_keeps_registration(plt, scale):
    wdm = WDM(np.arange(64).reshape(8, 8) - 32, dt=1.0)
    # Show only the cell centred at time index 5, frequency index 3.
    band = (2.5 * wdm.delta_f, 3.5 * wdm.delta_f)
    fig, ax = plt.subplots()
    try:
        wdm.plot(
            ax=ax,
            freq_range=band,
            freq_scale=scale,
            absolute=False,
            cmap="coolwarm",
            show_colorbar=False,
            show_gridinfo=False,
        )
        ax.set_xlim(4.5 * wdm.delta_t, 5.5 * wdm.delta_t)
        fig.canvas.draw()
        _check_centres(ax.images[0], wdm)
        np.testing.assert_allclose(ax.get_ylim(), band)
        assert ax.get_yscale() == scale
        assert ax.images[0].get_cmap().name == "coolwarm"
        assert len(fig.axes) == 1
    finally:
        plt.close(fig)


def test_wdm_log_frequency_default_excludes_dc(plt):
    wdm = WDM(np.ones((4, 6)), dt=1.0)
    fig, axes = wdm.plot(freq_scale="log", show_colorbar=False)
    try:
        _check_centres(axes[0].images[0], wdm)
        assert axes[0].get_ylim()[0] == pytest.approx(wdm.delta_f / 2)
    finally:
        plt.close(fig)
