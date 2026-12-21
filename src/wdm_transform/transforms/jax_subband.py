"""Trace vectorised compact FFTs, keeping span arithmetic on the host."""

from functools import partial

from jax import jit

from . import xp_subband

_forward = jit(
    xp_subband._forward_values,
    static_argnames=("nf", "mmin", "width", "pad", "backend"),
)
forward_wdm_subband = partial(xp_subband.forward_wdm_subband, kernel=_forward)
# Preserve eager edge validation. Enclosing jax.jit calls trace this path too.
inverse_wdm_subband = xp_subband.inverse_wdm_subband
