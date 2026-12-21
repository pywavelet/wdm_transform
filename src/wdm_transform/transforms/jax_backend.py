"""JIT-compile the shared vectorised Meyer FFTs on JAX arrays.

Shapes and the choice of Meyer window are static. Batches, data and
coefficients remain traced and differentiable in both directions.
"""

from jax import jit

from . import xp_backend

_FORWARD = ("nt", "nf", "a", "d", "backend")
_INVERSE = ("a", "d", "backend")

from_time_to_wdm = jit(xp_backend.from_time_to_wdm, static_argnames=_FORWARD)
from_freq_to_wdm = jit(xp_backend.from_freq_to_wdm, static_argnames=_FORWARD)
from_wdm_to_time = jit(xp_backend.from_wdm_to_time, static_argnames=_INVERSE)
from_wdm_to_freq = jit(xp_backend.from_wdm_to_freq, static_argnames=_INVERSE)
