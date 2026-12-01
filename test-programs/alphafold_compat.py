"""Shims so the unmodified AlphaFold submodule runs on this JAX version."""
import functools

import jax.numpy as jnp

_clip = jnp.clip


@functools.wraps(_clip)
def _clip_accepting_a_min_a_max(arr=None, /, min=None, max=None, *, a_min=None, a_max=None):
    # AlphaFold still passes clip's removed a_min/a_max
    return _clip(arr, min=a_min if min is None else min, max=a_max if max is None else max)


jnp.clip = _clip_accepting_a_min_a_max
