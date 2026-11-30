"""The bit-level arithmetic units (devices 5-7) driven from JAX through the plugin.

Every call uses check=True, so a hardware result that differs from JAX on the CPU
raises. Integer results must match exactly, including int32 wraparound.
"""
import jax
import jax.numpy as jnp
import numpy as np
from offload import offload

# rtol=atol=0: the units are expected to be bit-exact for int32 and to round like
# the CPU for f32/f16.
@offload(kind='ripple_adder', program='add', check=True, rtol=0, atol=0)
def add(x, y): return x + y

@offload(kind='ripple_subtractor', program='subtract', check=True, rtol=0, atol=0)
def subtract(x, y): return x - y

@offload(kind='array_multiplier', program='multiply', check=True, rtol=0, atol=0)
def multiply(x, y): return x * y

UNITS = (('add', add), ('subtract', subtract), ('multiply', multiply))

edges = jnp.array([0, 1, -1, 7, 65535, 2**31 - 1, -(2**31)], dtype=jnp.int32)
a = jnp.repeat(edges, edges.size)
b = jnp.tile(edges, edges.size)
for label, unit in UNITS:
    got = unit(a, b)
    assert got.dtype == jnp.int32, (label, got.dtype)
    print(f"{label} int32, {a.size} edge-case pairs (wraps on overflow): ok")

big = jnp.int32(2**31 - 1)
print(f"add(INT32_MAX, 1) = {add(big, jnp.int32(1))}")
print(f"multiply(65536, 65536) = {multiply(jnp.int32(65536), jnp.int32(65536))}")

for dtype in (jnp.float32, jnp.float16):
    x = jnp.linspace(-2, 2, 5, dtype=dtype)
    y = jnp.asarray(0.75, dtype=dtype)
    for label, unit in UNITS:
        got = unit(x, y)
        assert got.dtype == dtype, (label, got.dtype)
    print(f"{jnp.dtype(dtype).name}, scalar broadcast: ok")

# Broadcasting a column against a row, as in AlphaFold's relative-position feature.
idx = jnp.arange(5, dtype=jnp.int32)
print(f"subtract(idx[:, None], idx[None, :]):\n{subtract(idx[:, None], idx[None, :])}")

# The same units inside JAX transformations: each line is one or more device calls.
X = jnp.arange(12, dtype=jnp.int32).reshape(3, 4)
Y = jnp.full((3, 4), -5, dtype=jnp.int32)
np.testing.assert_array_equal(jax.vmap(add)(X, Y), X + Y)
np.testing.assert_array_equal(jax.jit(lambda p, q: multiply(add(p, q), subtract(p, q)))(X, Y),
                              (X + Y) * (X - Y))
np.testing.assert_array_equal(jax.lax.map(lambda r: add(r, r), X), X * 2)
print("vmap / jit (chained units) / lax.map: ok")
