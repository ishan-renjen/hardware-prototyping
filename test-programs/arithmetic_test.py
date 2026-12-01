"""RTL units (devices 5-7) from JAX, checked bit-exact against the CPU."""
import jax
import jax.numpy as jnp
import numpy as np
from offload import offload

# bit-exact int32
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

# broadcast, as in relpos
idx = jnp.arange(5, dtype=jnp.int32)
print(f"subtract(idx[:, None], idx[None, :]):\n{subtract(idx[:, None], idx[None, :])}")

# inside JAX transformations
X = jnp.arange(12, dtype=jnp.int32).reshape(3, 4)
Y = jnp.full((3, 4), -5, dtype=jnp.int32)
np.testing.assert_array_equal(jax.vmap(add)(X, Y), X + Y)
np.testing.assert_array_equal(jax.jit(lambda p, q: multiply(add(p, q), subtract(p, q)))(X, Y),
                              (X + Y) * (X - Y))
np.testing.assert_array_equal(jax.lax.map(lambda r: add(r, r), X), X * 2)
print("vmap / jit (chained units) / lax.map: ok")
