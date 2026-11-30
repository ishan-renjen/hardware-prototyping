"""One AlphaFold pair update split across the arithmetic units and the alphafold device.

  * relative positions  residue_index[i] - residue_index[j]   ripple_subtractor (int32)
  * pair mask           seq_mask[i] * seq_mask[j]             array_multiplier  (int32)
  * pair transition     LayerNorm -> Linear -> ReLU -> Linear alphafold         (f32)
  * masking + residual  pair + update * mask                  array_multiplier, ripple_adder

Each offloaded call checks itself against JAX on the CPU, and the whole step is
compared with the same step in plain JAX, eagerly and under jax.jit. Needs only the
gateway and the plugin, not the AlphaFold submodule or weights.
"""
import jax
import jax.numpy as jnp
import numpy as np
from offload import offload

# Full float32 matmuls if the model itself runs on a GPU (see README).
jax.config.update("jax_default_matmul_precision", "float32")

TOL = dict(rtol=1e-5, atol=1e-5)

@offload(kind='ripple_adder', program='add', check=True, **TOL)
def add(x, y): return x + y

@offload(kind='ripple_subtractor', program='subtract', check=True, rtol=0, atol=0)
def subtract(x, y): return x - y

@offload(kind='array_multiplier', program='multiply', check=True, **TOL)
def multiply(x, y): return x * y

def transition(ln_offset, ln_scale, b1, w1, b2, w2, act, mask):
    """AlphaFold's Transition block; operand order as in grpc-server/alphafold_blocks.py."""
    mean = act.mean(-1, keepdims=True)
    var = act.var(-1, keepdims=True)
    x = ln_scale * (act - mean) / jnp.sqrt(var + 1e-5) + ln_offset
    return jax.nn.relu(x @ w1 + b1) @ w2 + b2

transition_on_device = offload(kind='alphafold', program='transition', check=True,
                               rtol=1e-4, atol=1e-4)(transition)

def pair_step(residue_index, seq_mask, pair, weights, ops):
    sub, mul, addf, trans = ops
    offset = sub(residue_index[:, None], residue_index[None, :])
    pair_mask = mul(seq_mask[:, None], seq_mask[None, :]).astype(jnp.float32)
    update = trans(*weights, pair, pair_mask)
    return offset, addf(pair, mul(update, pair_mask[..., None]))

ON_DEVICE = (subtract, multiply, add, transition_on_device)
ON_HOST = (jnp.subtract, jnp.multiply, jnp.add, transition)

n_res, c = 16, 32
keys = jax.random.split(jax.random.key(0), 9)
residue_index = jnp.cumsum(jax.random.randint(keys[0], (n_res,), 1, 3)).astype(jnp.int32)
seq_mask = (jax.random.uniform(keys[1], (n_res,)) > 0.2).astype(jnp.int32)
pair = jax.random.normal(keys[2], (n_res, n_res, c))
weights = (  # sorted by AlphaFold parameter name, as the device expects
    0.1 * jax.random.normal(keys[3], (c,)),                            # input_layer_norm_offset
    1 + 0.1 * jax.random.normal(keys[4], (c,)),                        # input_layer_norm_scale
    0.1 * jax.random.normal(keys[5], (4 * c,)),                        # transition1_bias
    jax.random.normal(keys[6], (c, 4 * c)) / np.sqrt(c),               # transition1_weights
    0.1 * jax.random.normal(keys[7], (c,)),                            # transition2_bias
    jax.random.normal(keys[8], (4 * c, c)) / np.sqrt(4 * c),           # transition2_weights
)

want_offset, want_pair = pair_step(residue_index, seq_mask, pair, weights, ON_HOST)
for mode, step in (('eager', pair_step),
                   ('jit', jax.jit(pair_step, static_argnums=4))):
    offset, new_pair = step(residue_index, seq_mask, pair, weights, ON_DEVICE)
    np.testing.assert_array_equal(offset, want_offset)
    np.testing.assert_allclose(new_pair, want_pair, rtol=1e-4, atol=1e-4)
    diff = float(jnp.max(jnp.abs(new_pair - want_pair)))
    print(f"{mode}: relpos exact, pair update max abs difference from plain JAX {diff:.1e}")
