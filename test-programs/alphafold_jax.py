"""JAX versions of the five offloaded AlphaFold blocks, by device program name."""
import jax
import jax.numpy as jnp

jax.config.update("jax_default_matmul_precision", "float32")  # as alphafold_run.py does


def layer_norm(x, scale, offset, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return scale * (x - mean) / jnp.sqrt(var + eps) + offset


def transition(input_layer_norm_offset, input_layer_norm_scale, transition1_bias,
               transition1_weights, transition2_bias, transition2_weights, act, mask):
    x = layer_norm(act, input_layer_norm_scale, input_layer_norm_offset)
    hidden = jax.nn.relu(x @ transition1_weights + transition1_bias)
    return hidden @ transition2_weights + transition2_bias


def _triangle_multiplication(equation, name):
    def block(center_layer_norm_offset, center_layer_norm_scale, gating_linear_bias,
              gating_linear_weights, layer_norm_input_offset, layer_norm_input_scale,
              left_gate_bias, left_gate_weights, left_projection_bias, left_projection_weights,
              output_projection_bias, output_projection_weights, right_gate_bias,
              right_gate_weights, right_projection_bias, right_projection_weights, act, mask):
        mask = mask[..., None]
        x = layer_norm(act, layer_norm_input_scale, layer_norm_input_offset)
        left = mask * (x @ left_projection_weights + left_projection_bias)
        right = mask * (x @ right_projection_weights + right_projection_bias)
        left = left * jax.nn.sigmoid(x @ left_gate_weights + left_gate_bias)
        right = right * jax.nn.sigmoid(x @ right_gate_weights + right_gate_bias)
        y = jnp.einsum(equation, left, right)
        y = layer_norm(y, center_layer_norm_scale, center_layer_norm_offset)
        y = y @ output_projection_weights + output_projection_bias
        return y * jax.nn.sigmoid(x @ gating_linear_weights + gating_linear_bias)

    block.__name__ = block.__qualname__ = name  # jax.jit names the module jit_<name>
    return block


def outer_product_mean(layer_norm_input_offset, layer_norm_input_scale, left_projection_bias,
                       left_projection_weights, output_b, output_w, right_projection_bias,
                       right_projection_weights, act, mask):
    mask = mask[..., None]
    x = layer_norm(act, layer_norm_input_scale, layer_norm_input_offset)
    left = mask * (x @ left_projection_weights + left_projection_bias)
    right = mask * (x @ right_projection_weights + right_projection_bias)
    outer = jnp.einsum("sic,sje->ijce", left, right)
    out = jnp.einsum("ijce,cef->ijf", outer, output_w) + output_b
    norm = jnp.einsum("abc,adc->bdc", mask, mask)
    return out / (1e-3 + norm)


PROGRAMS = {
    "transition": transition,
    "outer_product_mean": outer_product_mean,
    "triangle_multiplication_outgoing": _triangle_multiplication("ikc,jkc->ijc", "triangle_multiplication_outgoing"),
    "triangle_multiplication_incoming": _triangle_multiplication("kjc,kic->ijc", "triangle_multiplication_incoming"),
}
