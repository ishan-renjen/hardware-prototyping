"""The JAX side of each AlphaFold timestep, for timesim/alphafold_timesim.py --jax.

For every device call, offload() on the client:
  1. lowers the block to an XLA module named jit_<program> (the name the gateway
     dispatches on) whose operands are the block's weights, sorted by Haiku
     parameter name, then act and mask
  2. sends those operands to the device
  3. with check=True, recomputes the same block with JAX on the CPU and compares
     (alphafold_run.py uses rtol = atol = 1e-3)

This module reproduces 1 and 3 without the PJRT plugin or AlphaFold: JAX versions of
the five blocks, written to the same specification as the gateway's device models
(grpc-server/alphafold_blocks.py, which follows AlphaFold's modules.py). They are
compiled for the CPU once per block shape, and every step's device result is
compared with them.
"""
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_default_matmul_precision", "float32")  # as alphafold_run.py does

RTOL = ATOL = 1e-3  # alphafold_run.py's per-call check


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


class JaxSide:
    """Compiles each block once per operand shape and checks device results against it."""

    def __init__(self):
        self.compiled = {}  # (program, shapes) -> (executable, compile seconds, lowered)
        self.cpu = jax.devices("cpu")[0]
        self.total_s = 0.0
        self.worst = 0.0
        self.failures = 0
        self.checks = 0

    def _get(self, program, operands):
        key = (program, tuple(o.shape for o in operands))
        if key not in self.compiled:
            start = time.perf_counter()
            with jax.default_device(self.cpu):  # the reference runs on the CPU, as in offload()
                lowered = jax.jit(PROGRAMS[program]).lower(*operands)
                executable = lowered.compile()
            self.compiled[key] = (executable, time.perf_counter() - start, lowered)
        return self.compiled[key]

    def describe(self, module, program, names, operands):
        """Lines describing what JAX builds and sends for this block."""
        executable, compile_s, lowered = self._get(program, operands)
        closed = jax.make_jaxpr(PROGRAMS[program])(*operands)
        prims = {}
        for eqn in closed.jaxpr.eqns:
            prims[eqn.primitive.name] = prims.get(eqn.primitive.name, 0) + 1
        text = lowered.as_text()
        module_name = text.split("module @", 1)[1].split()[0] if "module @" in text else f"jit_{program}"
        out = jax.eval_shape(PROGRAMS[program], *operands)
        total = sum(o.nbytes for o in operands)
        lines = [f"{module}: XLA module {module_name}, compiled for CPU in {compile_s * 1e3:.0f} ms",
                 f"  operands on the wire ({len(operands)}, {total / 2**20:.1f} MB):"]
        for i, (name, o) in enumerate(zip(names, operands)):
            lines.append(f"    {i:2d} {name:28s} f32{list(o.shape)}")
        lines.append(f"  result: f32{list(out.shape)}")
        top = ", ".join(f"{k} x{v}" for k, v in sorted(prims.items(), key=lambda kv: -kv[1])[:8])
        lines.append(f"  jaxpr: {len(closed.jaxpr.eqns)} equations ({top})")
        return lines, closed

    def check(self, program, operands, device_result):
        """Runs the block in JAX on the CPU; returns (seconds, max abs diff, within tolerance)."""
        executable, _, _ = self._get(program, operands)
        start = time.perf_counter()
        want = np.asarray(executable(*operands))
        seconds = time.perf_counter() - start
        diff = float(np.max(np.abs(want - device_result)))
        ok = bool(np.allclose(device_result, want, rtol=RTOL, atol=ATOL))
        self.total_s += seconds
        self.worst = max(self.worst, diff)
        self.checks += 1
        self.failures += not ok
        return seconds, diff, ok


# ------------------------------------------------------------------ attention modules
# The four Evoformer modules that stay on the host in alphafold_run.py (only the five
# blocks above are offloaded). Gated multi-head attention as in AlphaFold's modules.py,
# with AlphaFold 2's sizes: 8 heads over the MSA, 4 heads over the pair, 32 dims a head.
# Used by alphafold_timing.py to time the whole Evoformer, not just the offloaded part.
ATTENTION = {  # name -> (channels, heads, pair-bias channels or None)
    "msa_row_attention_with_pair_bias": (256, 8, 128),
    "msa_column_attention": (256, 8, None),
    "triangle_attention_starting_node": (128, 4, 128),
    "triangle_attention_ending_node": (128, 4, 128),
}
HEAD_DIM = 32


def attention_weight_shapes(name):
    c, heads, bias_c = ATTENTION[name]
    shapes = {"ln_offset": (c,), "ln_scale": (c,), "q": (c, heads, HEAD_DIM), "k": (c, heads, HEAD_DIM),
              "v": (c, heads, HEAD_DIM), "gate": (c, heads, HEAD_DIM), "gate_bias": (heads, HEAD_DIM),
              "out": (heads, HEAD_DIM, c), "out_bias": (c,)}
    if bias_c:
        shapes["feat_2d"] = (bias_c, heads)
    if name == "msa_row_attention_with_pair_bias":
        shapes["pair_ln_offset"] = (bias_c,)
        shapes["pair_ln_scale"] = (bias_c,)
    return shapes


def gated_attention(x, bias, w):
    """Self-attention over axis 1 of x [batch, length, c], with a [heads, q, k] bias."""
    q = jnp.einsum("bqc,chd->bqhd", x, w["q"]) * HEAD_DIM ** -0.5
    k = jnp.einsum("bkc,chd->bkhd", x, w["k"])
    v = jnp.einsum("bkc,chd->bkhd", x, w["v"])
    logits = jnp.einsum("bqhd,bkhd->bhqk", q, k) + bias
    out = jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(logits, axis=-1), v)
    out = out * jax.nn.sigmoid(jnp.einsum("bqc,chd->bqhd", x, w["gate"]) + w["gate_bias"])
    return jnp.einsum("bqhd,hdc->bqc", out, w["out"]) + w["out_bias"]


def msa_row_attention_with_pair_bias(msa, pair, w):
    m = layer_norm(msa, w["ln_scale"], w["ln_offset"])
    z = layer_norm(pair, w["pair_ln_scale"], w["pair_ln_offset"])
    return gated_attention(m, jnp.einsum("qkc,ch->hqk", z, w["feat_2d"])[None], w)


def msa_column_attention(msa, w):
    m = layer_norm(msa, w["ln_scale"], w["ln_offset"]).swapaxes(0, 1)  # attend over sequences
    return gated_attention(m, 0.0, w).swapaxes(0, 1)


def triangle_attention(pair, w, ending):
    z = pair.swapaxes(0, 1) if ending else pair
    z = layer_norm(z, w["ln_scale"], w["ln_offset"])
    out = gated_attention(z, jnp.einsum("jkc,ch->hjk", z, w["feat_2d"])[None], w)
    return out.swapaxes(0, 1) if ending else out
