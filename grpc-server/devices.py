"""The simulated devices, one entry per device id. Each runs as its own process (device.py).

DEVICES maps a JAX device id to (kind, factory). factory() returns that device's
{module name: implementation}; it imports its model code only when called, so the
gateway (server.py) can list the device ids without loading any device model.
"""
import os
import threading

import numpy as np


def module(signature, fn):
    """A hardware module described by its per-sample signature (NumPy gufunc syntax).

    fn computes one sample. Leading batch dimensions, as sent by a vmapped client
    call, are looped over one sample at a time; an operand sent without batch
    dimensions (e.g. weights) is reused for every sample.
    """
    return np.vectorize(fn, signature=signature)


class Component:
    def __init__(self, id, kind, modules, log):
        self.id = id
        self.kind = kind
        self.modules = modules
        self.log = log
        self._lock = threading.Lock()
        self._expected_seq = 0

    def check_seq(self, seq):
        with self._lock:
            if seq == 0:
                if self._expected_seq != 0:
                    self.log.info("device %d: seq reset to 0 (client restarted)", self.id)
                self._expected_seq = 1
                return
            if seq != self._expected_seq:
                self.log.warning("device %d: expected seq %d, got %d", self.id, self._expected_seq, seq)
            self._expected_seq = max(self._expected_seq, seq + 1)

    def run(self, module, inputs):
        with self._lock:  # one hardware instance: one transaction at a time
            outs = self.modules[module](*inputs)
        return outs if isinstance(outs, tuple) else (outs,)


def tri_block(left_b, left_w, out_b, out_w, right_b, right_w, z):
    """A whole model block: two projections, a triangle contraction, an output projection.

    The client sends a block's weights first, in name order, then its input.
    """
    a = z @ left_w + left_b
    b = z @ right_w + right_b
    return np.einsum("ikc,jkc->ijc", a, b, optimize=True) @ out_w + out_b


def tri_block_torch(left_b, left_w, out_b, out_w, right_b, right_w, z):
    # torch.nn.Linear stores its weight as (out, in)
    return tri_block(left_b, left_w.T, out_b, out_w.T, right_b, right_w.T, z)


def _vector():
    return {
        "jit_vec_add": module("(n),(n)->(n)", np.add),
        "jit_vec_mul": module("(n),(n)->(n)", np.multiply),
        "jit_vec_gt": module("(n),(n)->(n)", np.greater),
        "jit_dot": module("(n),(n)->()", np.dot),
        "jit_axpy": module("(),(n),(n)->(n)", lambda a, x, y: a * x + y),
        "jit_vec_sum": module("(n)->()", lambda x: x.sum(dtype=x.dtype)),
        "jit_matvec": module("(n,m),(m)->(n)", np.matmul),
    }


def _alphafold():
    # NumPy reference models of AlphaFold 2 blocks; replace each with the hardware model.
    import alphafold_blocks
    return {
        "jit_transition": alphafold_blocks.transition,
        "jit_triangle_multiplication_outgoing": alphafold_blocks.triangle_multiplication("ikc,jkc->ijc"),
        "jit_triangle_multiplication_incoming": alphafold_blocks.triangle_multiplication("kjc,kic->ijc"),
        "jit_outer_product_mean": alphafold_blocks.outer_product_mean,
    }


def _arith(attr):
    # Bit-level arithmetic units, two operands each: the Python models in arithmetic_units.py,
    # or with ARITH_BACKEND=rtl the Verilog in rtl/ simulated by Icarus Verilog (rtl_units.py).
    def factory():
        backend = __import__("rtl_units" if os.environ.get("ARITH_BACKEND") == "rtl" else "arithmetic_units")
        return getattr(backend, attr)
    return factory


# JAX device ids starting from 0
DEVICES = {
    0: ("adder", lambda: {"jit_add_one": lambda x: x + 1}),
    1: ("scaler", lambda: {"jit_times_two": lambda x: x * 2}),
    2: ("vector", _vector),
    3: ("trimul", lambda: {
        "jit_tri_mul": lambda a, b: np.einsum("ikc,jkc->ijc", a, b, optimize=True),
        "jit_tri_block": tri_block,
        "jit_tri_block_torch": tri_block_torch,
    }),
    4: ("alphafold", _alphafold),
    5: ("ripple_adder", _arith("ADDER_MODULES")),
    6: ("ripple_subtractor", _arith("SUBTRACTOR_MODULES")),
    7: ("array_multiplier", _arith("MULTIPLIER_MODULES")),
}
