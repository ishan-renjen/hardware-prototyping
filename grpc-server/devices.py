"""Device registry: id -> (kind, factory returning that device's modules)."""
import threading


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
        with self._lock:  # one transaction at a time
            outs = self.modules[module](*inputs)
        return outs if isinstance(outs, tuple) else (outs,)


def _alphafold():
    import alphafold_blocks
    return {
        "jit_transition": alphafold_blocks.transition,
        "jit_triangle_multiplication_outgoing": alphafold_blocks.triangle_multiplication("ikc,jkc->ijc"),
        "jit_triangle_multiplication_incoming": alphafold_blocks.triangle_multiplication("kjc,kic->ijc"),
        "jit_outer_product_mean": alphafold_blocks.outer_product_mean,
    }


def _rtl(attr):
    def factory():
        import rtl_units
        return getattr(rtl_units, attr)
    return factory


DEVICES = {
    4: ("alphafold", _alphafold),
    5: ("ripple_adder", _rtl("ADDER_MODULES")),
    6: ("ripple_subtractor", _rtl("SUBTRACTOR_MODULES")),
    7: ("array_multiplier", _rtl("MULTIPLIER_MODULES")),
}
