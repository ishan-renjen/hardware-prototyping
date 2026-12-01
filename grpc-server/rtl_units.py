"""Devices 5-7 backed by a behavioral simulation of the Verilog in rtl/ (Icarus Verilog).

Selected by starting the gateway with ARITH_BACKEND=rtl. Each device has its own
simulation: at start-up, grpc-server/tb_unit.v is compiled once per device around that
device's unit alone. Every int32 call writes its operands to a vector file, runs the
device's simulation in a fresh vvp process and returns the RTL's outputs. The RTL must
agree with arithmetic_units.py, or the call fails. f32/f16 operands use the Python
floating-point path, since the RTL is integer-only.
"""
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

import arithmetic_units as au

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RTL = os.path.join(REPO, "rtl")
SOURCES = [os.path.join(RTL, s) for s in ("full_adder.v", "ripple_adder.v", "ripple_subtractor.v",
                                          "array_multiplier.v")]
TB = os.path.join(HERE, "tb_unit.v")
_BUILD = tempfile.mkdtemp(prefix="rtl_units_")

# unit: (tb_unit's UNIT parameter, Python model the RTL is checked against)
UNITS = {"add": (0, au.add), "subtract": (1, au.subtract), "multiply": (2, au.multiply)}


def _tool(name):  # the conda env's bin/ may not be on PATH
    return shutil.which(name) or os.path.join(os.path.dirname(sys.executable), name)


def _compile(unit, index):
    vvp = os.path.join(_BUILD, f"{unit}.vvp")
    subprocess.run([_tool("iverilog"), "-g2012", "-I", RTL, "-s", "tb_unit",
                    "-P", f"tb_unit.UNIT={index}", "-o", vvp, *SOURCES, TB], check=True)
    return vvp


_VVP = {unit: _compile(unit, index) for unit, (index, _) in UNITS.items()}


def simulate(unit, a, b):
    """unit ("add", "subtract" or "multiply") of int32 arrays a and b, from that unit's RTL."""
    a, b = np.broadcast_arrays(np.asarray(a, np.int32), np.asarray(b, np.int32))
    words = lambda x: x.ravel().view(np.uint32)  # noqa: E731
    want = UNITS[unit][1](a, b)
    with tempfile.TemporaryDirectory() as d:
        vectors, log = os.path.join(d, "vectors.hex"), os.path.join(d, "out.hex")
        np.savetxt(vectors, np.stack([words(a), words(b), words(want)], 1), fmt="%08x")
        run = subprocess.run([_tool("vvp"), "-n", _VVP[unit], f"+vectors={vectors}", f"+log={log}"],
                             check=True, capture_output=True, text=True)
        if "MISMATCH" in run.stdout:
            raise RuntimeError(f"RTL {unit} disagrees with arithmetic_units.py:\n{run.stdout}")
        with open(log) as f:
            out = [int(w, 16) for w in f.read().split()]
    return np.array(out, np.uint32).view(np.int32).reshape(a.shape)


def _unit(unit, python_unit):
    def run(a, b):
        a, b = np.asarray(a), np.asarray(b)
        if a.dtype != np.int32 or b.dtype != np.int32:
            return python_unit(a, b)
        return simulate(unit, a, b)
    return run


ADDER_MODULES = {"jit_add": _unit("add", au.add)}
SUBTRACTOR_MODULES = {"jit_subtract": _unit("subtract", au.subtract)}
MULTIPLIER_MODULES = {"jit_multiply": _unit("multiply", au.multiply)}
