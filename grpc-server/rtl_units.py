"""Devices 5-7: the Verilog in rtl/ simulated per call by Icarus Verilog."""
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RTL = os.path.join(REPO, "rtl")
SOURCES = [os.path.join(RTL, s) for s in ("full_adder.v", "ripple_adder.v", "ripple_subtractor.v",
                                          "array_multiplier.v")]
TB = os.path.join(HERE, "tb_unit.v")
_BUILD = tempfile.mkdtemp(prefix="rtl_units_")

# unit: (UNIT parameter, int32 reference)
UNITS = {"add": (0, np.add), "subtract": (1, np.subtract), "multiply": (2, np.multiply)}


def _tool(name):  # conda env bin/ may not be on PATH
    return shutil.which(name) or os.path.join(os.path.dirname(sys.executable), name)


def _compile(unit, index):
    vvp = os.path.join(_BUILD, f"{unit}.vvp")
    subprocess.run([_tool("iverilog"), "-g2012", "-I", RTL, "-s", "tb_unit",
                    "-P", f"tb_unit.UNIT={index}", "-o", vvp, *SOURCES, TB], check=True)
    return vvp


_VVP = {unit: _compile(unit, index) for unit, (index, _) in UNITS.items()}


def simulate(unit, a, b):
    """One unit's RTL output for int32 arrays a and b."""
    a, b = np.broadcast_arrays(np.asarray(a), np.asarray(b))
    if a.dtype != np.int32 or b.dtype != np.int32:
        raise ValueError(f"{unit}: the RTL takes int32 operands, got {a.dtype} and {b.dtype}")
    words = lambda x: x.ravel().view(np.uint32)  # noqa: E731
    with np.errstate(over="ignore"):
        want = np.asarray(UNITS[unit][1](a, b), np.int32)  # int32 wraparound
    with tempfile.TemporaryDirectory() as d:
        vectors, log = os.path.join(d, "vectors.hex"), os.path.join(d, "out.hex")
        np.savetxt(vectors, np.stack([words(a), words(b), words(want)], 1), fmt="%08x")
        run = subprocess.run([_tool("vvp"), "-n", _VVP[unit], f"+vectors={vectors}", f"+log={log}"],
                             check=True, capture_output=True, text=True)
        if "MISMATCH" in run.stdout:
            raise RuntimeError(f"RTL {unit} disagrees with int32 arithmetic:\n{run.stdout}")
        with open(log) as f:
            out = [int(w, 16) for w in f.read().split()]
    return np.array(out, np.uint32).view(np.int32).reshape(a.shape)


ADDER_MODULES = {"jit_add": lambda a, b: simulate("add", a, b)}
SUBTRACTOR_MODULES = {"jit_subtract": lambda a, b: simulate("subtract", a, b)}
MULTIPLIER_MODULES = {"jit_multiply": lambda a, b: simulate("multiply", a, b)}
