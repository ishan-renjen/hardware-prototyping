"""The JAX side of the RTL arithmetic units (devices 5-7), checked three ways.

    python timesim/arith_jax.py                       # device = in-process gateway models
    python timesim/arith_jax.py --gateway localhost:50051
    python timesim/arith_jax.py --all                 # every test value, not just the named ones
    python timesim/arith_jax.py --verbose             # also print the full jaxpr and StableHLO
    python timesim/arith_jax.py --png capture.png     # also save the output as a terminal-style PNG

Shows what JAX builds for the ripple adder, ripple subtractor and array multiplier (what
offload() hands the PJRT plugin), sends the whole test set to each unit in one batched
call, and checks every answer three ways: JAX on the CPU, the device (the gateway's model
of the unit) and the gate-level Verilog from the RTL timing simulation
(timesim/build/timing.csv, written by run_timesim.py). Exits non-zero on any disagreement.
"""
import argparse
import contextlib
import csv
import io
import os
import re
import sys

import jax
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "grpc-server"))
import arithmetic_units  # noqa: E402


def add(x, y):
    return x + y


def subtract(x, y):
    return x - y


def multiply(x, y):
    return x * y


# (JAX function, symbol, device id, device kind, Verilog file, timing.csv result / settle columns)
UNITS = [
    (add, "+", 5, "ripple_adder", "rtl/ripple_adder.v", "sum", "settle_add_ns"),
    (subtract, "-", 6, "ripple_subtractor", "rtl/ripple_subtractor.v", "diff", "settle_sub_ns"),
    (multiply, "x", 7, "array_multiplier", "rtl/array_multiplier.v", "product", "settle_mul_ns"),
]
# run_timesim.py applies these 7 worst cases first; what each one checks
NAMED = [
    "carry ripples 32 bits",
    "INT32_MAX + 1 wraps",
    "INT32_MIN - 1 wraps",
    "all 32 partial products",
    "65536 x 65536 wraps",
    "AlphaFold relpos",
    "AlphaFold pair mask",
]
RULE = "-" * 108


class Style:
    def __init__(self, enabled):
        self.enabled = enabled

    def __call__(self, text, code):
        return f"\033[{code}m{text}\033[0m" if self.enabled else text

    def bold(self, text):
        return self(text, 1)

    def dim(self, text):
        return self(text, 2)


def rtl_rows():
    path = os.path.join(HERE, "build", "timing.csv")
    if not os.path.exists(path):
        sys.exit(f"{os.path.relpath(path, REPO)} not found: run timesim/run_timesim.py first "
                 "(it simulates the Verilog and writes the results)")
    with open(path) as f:
        return list(csv.DictReader(f))


def as_int32(hex_words):
    return np.array([int(h, 16) for h in hex_words], dtype=np.uint32).view(np.int32)


def device_caller(gateway):
    """Returns (call(device_id, module, a, b) -> array, description)."""
    if not gateway:
        models = {"jit_add": arithmetic_units.add, "jit_subtract": arithmetic_units.subtract,
                  "jit_multiply": arithmetic_units.multiply}
        return (lambda device, module, a, b: models[module](a, b)), "the gateway's models, in-process"
    import grpc
    import server
    import unary_sim_pb2 as pb
    import unary_sim_pb2_grpc as pb_grpc
    stub = pb_grpc.SimulatorStub(grpc.insecure_channel(gateway))
    seq = {}

    def call(device, module, a, b):
        s = seq.get(device, 0)
        seq[device] = s + 1
        response = stub.Execute(pb.ExecuteRequest(module=module, device=device, seq=s,
                                                  inputs=[server.encode(a), server.encode(b)]))
        return server.decode(response.outputs[0])
    return call, f"the gateway at {gateway}, over gRPC"


def heading(st, number, title):
    print()
    print(st(st.bold(f"{number}. {title}"), 36))
    print(RULE)


def legend(st, lines):
    for name, text in lines:
        print(st.dim(f"  {name:<14} {text}"))
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--gateway", metavar="HOST:PORT", help="send the device calls to a running gateway")
    parser.add_argument("--all", action="store_true", help="show every test value, not just the named ones")
    parser.add_argument("--verbose", action="store_true", help="also print each unit's full jaxpr and StableHLO")
    parser.add_argument("--no-color", action="store_true")
    parser.add_argument("--color", action="store_true", help="colour even when not printing to a terminal")
    parser.add_argument("--png", metavar="PATH", help="also save the output as a terminal-style PNG")
    args = parser.parse_args()
    if args.png:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            status = report(args, Style(not args.no_color))  # --no-color gives a plain PNG
        text = buffer.getvalue()
        sys.stdout.write(text if sys.stdout.isatty() and not args.no_color else re.sub(r"\x1b\[[0-9;]*m", "", text))
        from term2png import render
        flags = "".join(f" {f}" for f, on in (("--all", args.all), ("--verbose", args.verbose)) if on)
        w, h = render(text, args.png, title="arith_jax.py: JAX side of the RTL arithmetic units",
                      prompt=f"python timesim/arith_jax.py{flags}")
        print(f"\nwrote {args.png} ({w}x{h})")
        return status
    return report(args, Style(args.color or (sys.stdout.isatty() and not args.no_color)))


def report(args, st):
    rows = rtl_rows()
    a = as_int32(r["a"] for r in rows)
    b = as_int32(r["b"] for r in rows)
    call, where = device_caller(args.gateway)
    cpu = jax.devices("cpu")[0]
    n = len(a)

    print(st.bold("JAX side of the RTL arithmetic units (devices 5-7)"))
    print("Checks that JAX, the simulated hardware (gateway) and the gate-level Verilog give the")
    print(f"same answer for all {n} test values. Device calls go to {where}.")

    # 1 ---------------------------------------------------------------- what JAX builds
    heading(st, 1, "What JAX builds for each unit")
    legend(st, [
        ("XLA module", "the program name JAX gives the unit; the gateway uses it to pick the device"),
        ("inputs", "two 32-bit signed integers (s32); [] means a single number, not an array"),
        ("operation", "the single instruction JAX compiles it to (StableHLO, what the plugin receives)"),
        ("Verilog", "the gate-level design that implements it"),
    ])
    print(f"  {'unit':<18} {'device':>6}  {'XLA module':<13} {'inputs -> output':<22} {'operation':<20} Verilog")
    scalar = (np.int32(0), np.int32(0))
    for fn, _, device, kind, rtl, _, _ in UNITS:
        with jax.default_device(cpu):
            text = jax.jit(fn).lower(*scalar).as_text()
        module = text.split("module @", 1)[1].split()[0]
        op = next(line.split("=", 1)[1].split()[0] for line in text.splitlines() if "stablehlo." in line)
        print(f"  {kind:<18} {device:>6}  {module:<13} {'s32[], s32[] -> s32[]':<22} {op:<20} {rtl}")
        if args.verbose:
            print(st.dim("      jaxpr:     " + str(jax.make_jaxpr(fn)(*scalar))))
            for line in text.strip().splitlines():
                print(st.dim("      " + line))

    # 2 ---------------------------------------------------------------- batched calls
    heading(st, 2, f"All {n} test values sent to each unit in one call (jax.vmap)")
    legend(st, [
        ("sent", f"{n} values of a and {n} values of b, as two arrays"),
        ("returned", f"{n} answers, one per pair"),
        ("calls", "device calls needed: 1, the same program name with array-shaped inputs"),
    ])
    print(f"  {'unit':<18} {'XLA module':<13} {'sent':<20} {'returned':<11} {'calls':>5}")
    results = {}
    for fn, _, device, kind, _, _, _ in UNITS:
        with jax.default_device(cpu):
            jax_out = np.asarray(jax.jit(jax.vmap(fn)).lower(a, b).compile()(a, b))
        dev_out = np.asarray(call(device, f"jit_{fn.__name__}", a, b))
        results[kind] = (jax_out, dev_out)
        print(f"  {kind:<18} {'jit_' + fn.__name__:<13} {f's32[{n}], s32[{n}]':<20} {f's32[{n}]':<11} {1:>5}")

    # 3 ---------------------------------------------------------------- three-way check
    heading(st, 3, "Every answer checked three ways: JAX (CPU) = gateway = Verilog")
    legend(st, [
        ("#", "test value number"),
        ("a, b", "the two numbers sent to every unit (32-bit signed; big ones wrap around)"),
        ("a + b ...", "each unit's answer, shown once because JAX, gateway and Verilog agree"),
        ("", "(a disagreement shows all three values: JAX / gateway / Verilog)"),
        ("ns", "how long the Verilog took to settle on that answer"),
        ("check", "ok = all three sources agree for all three units"),
        ("what it tests", "why that test value is there"),
    ])
    rtl = {kind: as_int32(r[col] for r in rows) for _, _, _, kind, _, col, _ in UNITS}
    settle = {kind: np.array([float(r[col]) for r in rows]) for _, _, _, kind, _, _, col in UNITS}
    agree = {kind: (results[kind][0] == results[kind][1]) & (results[kind][1] == rtl[kind])
             for kind in rtl}

    header = f"  {'#':>3}  {'a':>11}  {'b':>11}"
    for _, sym, *_ in UNITS:
        header += f"  | {f'a {sym} b':>11} {'ns':>5}"
    header += "  | check  what it tests"
    print(header)
    print("  " + "-" * (len(header) - 2))
    shown = range(n) if args.all else range(len(NAMED))
    for i in shown:
        line = f"  {i:>3}  {a[i]:>11}  {b[i]:>11}"
        good = True
        for _, _, _, kind, _, _, _ in UNITS:
            jax_out, dev_out = results[kind]
            if agree[kind][i]:
                value = f"{jax_out[i]:>11}"
            else:
                good = False
                value = st(f"{jax_out[i]}/{dev_out[i]}/{rtl[kind][i]}", 31)
            line += f"  | {value} {settle[kind][i]:5.2f}"
        mark = st("ok", 32) if good else st("FAIL", 31)
        note = NAMED[i] if i < len(NAMED) else "gateway_test.py"
        print(f"{line}  | {mark}{' ' * (6 - (2 if good else 4))}{note}")
    if not args.all:
        print(st.dim(f"  ... and {n - len(NAMED)} more from grpc-server/gateway_test.py (--all shows them)"))

    # 4 ---------------------------------------------------------------- summary
    heading(st, 4, "Summary")
    legend(st, [
        ("agree", "test values where JAX, gateway and Verilog gave the same answer"),
        ("worst settle", "slowest Verilog answer; it limits how fast the unit can be clocked"),
        ("max clock", "fastest clock the unit could run at (1 / worst settle)"),
    ])
    print(f"  {'unit':<18} {'agree':>11}  {'worst settle':>12}  {'max clock':>9}")
    bad = 0
    for _, _, _, kind, _, _, _ in UNITS:
        ok = int(agree[kind].sum())
        bad += n - ok
        worst = settle[kind].max()
        print(f"  {kind:<18} {f'{ok} / {n}':>11}  {worst:9.3f} ns  {1000 / worst:5.0f} MHz")
    print()
    print(st.bold(st("  All three sources agree on every answer.", 32) if bad == 0
                  else st(f"  {bad} disagreements.", 31)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
