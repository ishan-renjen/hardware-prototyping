"""Gate-level timing simulation of the arithmetic units (devices 5-7) in Icarus Verilog.

    python timesim/run_timesim.py [--period 20] [--no-plots]

1. Builds the test vectors: a few named worst cases (full carry ripple, int32
   overflow, the relpos/mask arithmetic from combined_test.py), then the same
   int32 edge-case and random pairs as grpc-server/gateway_test.py. Expected
   results come from grpc-server/arithmetic_units.py, the models the gateway
   serves, so the RTL is checked against exactly what the other tests check.
2. Compiles rtl/*.v + timesim/tb_arith_timing.v with iverilog and runs vvp.
   Every gate has a delay (rtl/gate_delays.vh), so outputs ripple and glitch.
3. Reports mismatches and, per unit, the worst settle time, the vector that
   caused it and the implied maximum clock rate.
4. Writes waveform PNGs to timesim/waveforms/ (needs matplotlib) and leaves the
   VCD in timesim/build/ for GTKWave:  gtkwave timesim/arith_timing.gtkw

Exits non-zero on any mismatch or if a unit did not settle within the period.
"""
import argparse
import csv
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RTL = os.path.join(REPO, "rtl")
BUILD = os.path.join(HERE, "build")
WAVES = os.path.join(HERE, "waveforms")
sys.path.insert(0, os.path.join(REPO, "grpc-server"))

import numpy as np  # noqa: E402

import arithmetic_units  # noqa: E402

SOURCES = ["full_adder.v", "ripple_adder.v", "ripple_subtractor.v", "array_multiplier.v"]
UNITS = (("add", "sum", "ripple_adder"), ("sub", "diff", "ripple_subtractor"),
         ("mul", "product", "array_multiplier"))

# Applied first, straight after the all-zero reset state, so their timing is
# reproducible and they appear in the overview waveform.
NAMED = [
    (0xFFFFFFFF, 0x00000001, "-1 + 1: carry ripples all 32 bits"),
    (0x7FFFFFFF, 0x00000001, "INT32_MAX + 1 wraps"),
    (0x80000000, 0x00000001, "INT32_MIN - 1 wraps"),
    (0xFFFFFFFF, 0xFFFFFFFF, "-1 * -1: every partial product on"),
    (0x00010000, 0x00010000, "65536 * 65536 wraps to 0"),
    (0x0000000C, 0x00000003, "relpos 12 - 3 (combined_test)"),
    (0x00000001, 0x00000001, "pair mask 1 * 1 (combined_test)"),
]


def test_pairs():
    """The int32 pairs grpc-server/gateway_test.py checks over the wire."""
    try:
        from gateway_test import int32_pairs
    except ImportError as e:  # gateway_test imports grpc
        sys.exit(f"timesim needs grpc-server/gateway_test.py importable ({e}); "
                 "run it in the project environment")
    return int32_pairs()


def build_vectors(path):
    a = np.array([v[0] for v in NAMED], dtype=np.uint32).view(np.int32)
    b = np.array([v[1] for v in NAMED], dtype=np.uint32).view(np.int32)
    ta, tb = test_pairs()
    a, b = np.concatenate([a, ta]), np.concatenate([b, tb])
    cols = [a, b, arithmetic_units.add(a, b), arithmetic_units.subtract(a, b),
            arithmetic_units.multiply(a, b)]
    words = np.stack([c.astype(np.int32).view(np.uint32) for c in cols], axis=1)
    with open(path, "w") as f:
        for row in words:
            f.write(" ".join(f"{int(w):08x}" for w in row) + "\n")
    return len(words)


def simulate(period):
    for tool in ("iverilog", "vvp"):
        if shutil.which(tool) is None:
            sys.exit(f"{tool} not found: install Icarus Verilog (brew install icarus-verilog / apt install iverilog)")
    os.makedirs(BUILD, exist_ok=True)
    vectors = os.path.join(BUILD, "vectors.hex")
    log = os.path.join(BUILD, "timing.csv")
    vcd = os.path.join(BUILD, "arith_timing.vcd")
    vvp = os.path.join(BUILD, "tb_arith_timing.vvp")
    n = build_vectors(vectors)
    print(f"vectors: {len(NAMED)} named + {n - len(NAMED)} from gateway_test.py -> {os.path.relpath(vectors, REPO)}")
    subprocess.run(["iverilog", "-g2012", "-I", RTL, "-P", f"tb_arith_timing.PERIOD={period}",
                    "-o", vvp, *[os.path.join(RTL, s) for s in SOURCES],
                    os.path.join(HERE, "tb_arith_timing.v")], check=True)
    run = subprocess.run(["vvp", "-n", vvp, f"+vectors={vectors}", f"+log={log}", f"+vcd={vcd}"],
                         check=True, capture_output=True, text=True)
    for line in run.stdout.splitlines():
        if line.startswith(("timesim:", "MISMATCH")):
            print(line)
    with open(log) as f:
        rows = list(csv.DictReader(f))
    return rows, vcd


def report(rows, period):
    failures = sum(r["ok"] != "1" for r in rows)
    ok = failures == 0 and len(rows) == len(NAMED) + len(test_pairs()[0])
    print(f"\n{len(rows)} vectors, {failures} mismatches against arithmetic_units.py")
    print(f"{'unit':18} {'worst settle':>12} {'max clock':>10} {'mean changes':>13}  worst vector")
    for key, _, kind in UNITS:
        settle = [float(r[f"settle_{key}_ns"]) for r in rows]
        changes = [int(r[f"changes_{key}"]) for r in rows]
        i = int(np.argmax(settle))
        worst = settle[i]
        fmax = f"{1000 / worst:.0f} MHz" if worst else "-"
        print(f"{kind:18} {worst:9.3f} ns {fmax:>10} {np.mean(changes):13.2f}  "
              f"#{i}: a={rows[i]['a']} b={rows[i]['b']} ({max(changes)} changes max)")
        if worst >= period * 0.95:
            print(f"  {kind} may not have settled within the {period} ns period: raise --period")
            ok = False
    return ok


def plots(rows, vcd, period):
    try:
        from plot_vcd import bit, fmt_bus, parse_vcd, plot_waves
    except ImportError as e:
        print(f"skipping waveform PNGs ({e}); pip install matplotlib")
        return []
    changes, _ = parse_vcd(vcd)
    os.makedirs(WAVES, exist_ok=True)
    hexf = lambda v: fmt_bus(v)  # noqa: E731
    dec = lambda v: fmt_bus(v, signed=True, decimal=True)  # noqa: E731
    t0 = lambda i: period * (i + 1)  # noqa: E731  vector i is applied at (i+1)*period
    out = []

    # 1. Overview: the named vectors on all three units.
    path = os.path.join(WAVES, "arith_overview.png")
    plot_waves(
        [("vec_idx", changes["vec_idx"], "bus", dec),
         ("a[31:0]", changes["a"], "bus", hexf), ("b[31:0]", changes["b"], "bus", hexf),
         ("sum = a+b", changes["sum"], "bus", hexf), ("add_cout", changes["add_cout"], "wire", None),
         ("diff = a-b", changes["diff"], "bus", hexf), ("product = a*b", changes["product"], "bus", hexf),
         ("checked", changes["checked"], "wire", None), ("mismatch", changes["mismatch"], "wire", None)],
        start=period * 0.5, end=t0(len(NAMED)) + period * 0.25, out=path,
        title=f"Arithmetic units, gate-level timing simulation (Icarus Verilog): "
              f"named vectors, {period:g} ns per vector",
        markers=[(t0(i), NAMED[i][2]) for i in range(len(NAMED))])
    out.append(path)

    # 2. The carry chain rippling through the adder on -1 + 1.
    path = os.path.join(WAVES, "adder_carry_ripple.png")
    settle = float(rows[0]["settle_add_ns"])
    start = t0(0) - 0.1
    carry = changes["add_carry"]
    plot_waves(
        [("a[31:0]", changes["a"], "bus", hexf), ("b[31:0]", changes["b"], "bus", hexf),
         ("sum[31:0]", changes["sum"], "bus", hexf)]
        + [(f"c[{i}]", bit(carry, i), "wire", None) for i in range(1, 33)],
        start=start, end=t0(0) + settle + 0.15, out=path, row_height=0.27,
        title=f"Ripple-carry adder, 0xffffffff + 1: carry c[i] into bit i, settled after {settle:.3f} ns",
        highlights=[(t0(0), t0(0) + settle, f"settling: {settle:.3f} ns")])
    out.append(path)

    # 3. The slowest multiplier vector: glitches on all three outputs.
    i = int(np.argmax([float(r["settle_mul_ns"]) for r in rows]))
    path = os.path.join(WAVES, "multiplier_worst_case.png")
    s = {k: float(rows[i][f"settle_{k}_ns"]) for k, _, _ in UNITS}
    plot_waves(
        [("a[31:0]", changes["a"], "bus", hexf), ("b[31:0]", changes["b"], "bus", hexf),
         ("sum", changes["sum"], "bus", hexf), ("diff", changes["diff"], "bus", hexf),
         ("product", changes["product"], "bus", hexf)],
        start=t0(i) - 0.2, end=t0(i) + s["mul"] + 0.3, out=path, row_height=0.55,
        title=f"Slowest multiplier vector #{i}: a={rows[i]['a']} b={rows[i]['b']}, "
              f"{rows[i]['changes_mul']} product changes before it settles",
        markers=[(t0(i) + s[k], f"{kind} settled {s[k]:.3f} ns") for k, _, kind in UNITS])
    out.append(path)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--period", type=float, default=20.0, help="ns per vector (default 20)")
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args()
    rows, vcd = simulate(args.period)
    ok = report(rows, args.period)
    if not args.no_plots:
        for path in plots(rows, vcd, args.period):
            print(f"wrote {os.path.relpath(path, REPO)}")
    print(f"VCD: {os.path.relpath(vcd, REPO)}  (gtkwave timesim/arith_timing.gtkw)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
