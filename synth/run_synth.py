"""Synthesis flow for the arithmetic units: Yosys onto SkyWater sky130 cells, static
timing from the library, and gate-level simulation of the netlists in Icarus Verilog.

    python synth/run_synth.py                    # both designs, all three units
    python synth/run_synth.py --png report.png   # also save the report as a terminal-style PNG

Two versions of each unit are synthesized:
  structural   your hand-written gate-level designs in rtl/ (ripple-carry adder,
               subtractor on the adder, shift-and-add array multiplier)
  behavioural  synth/rtl/: `a + b`, `a - b`, `a * b`, with the architecture left to Yosys
For each: Yosys maps it onto sky130_fd_sc_hd cells (typical corner, 25 C, 1.8 V) and
writes a netlist; synth/sta.py works out every gate's delay from the library's tables
at its real load and input slew and finds the critical path; then the netlist, with
those delays annotated, is simulated in Icarus Verilog on the same 432 test values as
timesim/run_timesim.py and checked against the gateway's models.

Needs: yosys, iverilog, the library at synth/lib/ (fetched automatically if missing),
and timesim/build/vectors.hex (written by timesim/run_timesim.py, run first if missing).
"""
import argparse
import contextlib
import csv
import io
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "timesim"))

import liberty  # noqa: E402
import sta  # noqa: E402
from arith_jax import Style, heading, legend  # noqa: E402

LIB_NAME = "sky130_fd_sc_hd__tt_025C_1v80.lib"
LIB = os.path.join(HERE, "lib", LIB_NAME)
LIB_URL = ("https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/"
           "master/flow/platforms/sky130hd/lib/" + LIB_NAME)
BUILD = os.path.join(HERE, "build")
UNITS = [("ripple_adder", "sum", "settle_add_ns", "a + b"),
         ("ripple_subtractor", "diff", "settle_sub_ns", "a - b"),
         ("array_multiplier", "product", "settle_mul_ns", "a x b")]
DESIGNS = {
    "structural": (os.path.join(REPO, "rtl"),
                   {"ripple_adder": ["full_adder.v", "ripple_adder.v"],
                    "ripple_subtractor": ["full_adder.v", "ripple_adder.v", "ripple_subtractor.v"],
                    "array_multiplier": ["full_adder.v", "ripple_adder.v", "array_multiplier.v"]}),
    "behavioural": (os.path.join(HERE, "rtl"),
                    {"ripple_adder": ["ripple_adder.v"], "ripple_subtractor": ["ripple_subtractor.v"],
                     "array_multiplier": ["array_multiplier.v"]}),
}
# Cells a real flow keeps out of logic: probes, low-power/isolation cells, clock and delay buffers.
DONT_USE = ["*probe*", "*lpflow*", "*clkbuf*", "*clkinv*", "*dlygate*", "*dlymetal*", "*buf_16*"]
PERIOD = 20.0  # ns per test vector in the simulation


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def need(tool, hint):
    if shutil.which(tool) is None:
        sys.exit(f"{tool} not found: {hint}")


def fetch_library():
    if os.path.exists(LIB):
        return
    os.makedirs(os.path.dirname(LIB), exist_ok=True)
    log(f"downloading {LIB_NAME} (13 MB) from the OpenROAD flow scripts repository ...")
    subprocess.run(["curl", "-sSfL", "--max-time", "600", "-o", LIB, LIB_URL], check=True)


def synthesize(design, unit):
    """Runs Yosys; returns (netlist path, log text)."""
    src_dir, files = DESIGNS[design]
    out_dir = os.path.join(BUILD, design)
    os.makedirs(out_dir, exist_ok=True)
    netlist = os.path.join(out_dir, f"{unit}.v")
    dont_use = " ".join(f"-dont_use {c}" for c in DONT_USE)
    script = "\n".join([
        f"read_verilog -I {src_dir} " + " ".join(os.path.join(src_dir, f) for f in files),
        f"synth -flatten -top {unit}",
        f"abc -liberty {LIB} {dont_use}",
        "opt_clean -purge",
        "splitnets -ports",
        "opt_clean -purge",
        f"stat -liberty {LIB}",
        f"write_verilog -noattr -noexpr -simple-lhs {netlist}",
    ])
    run = subprocess.run(["yosys", "-q", "-l", os.path.join(out_dir, f"{unit}.yosys.log"), "-p", script],
                         capture_output=True, text=True)
    if run.returncode != 0:
        sys.exit(f"yosys failed on {design}/{unit}:\n{run.stdout[-3000:]}{run.stderr[-3000:]}")
    return netlist


def simulate(design, netlists, cells):
    """Icarus Verilog on the annotated netlists; returns the per-vector timing rows."""
    out_dir = os.path.join(BUILD, design)
    models = os.path.join(out_dir, "cells.v")
    with open(models, "w") as f:
        f.write(sta.cell_models(cells))
    vectors = os.path.join(REPO, "timesim", "build", "vectors.hex")
    vvp = os.path.join(out_dir, "tb.vvp")
    log_csv = os.path.join(out_dir, "timing.csv")
    subprocess.run(["iverilog", "-g2012", "-DNETLIST", "-P", f"tb_arith_timing.PERIOD={PERIOD}", "-o", vvp,
                    models, *netlists, os.path.join(REPO, "timesim", "tb_arith_timing.v")], check=True)
    run = subprocess.run(["vvp", "-n", vvp, f"+vectors={vectors}", f"+log={log_csv}",
                          f"+vcd={os.path.join(out_dir, 'netlist.vcd')}"],
                         capture_output=True, text=True, check=True)
    summary = next((l for l in run.stdout.splitlines() if l.startswith("timesim:")), "")
    with open(log_csv) as f:
        return list(csv.DictReader(f)), summary


def report(args, st):
    need("yosys", "brew install yosys (or apt install yosys)")
    need("iverilog", "brew install icarus-verilog (or apt install iverilog)")
    fetch_library()
    if not os.path.exists(os.path.join(REPO, "timesim", "build", "vectors.hex")):
        log("test vectors missing: running timesim/run_timesim.py first ...")
        subprocess.run([sys.executable, os.path.join(REPO, "timesim", "run_timesim.py"), "--no-plots"],
                       check=True, capture_output=True)
    with open(os.path.join(REPO, "timesim", "build", "timing.csv")) as f:
        hand = list(csv.DictReader(f))

    results = {}
    for design in DESIGNS:
        netlists, analyses = [], {}
        for unit, *_ in UNITS:
            log(f"yosys: {design} {unit} ...")
            path = synthesize(design, unit)
            nl = sta.read_netlist(path)
            cells = liberty.read_cells(LIB, {c for c, _, _ in nl.instances})
            timing = sta.analyze(nl, cells, args.input_slew, args.output_load)
            annotated = path.replace(".v", ".annotated.v")
            with open(annotated, "w") as f:
                f.write(sta.annotate(nl, timing, cells))
            netlists.append(annotated)
            analyses[unit] = (nl, cells, timing)
        all_cells = {}
        for _, cells, _ in analyses.values():
            all_cells.update(cells)
        log(f"icarus: simulating the {design} netlists ...")
        rows, summary = simulate(design, netlists, all_cells)
        results[design] = (analyses, rows, summary)

    n = len(hand)
    print(st.bold("Synthesis of the arithmetic units onto SkyWater sky130 cells, with library timing"))
    print(f"Library: {LIB_NAME} (130 nm, typical corner, 25 C, 1.8 V). Synthesis: Yosys + ABC.")
    print(f"Timing: each gate's delay from the library tables at its real load and input slew "
          f"(inputs driven with a {args.input_slew * 1000:.0f} ps slew, outputs loaded with "
          f"{args.output_load * 1000:.0f} fF).")

    heading(st, 1, "What synthesis produced")
    legend(st, [
        ("design", "structural = your gate-level rtl/; behavioural = a + b etc., architecture left to Yosys"),
        ("cells", "standard cells in the netlist"),
        ("area", "total cell area from the library (square micrometres, before placement)"),
        ("cell mix", "the most-used cells (sky130_fd_sc_hd__ prefix dropped)"),
    ])
    print(f"  {'unit':<18} {'design':<12} {'cells':>6} {'area um2':>10}  cell mix")
    for unit, *_ in UNITS:
        for design in DESIGNS:
            _, _, timing = results[design][0][unit]
            mix = sorted(timing.cells_used.items(), key=lambda kv: -kv[1])[:4]
            mix = ", ".join(f"{c.replace('sky130_fd_sc_hd__', '')} x{k}" for c, k in mix)
            print(f"  {unit:<18} {design:<12} {sum(timing.cells_used.values()):>6} {timing.area:>10.0f}  {mix}")

    heading(st, 2, "Static timing: the slowest path through each netlist")
    legend(st, [
        ("critical path", "latest time any output settles after the inputs change, from the library tables"),
        ("max clock", "fastest clock the unit could run at, if its inputs and outputs were registered"),
        ("gates", "gates on that slowest path"),
        ("hand delays", "the same unit in the earlier simulation with made-up gate delays (rtl/gate_delays.vh)"),
    ])
    print(f"  {'unit':<18} {'design':<12} {'critical path':>13} {'max clock':>10} {'gates':>6}   "
          f"{'hand delays':>11}  slowest output")
    for unit, _, settle_col, _ in UNITS:
        hand_worst = max(float(r[settle_col]) for r in hand)
        for design in DESIGNS:
            _, _, timing = results[design][0][unit]
            hand_col = f"{hand_worst:8.3f} ns" if design == "structural" else ""
            print(f"  {unit:<18} {design:<12} {timing.critical_delay:10.3f} ns {1000 / timing.critical_delay:6.0f} MHz "
                  f"{len(timing.path):>6}   {hand_col:>11}  {timing.critical_output}")

    if args.path:
        unit, design = args.path
        _, _, timing = results[design][0][unit]
        print(f"\n  critical path of {design} {unit}:")
        for name, cell, arc, d, t in timing.path:
            print(f"    {t:7.3f} ns  +{d * 1000:5.0f} ps  {cell.replace('sky130_fd_sc_hd__', ''):<12} {arc:<10} {name}")

    heading(st, 3, f"Gate-level simulation of the netlists ({n} test values, library delays)")
    legend(st, [
        ("correct", "netlist results that match the gateway's models (the same check as the earlier simulation)"),
        ("worst settle", "slowest output to settle in the simulation over all test values"),
        ("vs STA", "simulated worst settle as a share of the static critical path; under 100% means"),
        ("", "the test values never sensitised the worst-case path"),
    ])
    print(f"  {'unit':<18} {'design':<12} {'correct':>11} {'worst settle':>13} {'vs STA':>7}  slowest test value")
    bad = 0
    for unit, col, settle_col, sym in UNITS:
        for design in DESIGNS:
            analyses, rows, _ = results[design]
            timing = analyses[unit][2]
            want = {r["idx"]: r[col] for r in hand}
            ok = sum(r[col] == want[r["idx"]] for r in rows)
            bad += len(rows) - ok
            worst = max(rows, key=lambda r: float(r[settle_col]))
            ws = float(worst[settle_col])
            print(f"  {unit:<18} {design:<12} {f'{ok} / {len(rows)}':>11} {ws:10.3f} ns {100 * ws / timing.critical_delay:6.0f}%  "
                  f"#{worst['idx']}: {worst['a']} {sym[2]} {worst['b']}")

    heading(st, 4, "Summary")
    for unit, *_ in UNITS:
        s = results["structural"][0][unit][2]
        b = results["behavioural"][0][unit][2]
        faster = s.critical_delay / b.critical_delay
        print(f"  {unit:<18} structural {s.critical_delay:6.2f} ns, {s.area:7.0f} um2   behavioural "
              f"{b.critical_delay:6.2f} ns, {b.area:7.0f} um2   ({faster:.1f}x faster, {b.area / s.area:.1f}x the area)")
    print()
    print(st.bold(st("  Every netlist gives the right answer on every test value.", 32) if bad == 0
                  else st(f"  {bad} wrong answers from the netlists.", 31)))
    print(st.dim("  Timing is pre-layout: no wire parasitics, one corner, rise/fall merged. A sign-off flow "
                 "would add place-and-route and OpenSTA."))
    print(st.dim(f"  Netlists, annotated netlists, cell models and Yosys logs: {os.path.relpath(BUILD, REPO)}/"))
    return 1 if bad else 0


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--input-slew", type=float, default=0.05, help="slew on primary inputs, ns (default 0.05)")
    p.add_argument("--output-load", type=float, default=0.005, help="load on primary outputs, pF (default 0.005)")
    p.add_argument("--path", nargs=2, metavar=("UNIT", "DESIGN"), help="print one critical path gate by gate")
    p.add_argument("--no-color", action="store_true")
    p.add_argument("--png", metavar="PATH", help="also save the report as a terminal-style PNG")
    args = p.parse_args()
    if args.png:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            status = report(args, Style(not args.no_color))
        text = buffer.getvalue()
        sys.stdout.write(re.sub(r"\x1b\[[0-9;]*m", "", text) if not sys.stdout.isatty() or args.no_color else text)
        from term2png import render
        w, h = render(text, args.png, title="run_synth.py: sky130 synthesis, timing and netlist simulation",
                      prompt="python synth/run_synth.py")
        print(f"\nwrote {args.png} ({w}x{h})")
        return status
    return report(args, Style(sys.stdout.isatty() and not args.no_color))


if __name__ == "__main__":
    sys.exit(main())
