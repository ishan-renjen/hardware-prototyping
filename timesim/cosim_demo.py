"""Runs the whole hardware co-simulation and writes one annotated transcript.

    python timesim/cosim_demo.py                 # full AlphaFold run (960 steps, a few minutes)
    python timesim/cosim_demo.py --quick         # 2 Evoformer layers instead of 4 x 48
    python timesim/cosim_demo.py --out my.txt

Stages, each with a note on what it shows and how to read it:
  1. gate-level RTL timing simulation of the arithmetic units (Icarus Verilog)
  2. the gateway (simulated hardware) starts on a free port, logging every call
  3. client: the arithmetic units (devices 5-7) over gRPC
  4. the JAX side of the arithmetic units, checked against the gateway and the RTL
  5. client: the AlphaFold Evoformer blocks (device 4) over gRPC, with the JAX side
  6. the gateway's own log of every call it served
Output goes to the terminal and to the transcript file (default
timesim/cosim_output.txt). Exits non-zero if any stage fails.
"""
import argparse
import os
import socket
import subprocess
import sys
import textwrap
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PY = sys.executable

NOTES = {
    "rtl": """\
WHAT THIS SHOWS
  The adder, subtractor and multiplier (devices 5-7) built gate by gate in Verilog, every
  gate with a small delay, simulated in Icarus Verilog. Each test value is applied to all
  three units at once, the outputs are checked against the Python models the gateway
  serves (grpc-server/arithmetic_units.py), and the time each output takes to settle is
  measured. The test values are the same int32 cases grpc-server/gateway_test.py uses.
HOW TO READ IT
  vectors / mismatches  how many test values ran, and how many gave a wrong answer (want 0)
  worst settle          longest time that unit's output took to stop changing
  max clock             fastest clock the unit could run at (1 / worst settle)
  mean changes          average number of times the output flickered before settling
                        (1 = straight to the answer; more = glitches while carries ripple)
  worst vector          the inputs, in hex, that were slowest""",
    "gateway": """\
WHAT THIS SHOWS
  The gateway is the "hardware": a gRPC server (grpc-server/server.py) hosting 8 simulated
  devices. It runs as its own process for the rest of this transcript; the clients below
  talk to it over the network, exactly as JAX does through the PJRT plugin on Linux.
  Its log of each call is printed at the end (stage 6).""",
    "arith": """\
WHAT THIS SHOWS
  A client asks the gateway which devices it has (ListDevices), then sends int32 numbers
  to the ripple adder (device 5), ripple subtractor (6) and array multiplier (7) and checks
  each answer against NumPy.
HOW TO READ IT
  device list   all 8 devices: 0-4 from the alphafold branch, 5-7 from the arithmetic branch
  a , b -> result
                the two numbers sent and the answer the device returned. 32-bit integers
                wrap around on overflow (2147483647 + 1 -> -2147483648), as they do in JAX.
  check         ok = matches NumPy exactly
  the 5x5 grid  AlphaFold's relative-position feature: for residues numbered 1,2,4,5,7,
                entry (i, j) is residue_number[i] - residue_number[j], computed by the
                subtractor in a single call""",
    "arith_jax": """\
WHAT THIS SHOWS
  The JAX side of the same three units: the program JAX builds for each one, then every
  RTL test value checked three ways (JAX on the CPU, the gateway over gRPC, the gate-level
  Verilog from stage 1). The script prints its own guide to reading it, below.""",
    "alphafold": """\
WHAT THIS SHOWS
  A client plays AlphaFold's Evoformer for ubiquitin (76 residues). Each timestep is one
  call to device 4: one of the 5 blocks, in one layer of one recycling pass. For each
  step it sends the operands over gRPC, gets the device's result back, checks it against
  the same block computed by JAX on the CPU (what offload(check=True) does), and adds the
  estimated time the step would take on real hardware.
HOW TO READ THE HEADER
  hardware        the modelled accelerator: 1024 multiply-add units, clocked from the
                  settle times in stage 1 (one multiply-add = multiplier + adder settle)
  JAX side        for each block: the XLA module JAX builds (the name the gateway receives),
                  the operands sent in order with their shapes, and the result shape
HOW TO READ EACH STEP (one line per device call)
  step            call number                 hw time    running total of estimated hardware time
  pass, layer     where in AlphaFold          block      which of the 5 Evoformer blocks
  act             shape of the main input     GMAC       billions of multiply-adds in this step
  compute         estimated hardware compute  transfer   estimated time to send the data
  rep, rms        which representation was updated (MSA or pair) and its typical size
  update          typical size of this step's change to it
  host            real time for the round trip to the gateway and back
  jax cpu         real time JAX took to compute the same block on the CPU
  |dev-jax|       largest difference between the device's answer and JAX's
  check           ok = within AlphaFold's tolerance (1e-3)
  The runs use random weights and skip attention, so they test the data path and the
  numbers, not a real structure.""",
    "log": """\
WHAT THIS SHOWS
  The gateway's own view: one line per call it served, with the time, the device, that
  device's call counter (seq) and the program run. Calls from stages 3, 4 and 5 appear in the
  same order the clients sent them.""",
}


class Tee:
    def __init__(self, path):
        self.file = open(path, "w")

    def write(self, text):
        sys.stdout.write(text)
        sys.stdout.flush()
        self.file.write(text)

    def close(self):
        self.file.close()


def banner(out, number, title):
    out.write("\n" + "=" * 100 + "\n")
    out.write(f" {number}. {title}\n")
    out.write("=" * 100 + "\n")


def note(out, key):
    out.write(NOTES[key] + "\n")
    out.write("-" * 100 + "\n")


def run(out, cmd, label):
    out.write(f"$ {' '.join(os.path.relpath(c, REPO) if c.startswith(REPO) else c for c in cmd)}\n")
    start = time.time()
    proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            env={**os.environ, "PYTHONUNBUFFERED": "1"})
    for line in proc.stdout:
        out.write(line)
    proc.wait()
    out.write(f"[{label}: exit {proc.returncode}, {time.time() - start:.1f} s]\n")
    return proc.returncode == 0


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="2 Evoformer layers instead of the full 960 steps")
    parser.add_argument("--out", default=os.path.join(HERE, "cosim_output.txt"), help="transcript file")
    args = parser.parse_args()

    out = Tee(args.out)
    results = {}
    out.write(f"Hardware co-simulation transcript, {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    out.write(textwrap.dedent("""\
        Six stages: (1) gate-level timing of the arithmetic units, (2) start the simulated
        hardware (gateway), (3) a client driving the arithmetic units, (4) the JAX side of the
        arithmetic units checked against the gateway and the RTL, (5) a client driving the
        AlphaFold blocks with JAX checking every result, (6) the gateway's own log.
        """))

    banner(out, 1, "RTL timing simulation of the arithmetic units (Icarus Verilog)")
    note(out, "rtl")
    results["1 RTL timing"] = run(out, [PY, os.path.join(HERE, "run_timesim.py")], "rtl timesim")

    banner(out, 2, "Gateway: the simulated hardware, as a separate process")
    note(out, "gateway")
    port = free_port()
    log_path = os.path.join(HERE, "build", "gateway.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    gateway_code = ("import logging, server\n"
                    "logging.basicConfig(level=logging.DEBUG, datefmt='%H:%M:%S',\n"
                    "    format='%(asctime)s.%(msecs)03d %(name)s %(levelname)s %(message)s')\n"
                    f"server.serve(port={port})\n")
    log_file = open(log_path, "w")
    gateway = subprocess.Popen([PY, "-c", gateway_code], cwd=os.path.join(REPO, "grpc-server"),
                               stdout=log_file, stderr=subprocess.STDOUT)
    target = f"localhost:{port}"
    for _ in range(100):
        with open(log_path) as f:
            if "listening" in f.read():
                break
        if gateway.poll() is not None:
            break
        time.sleep(0.1)
    started = gateway.poll() is None
    out.write(f"$ (cd grpc-server && python server.py on port {port}, logging every call)\n")
    out.write(f"gateway pid {gateway.pid}: {'listening on ' + target if started else 'FAILED to start'}\n")
    results["2 gateway"] = started

    try:
        if started:
            banner(out, 3, "Co-simulation client: arithmetic units (devices 5-7) over gRPC")
            note(out, "arith")
            results["3 arithmetic client"] = run(
                out, [PY, os.path.join(HERE, "arith_cosim_client.py"), target], "arithmetic client")

            banner(out, 4, "JAX side of the RTL arithmetic units: JAX vs gateway vs Verilog")
            note(out, "arith_jax")
            results["4 arithmetic JAX side"] = run(
                out, [PY, os.path.join(HERE, "arith_jax.py"), "--gateway", target], "arithmetic JAX side")

            banner(out, 5, "Co-simulation client: AlphaFold Evoformer blocks (device 4) over gRPC, with the JAX side")
            note(out, "alphafold")
            size = ["--num-recycle", "0", "--layers", "2"] if args.quick else []
            results["5 AlphaFold client"] = run(
                out, [PY, os.path.join(HERE, "alphafold_timesim.py"), "ubiquitin", "--jax",
                      "--gateway", target, *size], "alphafold client")
    finally:
        gateway.terminate()
        gateway.wait(timeout=10)
        log_file.close()

    banner(out, 6, "Gateway log: every call the simulated hardware served")
    note(out, "log")
    with open(log_path) as f:
        lines = f.read().splitlines()
    for line in lines:
        out.write(line + "\n")
    calls = sum(" DEBUG device " in line for line in lines)
    out.write(f"[{calls} calls served; full log in {os.path.relpath(log_path, REPO)}]\n")

    banner(out, 7, "Summary")
    for stage, ok in results.items():
        out.write(f"  {'PASS' if ok else 'FAIL'}  {stage}\n")
    out.write(f"\ntranscript written to {os.path.relpath(args.out, REPO)}\n")
    out.close()
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
