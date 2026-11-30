"""Runs the whole hardware test suite in order and prints a pass/fail summary.

    python test-programs/run_all.py            # gateway must be running (python grpc-server/server.py)
    python test-programs/run_all.py --quick    # skip the framework adapters and AlphaFold

Stages:
  1. gateway        grpc-server/gateway_test.py   every device model over gRPC (no plugin needed)
  2. backend        JAX sees the prototype devices
  3. scalar         adder / scaler                (proposal_test.py)
  4. vector         vector unit + vmap batching   (vector_test.py)
  5. arithmetic     ripple adder / subtractor / array multiplier (arithmetic_test.py)
  6. combined       AlphaFold pair update across arithmetic + alphafold devices (combined_test.py)
  7. haiku, torch   framework adapters on the trimul device   (needs dm-haiku / torch + torchax)
  8. alphafold      AlphaFold 2 Evoformer blocks  (needs the alphafold submodule)
A stage whose optional dependency is missing is reported as SKIP, not FAIL.
"""
import argparse
import importlib.util
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

# (name, command, modules that must import for the stage to run, part of --quick)
STAGES = [
    ("gateway", [sys.executable, "-m", "unittest", "discover", "-s",
                 os.path.join(REPO, "grpc-server"), "-p", "gateway_test.py"], ["grpc"], True),
    ("backend", [sys.executable, "test_backend.py"], ["jax"], True),
    ("scalar", [sys.executable, "proposal_test.py"], ["jax"], True),
    ("vector", [sys.executable, "vector_test.py"], ["jax"], True),
    ("arithmetic", [sys.executable, "arithmetic_test.py"], ["jax"], True),
    ("combined", [sys.executable, "combined_test.py"], ["jax"], True),
    ("haiku", [sys.executable, "haiku_test.py"], ["haiku"], False),
    ("torch", [sys.executable, "torch_test.py"], ["torch", "torchax"], False),
    ("alphafold", [sys.executable, "alphafold_blocks_test.py"], ["haiku", "ml_collections"], False),
]


def missing(modules):
    gone = [m for m in modules if importlib.util.find_spec(m) is None]
    if "ml_collections" in modules and not os.path.isfile(
            os.path.join(REPO, "alphafold", "alphafold", "model", "modules.py")):
        gone.append("alphafold submodule (git submodule update --init)")
    return gone


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="only the core stages (1-6)")
    parser.add_argument("--only", nargs="+", metavar="STAGE", help="run just these stages")
    parser.add_argument("-v", "--verbose", action="store_true", help="show each stage's output")
    args = parser.parse_args()

    results = []
    for name, cmd, needs, quick in STAGES:
        if args.only and name not in args.only:
            continue
        if args.quick and not quick:
            continue
        gone = missing(needs)
        if gone:
            results.append((name, "SKIP", f"missing {', '.join(gone)}"))
            print(f"[SKIP] {name}: missing {', '.join(gone)}", flush=True)
            continue
        start = time.time()
        proc = subprocess.run(cmd, cwd=HERE, capture_output=not args.verbose, text=True)
        status = "PASS" if proc.returncode == 0 else "FAIL"
        note = f"{time.time() - start:.1f}s"
        results.append((name, status, note))
        print(f"[{status}] {name} ({note})", flush=True)
        if status == "FAIL" and not args.verbose:
            print((proc.stdout or "") + (proc.stderr or ""), flush=True)

    print("\nsummary: " + ", ".join(f"{n}={s}" for n, s, _ in results))
    return 1 if any(s == "FAIL" for _, s, _ in results) else 0


if __name__ == "__main__":
    sys.exit(main())
