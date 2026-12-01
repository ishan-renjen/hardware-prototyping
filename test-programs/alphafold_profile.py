"""Per-block timing on real traced operands: GPU vs co-sim through the plugin."""
import argparse
import glob
import os
import statistics
import time

import jax
import numpy as np
import alphafold_jax as aj
from offload import offload

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODULES = {"msa_transition": "transition", "outer_product_mean": "outer_product_mean",
           "triangle_multiplication_outgoing": "triangle_multiplication_outgoing",
           "triangle_multiplication_incoming": "triangle_multiplication_incoming",
           "pair_transition": "transition"}
CALLS_PER_RUN = 4 * 48  # each module runs once per layer per pass
GPU = jax.devices("gpu")[0]


def median_time(f, operands, repeats, warmup=2):
    for _ in range(warmup):
        out = jax.block_until_ready(f(*operands))
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        jax.block_until_ready(f(*operands))
        times.append(time.perf_counter() - start)
    return np.asarray(out), statistics.median(times)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("name")
    p.add_argument("--repeats", type=int, default=10)
    args = p.parse_args()
    trace_dir = os.path.join(REPO, "alphafold_outputs", args.name, "traces")

    print(f"{args.name}: per call, median of {args.repeats} after 2 warm-ups; real operands from {trace_dir}")
    print(f"  {'module':<34} {'layer':>5} {'GPU':>10} {'co-sim':>10} {'slowdown':>9} {'max |diff|':>11}")
    totals = {}
    for module, program in MODULES.items():
        gpu_fn = jax.jit(aj.PROGRAMS[program])
        cosim_fn = jax.jit(offload(kind="alphafold", program=program)(aj.PROGRAMS[program]))
        for path in sorted(glob.glob(os.path.join(trace_dir, f"pass*_layer*_{module}.npz"))):
            with np.load(path) as f:
                operands = [f[k] for k in f.files if k not in ("result", "reference")]
            operands = jax.device_put(operands, GPU)
            want, t_gpu = median_time(gpu_fn, operands, args.repeats)
            got, t_cosim = median_time(cosim_fn, operands, args.repeats)
            totals.setdefault(module, []).append((t_gpu, t_cosim))
            layer = int(path.split("_layer")[1][:2])
            print(f"  {module:<34} {layer:>5} {t_gpu * 1e3:7.2f} ms {t_cosim * 1e3:7.1f} ms "
                  f"{t_cosim / t_gpu:8.0f}x {np.abs(got - want).max():11.2e}")

    print(f"\n  projected over one full run ({CALLS_PER_RUN} calls per module, mean of the traced layers)")
    print(f"  {'module':<34} {'GPU':>10} {'co-sim':>10} {'share of co-sim':>16}")
    run = {m: [CALLS_PER_RUN * np.mean([t[i] for t in ts]) for i in (0, 1)] for m, ts in totals.items()}
    all_cosim = sum(c for _, c in run.values())
    for module, (g, c) in run.items():
        print(f"  {module:<34} {g:8.2f} s {c:8.1f} s {100 * c / all_cosim:15.0f}%")
    print(f"  {'total, 5 blocks':<34} {sum(g for g, _ in run.values()):8.2f} s {all_cosim:8.1f} s")


if __name__ == "__main__":
    main()
