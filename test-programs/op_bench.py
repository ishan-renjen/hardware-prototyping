"""Wall time of each co-simulated operation through JAX, next to the same operation on the CPU and GPU.

    ARITH_BACKEND=rtl python grpc-server/server.py &
    python test-programs/op_bench.py [ubiquitin] [--sizes 32 1024] [--layer 23] [--repeats 10]

Every number is one jitted JAX call, from the call until its result is ready, the median of
the timed calls after warm-ups. Three ways per operation:
  JAX CPU  the operation compiled by XLA for the CPU
  JAX GPU  the operation compiled by XLA for the GPU (operands already on the GPU)
  co-sim   the same JAX program offloaded to its device through the PJRT plugin, with the
           program and operands on the host CPU: plugin -> gRPC -> gateway -> device model
           (devices 5-7: the RTL in Icarus Verilog; device 4: the NumPy AlphaFold blocks)

1. The arithmetic units (devices 5-7) on random int32 vectors of each --sizes length.
2. The AlphaFold Evoformer blocks (device 4) on the real operands alphafold_run.py saved
   for one layer (alphafold_outputs/<name>/traces/); skipped if there are no traces.
Co-sim calls that take over a second are timed 3 times instead of --repeats.
"""
import argparse
import glob
import os
import statistics
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from offload import offload

# Full float32 matmuls on the GPU, so its results are comparable with the CPU and the device.
jax.config.update("jax_default_matmul_precision", "float32")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "timesim"))
import alphafold_jax as aj  # noqa: E402

CPU, GPU = jax.devices("cpu")[0], jax.devices("gpu")[0]
ARITH = [("add", "ripple_adder", jnp.add), ("subtract", "ripple_subtractor", jnp.subtract),
         ("multiply", "array_multiplier", jnp.multiply)]
BLOCKS = {"msa_transition": "transition", "outer_product_mean": "outer_product_mean",
          "triangle_multiplication_outgoing": "triangle_multiplication_outgoing",
          "triangle_multiplication_incoming": "triangle_multiplication_incoming",
          "pair_transition": "transition"}


def timed(f, device, operands, repeats, warmup=2):
    """(result, median seconds) of the jitted f on operands placed on device."""
    operands = jax.device_put(operands, device)
    start = time.perf_counter()
    out = jax.block_until_ready(f(*operands))  # first call: compiles
    for _ in range(warmup - 1):
        start = time.perf_counter()
        out = jax.block_until_ready(f(*operands))
    if time.perf_counter() - start > 1.0:
        repeats = min(repeats, 3)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        jax.block_until_ready(f(*operands))
        times.append(time.perf_counter() - start)
    return np.asarray(out), statistics.median(times)


def ms(t):
    return f"{t * 1e3:10.3f} ms" if t < 1 else f"{t:10.2f} s "


HEADER = (f"  {'operation':<34} {'size':>13} {'JAX CPU':>13} {'JAX GPU':>13} {'co-sim':>13}"
          f" {'vs CPU':>9} {'vs GPU':>9} {'max |diff|':>11}")


def row(name, size, fn, cosim_fn, operands, repeats):
    want, t_cpu = timed(jax.jit(fn), CPU, operands, repeats)
    gpu_out, t_gpu = timed(jax.jit(fn), GPU, operands, repeats)
    got, t_cosim = timed(jax.jit(cosim_fn), CPU, operands, repeats)
    diff = max(np.abs(got.astype(np.float64) - want).max(), np.abs(gpu_out.astype(np.float64) - want).max())
    print(f"  {name:<34} {size:>13} {ms(t_cpu)} {ms(t_gpu)} {ms(t_cosim)}"
          f" {t_cosim / t_cpu:8.0f}x {t_cosim / t_gpu:8.0f}x {diff:11.2e}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("name", nargs="?", default="ubiquitin", help="protein whose AlphaFold traces to replay")
    p.add_argument("--sizes", type=int, nargs="+", default=[32, 1024])
    p.add_argument("--layer", type=int, default=23, help="traced Evoformer layer to replay")
    p.add_argument("--repeats", type=int, default=10)
    args = p.parse_args()

    print(f"wall time per jitted call, median of {args.repeats} after warm-ups (3 for co-sim calls over 1 s);"
          f" vs CPU / vs GPU = co-sim slowdown; max |diff| = largest difference from JAX CPU")
    print(f"\n1. arithmetic units, int32 vectors (RTL when the gateway runs with ARITH_BACKEND=rtl)")
    print(HEADER)
    rng = np.random.default_rng(0)
    for n in args.sizes:
        a, b = (rng.integers(-2**31, 2**31, n, dtype=np.int64).astype(np.int32) for _ in range(2))
        for name, kind, op in ARITH:
            cosim = offload(kind=kind, program=name)(lambda x, y, op=op: op(x, y))
            row(name, f"[{n}]", op, cosim, (a, b), args.repeats)

    trace_dir = os.path.join(REPO, "alphafold_outputs", args.name, "traces")
    paths = {m: glob.glob(os.path.join(trace_dir, f"pass*_layer{args.layer:02d}_{m}.npz")) for m in BLOCKS}
    if not all(paths.values()):
        print(f"\n2. AlphaFold blocks: skipped, no layer {args.layer} traces in {trace_dir} (run alphafold_run.py)")
        return
    print(f"\n2. AlphaFold Evoformer blocks, {args.name} layer {args.layer}, real operands (f32)")
    print(HEADER)
    for module, program in BLOCKS.items():
        with np.load(sorted(paths[module])[-1]) as f:
            operands = [f[k] for k in f.files if k not in ("result", "reference")]
        act = operands[-2]  # weights, then act and mask, in wire order
        cosim = offload(kind="alphafold", program=program)(aj.PROGRAMS[program])
        row(module, "x".join(map(str, act.shape)), aj.PROGRAMS[program], cosim, operands, args.repeats)


if __name__ == "__main__":
    main()
