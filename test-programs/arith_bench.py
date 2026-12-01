"""Wall time of the RTL arithmetic units (devices 5-7) through the plugin, and an 8-vector proof.

    ARITH_BACKEND=rtl python grpc-server/server.py &     # devices 5-7 = rtl/ in Icarus Verilog
    python test-programs/arith_bench.py [--repeats 20]

1. For each unit, one jitted call on a random int32 vector of 32, timed three ways:
   JAX on the CPU (no co-simulation), co-simulation with the JAX program on the host (CPU),
   and co-simulation with it on the GPU. 3 warm-up calls, then the median of the timed ones.
2. 8 test vectors through each unit, printed next to JAX on the CPU.
"""
import argparse
import os
import re
import time

import jax
import jax.numpy as jnp
import numpy as np
from offload import offload

UNITS = [("add", "ripple_adder", "+", jnp.add), ("subtract", "ripple_subtractor", "-", jnp.subtract),
         ("multiply", "array_multiplier", "*", jnp.multiply)]
HW = {name: offload(kind=kind, program=name)(lambda x, y, op=op: op(x, y)) for name, kind, _, op in UNITS}
CPU = jax.devices("cpu")[0]
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def timed(fn, device, a, b, repeats, warmup=3):
    a, b = jax.device_put((a, b), device)
    f = jax.jit(fn)
    for _ in range(warmup):
        out = jax.block_until_ready(f(a, b))
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        jax.block_until_ready(f(a, b))
        times.append(time.perf_counter() - start)
    return np.asarray(out), np.array(times)


def device_compute(kind, n):
    """Per-call compute time (s) of the last n calls, from the device process's own log.

    Assumes the gateway runs on this machine and nothing else called the device meanwhile."""
    dev = next(d.id for d in jax.devices("prototype") if d.device_kind == kind)
    with open(os.path.join(REPO, "grpc-server", "logs", f"device{dev}.log")) as f:
        ms = [float(m[1]) for m in re.finditer(r" compute ([0-9.]+) ms", f.read())]
    return np.array(ms[-n:]) / 1e3


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args()

    rng = np.random.default_rng(0)
    a, b = (rng.integers(-2**31, 2**31, 32, dtype=np.int64).astype(np.int32) for _ in range(2))
    print(f"wall time per call, int32[32] operands after JIT warm-ups")
    # print("   co-sim on the host (CPU), split into the device's hardware simulation (timed by the device")
    # print("   process) and the rest: JAX, plugin, gRPC to the gateway and on to the device, (de)serialisation")
    print(f"   {'unit':<10} {'JAX CPU':>11} | {'co-sim total':>13} {'hardware sim':>13} {'remaining':>11} {'sim share':>10}")
    for name, kind, _, op in UNITS:
        want, cpu_t = timed(op, CPU, a, b, args.repeats)
        got, total = timed(HW[name], CPU, a, b, args.repeats)
        sim = device_compute(kind, args.repeats)
        assert np.array_equal(got, want), f"{name}: co-sim differs from JAX CPU"
        rest = total - sim
        print(f"   {name:<10} {np.median(cpu_t) * 1e3:8.3f} ms | {np.median(total) * 1e3:10.2f} ms "
              f"{np.median(sim) * 1e3:10.2f} ms {np.median(rest) * 1e3:8.2f} ms {100 * np.sum(sim) / np.sum(total):9.0f}%")

    pairs = np.array([(3, 4), (-7, 6), (1000, -250), (-1, 1), (2**31 - 1, 1), (-2**31, 1),
                      (65536, 65536), (-46341, 46341)], np.int64).astype(np.int32)
    a, b = jax.device_put((pairs[:, 0], pairs[:, 1]), CPU)
    hw = {name: np.asarray(jax.jit(HW[name])(a, b)) for name, *_ in UNITS}
    ref = {name: np.asarray(jax.jit(op)(a, b)) for name, _, _, op in UNITS}
    print("\ntest vectors - RTL through the plugin vs JAX on the CPU")
    header = f"   {'a':>11} {'b':>11}"
    for name, _, sym, _ in UNITS:
        header += f" | {f'a{sym}b rtl':>11} {f'a{sym}b cpu':>11}"
    print(header + " | match")
    ok = True
    for i in range(len(pairs)):
        line = f"   {a[i]:>11} {b[i]:>11}"
        match = all(hw[n][i] == ref[n][i] for n, *_ in UNITS)
        ok &= match
        for name, *_ in UNITS:
            line += f" | {hw[name][i]:>11} {ref[name][i]:>11}"
        print(line + f" | {'yes' if match else 'NO'}")
    print(f"\n{'all 24 results match JAX on the CPU' if ok else 'MISMATCHES'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
