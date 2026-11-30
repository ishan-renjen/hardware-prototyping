"""Co-simulation client for the arithmetic units (devices 5-7) over gRPC.

    python timesim/arith_cosim_client.py [HOST:PORT]      (default localhost:50051)

Lists the gateway's devices, sends int32 operands to the ripple adder, ripple
subtractor and array multiplier, and checks every result against NumPy, which
wraps on overflow exactly as int32 does in JAX. Ends with AlphaFold's
relative-position feature (residue_index[i] - residue_index[j]) computed on the
subtractor in one broadcast call. Exits non-zero on any mismatch.
"""
import os
import sys

import grpc
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "grpc-server"))
import server  # noqa: E402
import unary_sim_pb2 as pb  # noqa: E402
import unary_sim_pb2_grpc as pb_grpc  # noqa: E402

CASES = [
    (5, "jit_add", 2**31 - 1, 1, "INT32_MAX + 1 wraps to INT32_MIN"),
    (5, "jit_add", -1, 1, "-1 + 1: carry ripples through all 32 bits"),
    (6, "jit_subtract", -2**31, 1, "INT32_MIN - 1 wraps to INT32_MAX"),
    (6, "jit_subtract", 12, 3, "relpos 12 - 3 (combined_test.py)"),
    (7, "jit_multiply", 65536, 65536, "65536 * 65536 = 2^32 wraps to 0"),
    (7, "jit_multiply", -7, 6, "signed multiply"),
]


def main():
    target = sys.argv[1] if len(sys.argv) > 1 else "localhost:50051"
    stub = pb_grpc.SimulatorStub(grpc.insecure_channel(target))
    print(f"client: ListDevices -> {target}")
    for d in stub.ListDevices(pb.ListDevicesRequest()).devices:
        print(f"  device {d.id}  {d.kind:<18} {', '.join(d.modules)}")

    seq = {}

    def call(device, module, *xs):
        s = seq.get(device, 0)
        seq[device] = s + 1
        response = stub.Execute(pb.ExecuteRequest(
            module=module, device=device, seq=s, inputs=[server.encode(np.asarray(x)) for x in xs]))
        return server.decode(response.outputs[0])

    print("\nclient: Execute on the arithmetic units (int32; results wrap like JAX)")
    print(f"  {'device':<8} {'module':<13} {'a':>12}   {'b':>6}    {'result':>12}  check  what it tests")
    ok = True
    with np.errstate(over="ignore"):
        for device, module, a, b, label in CASES:
            a, b = np.int32(a), np.int32(b)
            got = call(device, module, a, b)
            want = {"jit_add": a + b, "jit_subtract": a - b, "jit_multiply": a * b}[module]
            good = bool(got == want)
            ok &= good
            print(f"  {device:<8} {module:<13} {int(a):>12} , {int(b):>6} -> {int(got):>12}  "
                  f"{'ok' if good else 'FAIL':5}  {label}")

    idx = np.array([1, 2, 4, 5, 7], np.int32)  # residue numbers with gaps, as in a real chain
    relpos = call(6, "jit_subtract", idx[:, None], idx[None, :])
    good = np.array_equal(relpos, idx[:, None] - idx[None, :])
    ok &= good
    print(f"\n  device 6 jit_subtract, one broadcast call: residue_index[i] - residue_index[j] "
          f"for residue_index = {idx.tolist()} ({'ok' if good else 'FAIL'})")
    for row in relpos:
        print("    " + " ".join(f"{v:3d}" for v in row))
    print(f"\nclient: {'all results match NumPy' if ok else 'MISMATCHES against NumPy'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
