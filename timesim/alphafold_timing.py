"""Client-side timing of an AlphaFold Evoformer run: JAX on the CPU vs the co-simulation.

    python timesim/alphafold_timing.py                     # ubiquitin, 4 passes x 48 layers (~5 min)
    python timesim/alphafold_timing.py --quick             # 1 pass x 4 layers (~15 s)
    python timesim/alphafold_timing.py --png timing.png    # also save a terminal-style PNG

Runs the same workload, all nine Evoformer modules of every layer of every recycling pass,
four ways and times each one on the client:
  A  JAX alone on the CPU: the whole Evoformer compiled as one XLA program (no hardware);
     also timed with only the attention modules, and with only the five offloaded blocks
  B  the co-simulation: attention in JAX on the host, the five blocks sent to the gateway
     over gRPC (started here on a free port, or --gateway HOST:PORT), every client-side
     stage timed separately: encode, round trip, decode, residual update, JAX check
  C  the same pipeline with the device models called in-process: B minus C is what the
     gRPC transport costs
  D  a projection for the modelled hardware: the host's attention time from A plus the
     five blocks' time from the cycle model in alphafold_timesim.py
Uses random weights (the timing does not depend on their values). Covers the main
Evoformer stack only: not the MSA search, feature processing, extra-MSA stack or
structure module of a full AlphaFold run.
"""
import argparse
import contextlib
import io
import os
import re
import socket
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "grpc-server"))
sys.path.insert(0, HERE)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import alphafold_blocks  # noqa: E402
import alphafold_jax as aj  # noqa: E402
from alphafold_timesim import (BLOCKS, C_M, C_Z, NUM_LAYERS, block_cost,  # noqa: E402
                               hardware_from_timesim, protein_size, weight_shapes)
from arith_jax import RULE, Style, heading, legend  # noqa: E402

CPU = jax.devices("cpu")[0]
DEVICE_MODELS = {
    "transition": alphafold_blocks.transition,
    "outer_product_mean": alphafold_blocks.outer_product_mean,
    "triangle_multiplication_outgoing": alphafold_blocks.triangle_multiplication("ikc,jkc->ijc"),
    "triangle_multiplication_incoming": alphafold_blocks.triangle_multiplication("kjc,kic->ijc"),
}
ATTN = list(aj.ATTENTION)
ORDER = [ATTN[0], ATTN[1], BLOCKS[0][0], BLOCKS[1][0], BLOCKS[2][0], BLOCKS[3][0], ATTN[2], ATTN[3],
         BLOCKS[4][0]]  # AlphaFold's EvoformerIteration order
PROGRAM = {m: p for m, p, _ in BLOCKS}


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def fmt(s):
    if s >= 100:
        return f"{s:7.0f} s "
    if s >= 1:
        return f"{s:7.2f} s "
    if s >= 1e-3:
        return f"{s * 1e3:7.1f} ms"
    return f"{s * 1e6:7.0f} us"


# --------------------------------------------------------------------------- weights
def init_weights(layers, seed=0):
    """Random weights for every module, stacked over layers: {module: list or dict of [L, ...]}."""
    rng = np.random.default_rng(seed)

    def draw(name, shape, last_layer=False):
        full = (layers, *shape)
        if "scale" in name:
            return np.ones(full, np.float32)
        if "offset" in name or "bias" in name or name == "output_b":
            return np.zeros(full, np.float32)
        fan_in = int(np.prod(shape[:-1])) if len(shape) > 1 else shape[0]
        w = rng.standard_normal(full, dtype=np.float32) / np.float32(np.sqrt(fan_in))
        return w * np.float32(0.1) if last_layer else w

    weights = {}
    for module, program, _ in BLOCKS:
        c = C_M if module in ("msa_transition", "outer_product_mean") else C_Z
        weights[module] = [draw(n, s, n in ("transition2_weights", "output_projection_weights", "output_w"))
                           for n, s in weight_shapes(program, c).items()]
    for name in ATTN:
        weights[name] = {n: draw(n, s, n == "out") for n, s in aj.attention_weight_shapes(name).items()}
    return weights


def layer_slice(weights, layer):
    return jax.tree.map(lambda x: x[layer], weights)


# ---------------------------------------------------------------------- JAX alone
def evoformer_layer(msa, pair, w, masks, attention=True, blocks=True):
    msa_mask, pair_mask = masks
    P = aj.PROGRAMS
    if attention:
        msa = msa + aj.msa_row_attention_with_pair_bias(msa, pair, w[ATTN[0]])
        msa = msa + aj.msa_column_attention(msa, w[ATTN[1]])
    if blocks:
        msa = msa + P["transition"](*w["msa_transition"], msa, msa_mask)
        pair = pair + P["outer_product_mean"](*w["outer_product_mean"], msa, msa_mask)
        pair = pair + P["triangle_multiplication_outgoing"](*w["triangle_multiplication_outgoing"], pair, pair_mask)
        pair = pair + P["triangle_multiplication_incoming"](*w["triangle_multiplication_incoming"], pair, pair_mask)
    if attention:
        pair = pair + aj.triangle_attention(pair, w[ATTN[2]], ending=False)
        pair = pair + aj.triangle_attention(pair, w[ATTN[3]], ending=True)
    if blocks:
        pair = pair + P["transition"](*w["pair_transition"], pair, pair_mask)
    return msa, pair


def time_jax(weights, msa, pair, masks, passes, attention, blocks):
    """(compile s, run s, msa, pair) for the whole stack compiled as one program."""
    def stack(msa, pair, w):
        def body(carry, w_layer):
            return evoformer_layer(*carry, w_layer, masks, attention, blocks), None
        (msa, pair), _ = jax.lax.scan(body, (msa, pair), w)
        return msa, pair

    with jax.default_device(CPU):
        start = time.perf_counter()
        compiled = jax.jit(stack).lower(msa, pair, weights).compile()
        compile_s = time.perf_counter() - start
        start = time.perf_counter()
        for _ in range(passes):
            msa, pair = compiled(msa, pair, weights)
        jax.block_until_ready((msa, pair))
        return compile_s, time.perf_counter() - start, msa, pair


# ------------------------------------------------------------------ co-simulation
class Pipeline:
    """Attention in JAX on the host, the five blocks on a device (gRPC or in-process)."""

    def __init__(self, weights, msa, pair, masks, stub=None, check=False):
        self.weights, self.masks, self.stub, self.check = weights, masks, stub, check
        self.msa, self.pair = np.asarray(msa), np.asarray(pair)
        self.t = {k: 0.0 for k in ("attention", "encode", "round trip", "decode", "device compute",
                                   "residual update", "JAX check")}
        self.bytes_sent = self.bytes_received = self.calls = 0
        self.per_block = {m: [0, 0.0, 0, 0.0] for m, _, _ in BLOCKS}  # calls, call s, bytes, JAX check s
        self.worst_diff = 0.0
        self.seq = 0
        with jax.default_device(CPU):
            ex = layer_slice(weights, 0)
            self.attn = {
                ATTN[0]: jax.jit(aj.msa_row_attention_with_pair_bias).lower(self.msa, self.pair, ex[ATTN[0]]).compile(),
                ATTN[1]: jax.jit(aj.msa_column_attention).lower(self.msa, ex[ATTN[1]]).compile(),
                ATTN[2]: jax.jit(lambda p, w: aj.triangle_attention(p, w, False)).lower(self.pair, ex[ATTN[2]]).compile(),
                ATTN[3]: jax.jit(lambda p, w: aj.triangle_attention(p, w, True)).lower(self.pair, ex[ATTN[3]]).compile(),
            }
            self.ref = {}
            if check:
                for m, program, _ in BLOCKS:
                    act, mask = self._operand(m)
                    self.ref[m] = jax.jit(aj.PROGRAMS[program]).lower(*ex[m], act, mask).compile()

    def _operand(self, module):
        reads_msa = module in ("msa_transition", "outer_product_mean")
        return (self.msa, self.masks[0]) if reads_msa else (self.pair, self.masks[1])

    def _attention(self, name, w):
        start = time.perf_counter()
        if name == ATTN[0]:
            self.msa = self.msa + np.asarray(self.attn[name](self.msa, self.pair, w))
        elif name == ATTN[1]:
            self.msa = self.msa + np.asarray(self.attn[name](self.msa, w))
        else:
            self.pair = self.pair + np.asarray(self.attn[name](self.pair, w))
        self.t["attention"] += time.perf_counter() - start

    def _block(self, module, w):
        import server
        import unary_sim_pb2 as pb
        program = PROGRAM[module]
        act, mask = self._operand(module)
        operands = [*w, act, mask]
        call_start = time.perf_counter()
        if self.stub is not None:
            t0 = time.perf_counter()
            request = pb.ExecuteRequest(module=f"jit_{program}", device=4, seq=self.seq,
                                        inputs=[server.encode(x) for x in operands])
            t1 = time.perf_counter()
            response = self.stub.Execute(request)
            t2 = time.perf_counter()
            out = server.decode(response.outputs[0])
            t3 = time.perf_counter()
            self.t["encode"] += t1 - t0
            self.t["round trip"] += t2 - t1
            self.t["decode"] += t3 - t2
            moved = request.ByteSize() + response.ByteSize()
            self.bytes_sent += request.ByteSize()
            self.bytes_received += response.ByteSize()
        else:
            t0 = time.perf_counter()
            out = DEVICE_MODELS[program](*operands)
            self.t["device compute"] += time.perf_counter() - t0
            moved = 0
        self.seq += 1
        self.calls += 1
        stats = self.per_block[module]
        stats[0] += 1
        stats[1] += time.perf_counter() - call_start
        stats[2] += moved
        if self.check:
            t0 = time.perf_counter()
            want = np.asarray(self.ref[module](*operands))
            self.worst_diff = max(self.worst_diff, float(np.max(np.abs(want - out))))
            self.t["JAX check"] += time.perf_counter() - t0
            stats[3] += time.perf_counter() - t0
        t0 = time.perf_counter()
        if module == "msa_transition":
            self.msa = self.msa + out
        else:
            self.pair = self.pair + out
        self.t["residual update"] += time.perf_counter() - t0

    def run(self, passes, layers, label):
        start = time.perf_counter()
        for p in range(passes):
            for layer in range(layers):
                w = layer_slice(self.weights, layer)
                for module in ORDER:
                    if module in ATTN:
                        self._attention(module, w[module])
                    else:
                        self._block(module, w[module])
            log(f"  {label}: pass {p + 1}/{passes} done ({time.perf_counter() - start:.0f} s)")
        return time.perf_counter() - start


def start_gateway():
    from cosim_demo import free_port
    port = free_port()
    code = f"import logging, server\nlogging.basicConfig(level=logging.INFO)\nserver.serve(port={port})\n"
    proc = subprocess.Popen([sys.executable, "-c", code], cwd=os.path.join(REPO, "grpc-server"),
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 30
    while time.time() < deadline:  # ready once the port accepts connections
        if proc.poll() is not None:
            raise RuntimeError("gateway exited during start-up")
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return proc, f"localhost:{port}"
        time.sleep(0.1)
    proc.terminate()
    raise RuntimeError("gateway did not start within 30 s")


# ------------------------------------------------------------------------ report
def report(args, st):
    n_res, n_seq, source = protein_size(args.name, args.sequence, None, args.msa_depth)
    passes, layers = args.num_recycle + 1, args.layers
    calls = passes * layers * len(BLOCKS)
    rng = np.random.default_rng(1)
    msa0 = rng.standard_normal((n_seq, n_res, C_M), dtype=np.float32)
    pair0 = rng.standard_normal((n_res, n_res, C_Z), dtype=np.float32) * np.float32(0.1)
    masks = (np.ones((n_seq, n_res), np.float32), np.ones((n_res, n_res), np.float32))
    log(f"building random weights for {layers} layers ...")
    weights = init_weights(layers)
    weights_dev = jax.device_put(weights, CPU)
    weight_mb = sum(x.nbytes for x in jax.tree.leaves(weights)) / 2**20

    print(st.bold("Client-side timing: AlphaFold Evoformer, JAX on the CPU vs the hardware co-simulation"))
    print(f"Protein {args.name}: {n_res} residues, MSA depth {n_seq} ({source}).")
    print(f"Workload: {passes} pass{'es' if passes > 1 else ''} x {layers} Evoformer layers x 9 modules "
          f"(4 attention modules on the host, 5 blocks offloaded = {calls} device calls).")
    print(f"Random weights, {weight_mb:.0f} MB. Main Evoformer stack only (no MSA search, extra-MSA stack "
          f"or structure module).")

    # A: JAX alone
    log("A: JAX on the CPU (3 compiled programs) ...")
    a_full = time_jax(weights_dev, msa0, pair0, masks, passes, True, True)
    a_attn = time_jax(weights_dev, msa0, pair0, masks, passes, True, False)
    a_blocks = time_jax(weights_dev, msa0, pair0, masks, passes, False, True)

    # B: co-simulation over gRPC
    gateway = None
    target = args.gateway
    if not target:
        log("B: starting the gateway ...")
        gateway, target = start_gateway()
    try:
        import grpc
        import unary_sim_pb2_grpc as pb_grpc
        channel = grpc.insecure_channel(target, options=[("grpc.max_send_message_length", -1),
                                                         ("grpc.max_receive_message_length", -1)])
        log(f"B: co-simulation over gRPC to {target} ...")
        b = Pipeline(weights, msa0, pair0, masks, stub=pb_grpc.SimulatorStub(channel), check=not args.no_check)
        b_total = b.run(passes, layers, "B")
    finally:
        if gateway:
            gateway.terminate()
            gateway.wait(timeout=10)

    # C: same pipeline, device models in-process
    log("C: same pipeline with the device models in-process ...")
    c = Pipeline(weights, msa0, pair0, masks, stub=None, check=False)
    c_total = c.run(passes, layers, "C")

    # D: projection on the modelled hardware
    hw = hardware_from_timesim(args.lanes, 16.0, 10.0, False)
    hw_blocks = 0.0
    for p in range(passes):
        for module, _, _ in BLOCKS:
            compute, xfer = hw.step_time(block_cost(module, n_res, n_seq), p == 0)
            hw_blocks += (compute + xfer) * layers
    host_attn = a_attn[1]
    d_total = host_attn + hw_blocks

    b_check = b.t["JAX check"]
    b_pipeline = b_total - b_check  # comparable with C, which has no check
    base = a_full[1]

    heading(st, 1, "End-to-end time for the whole Evoformer, four ways")
    legend(st, [
        ("wall time", "real time on this Mac from the first module to the last (JAX compile time excluded)"),
        ("vs JAX", "compared with JAX alone on the CPU (row A); the two 'of which' rows are A's parts"),
        ("A", "JAX alone: the whole Evoformer as one compiled program, no hardware involved"),
        ("B", "co-simulation: attention in JAX on the host, the 5 blocks sent to the gateway over gRPC"),
        ("C", "the same as B with the device models called directly, so no gRPC: B - C = gRPC cost"),
        ("D", "projection for the modelled hardware: A's host attention time + cycle-model block time"),
    ])
    print(f"  {'':2} {'how it ran':<62} {'wall time':>10}  vs JAX")
    rows = [
        ("A", "JAX on the CPU, whole Evoformer", base, None),
        ("", "  of which the 4 attention modules (stay on the host)", a_attn[1], "part"),
        ("", "  of which the 5 offloadable blocks", a_blocks[1], "part"),
        ("B", "co-simulation over gRPC (without the JAX check)", b_pipeline, None),
        ("", "  with offload's JAX check on every call", b_total, None),
        ("C", "same pipeline, device models in-process (no gRPC)", c_total, None),
        ("D", f"projected: host attention + blocks on the {hw.lanes}-lane hardware", d_total, None),
    ]
    for tag, label, secs, kind in rows:
        ratio = secs / base
        if kind == "part":
            rel = f"{100 * secs / (a_attn[1] + a_blocks[1]):4.0f}% of A"
        elif abs(ratio - 1) < 0.005:
            rel = "1.0x"
        else:
            rel = f"{ratio:.1f}x slower" if ratio > 1 else f"{1 / ratio:.1f}x faster"
        print(f"  {tag:2} {label:<62} {fmt(secs):>10}  {rel}")
    print(st.dim(f"\n  JAX compile time (excluded above): whole Evoformer {a_full[0]:.1f} s, "
                 f"attention only {a_attn[0]:.1f} s, blocks only {a_blocks[0]:.1f} s"))

    heading(st, 2, f"Where the co-simulation's time goes on the client (row B, {calls} device calls)")
    legend(st, [
        ("stage", "one step of every Evoformer layer, in the order the client does them"),
        ("total", "time spent in that stage over the whole run"),
        ("per call", "average per device call (attention: per layer, all 4 modules)"),
        ("share", "fraction of the co-simulation's wall time"),
    ])
    stages = [
        ("attention in JAX (host)", b.t["attention"], "4 modules per layer, compiled once"),
        ("encode operands", b.t["encode"], "numpy arrays -> protobuf message"),
        ("gRPC round trip", b.t["round trip"], "send, gateway decodes + computes + encodes, receive"),
        ("decode result", b.t["decode"], "protobuf -> numpy array"),
        ("residual update", b.t["residual update"], "add the block's result to the MSA / pair"),
        ("JAX check", b_check, f"offload(check=True): worst |device - JAX| {b.worst_diff:.1e}"),
    ]
    other = b_total - sum(s for _, s, _ in stages)
    stages.append(("other (Python, weights)", other, "loop, slicing weights per layer"))
    print(f"  {'stage':<26} {'total':>10} {'per call':>10} {'share':>6}  what happens")
    for name, secs, what in stages:
        per = secs / (passes * layers) if name.startswith("attention") else secs / calls
        print(f"  {name:<26} {fmt(secs):>10} {fmt(per):>10} {100 * secs / b_total:5.1f}%  {what}")
    print(f"  {'total':<26} {fmt(b_total):>10}")
    gateway_cost = b.t["round trip"] + b.t["encode"] + b.t["decode"] - c.t["device compute"]
    print(f"\n  inside the round trip: device compute {fmt(c.t['device compute']).strip()} (measured in row C), "
          f"so gRPC + serialisation costs {fmt(gateway_cost).strip()}")
    print(f"  data moved: {b.bytes_sent / 2**30:.2f} GB sent, {b.bytes_received / 2**30:.2f} GB received "
          f"({(b.bytes_sent + b.bytes_received) / 2**20 / max(b.t['round trip'], 1e-9):.0f} MB/s over the round trips)")

    heading(st, 3, "Per block, one call: gRPC co-simulation vs JAX on the CPU vs the modelled hardware")
    legend(st, [
        ("gRPC call", "average client-side time per call: encode + round trip + decode (row B)"),
        ("JAX (CPU)", "JAX computing the same call on the CPU (offload's check in row B)"),
        ("hardware", "the cycle model's estimate for the same call (compute + transfer)"),
        ("MB/call", "request + response size on the wire"),
    ])
    print(f"  {'block':<34} {'calls':>5} {'gRPC call':>10} {'JAX (CPU)':>10} {'hardware':>10} {'MB/call':>8}")
    for module, _, _ in BLOCKS:
        n_calls, secs, moved, check_s = b.per_block[module]
        compute, xfer = hw.step_time(block_cost(module, n_res, n_seq), False)
        jax_col = fmt(check_s / n_calls) if b.check else "-"
        print(f"  {module:<34} {n_calls:5d} {fmt(secs / n_calls):>10} {jax_col:>10} {fmt(compute + xfer):>10} "
              f"{moved / n_calls / 2**20:8.1f}")

    heading(st, 4, "Summary")
    attn_share = 100 * a_attn[1] / (a_attn[1] + a_blocks[1])
    print(f"  JAX alone runs the whole Evoformer in {fmt(base).strip()}; attention is {attn_share:.0f}% of the "
          f"work and stays on the host.")
    print(f"  The co-simulation takes {fmt(b_pipeline).strip()} ({b_pipeline / base:.1f}x JAX), "
          f"{fmt(b_total).strip()} with the JAX check; gRPC adds {fmt(gateway_cost).strip()}.")
    print(f"  On the modelled hardware the same run would take about {fmt(d_total).strip()} "
          f"({'%.1fx faster' % (base / d_total) if d_total < base else '%.1fx slower' % (d_total / base)} "
          f"than JAX alone): host attention {fmt(host_attn).strip()} + blocks {fmt(hw_blocks).strip()}.")
    print(st.dim("  Wall times are for this machine; the projection uses the cycle model's estimate, not a "
                 "measurement."))
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__.split("\n\n", 1)[1])
    p.add_argument("name", nargs="?", default="ubiquitin")
    p.add_argument("--sequence")
    p.add_argument("--msa-depth", type=int)
    p.add_argument("--num-recycle", type=int, default=3)
    p.add_argument("--layers", type=int, default=NUM_LAYERS)
    p.add_argument("--lanes", type=int, default=1024, help="MAC lanes in the modelled hardware")
    p.add_argument("--quick", action="store_true", help="1 pass x 4 layers")
    p.add_argument("--gateway", metavar="HOST:PORT", help="use a running gateway instead of starting one")
    p.add_argument("--no-check", action="store_true", help="skip offload's JAX check in row B")
    p.add_argument("--no-color", action="store_true")
    p.add_argument("--png", metavar="PATH", help="also save the report as a terminal-style PNG")
    args = p.parse_args()
    if args.quick:
        args.num_recycle, args.layers = 0, 4
    if args.png:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            status = report(args, Style(not args.no_color))
        text = buffer.getvalue()
        sys.stdout.write(text if sys.stdout.isatty() and not args.no_color else re.sub(r"\x1b\[[0-9;]*m", "", text))
        from term2png import render
        flags = " --quick" if args.quick else ""
        w, h = render(text, args.png, title="alphafold_timing.py: client-side timing",
                      prompt=f"python timesim/alphafold_timing.py {args.name}{flags}")
        print(f"\nwrote {args.png} ({w}x{h})")
        return status
    return report(args, Style(sys.stdout.isatty() and not args.no_color))


if __name__ == "__main__":
    sys.exit(main())
