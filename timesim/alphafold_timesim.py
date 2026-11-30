"""Terminal time simulation of an AlphaFold 2 protein run on the hardware.

Each timestep is one device call: one Evoformer block (msa_transition,
outer_product_mean, triangle_multiplication_outgoing/incoming, pair_transition)
of one layer of one recycling pass, in the order AlphaFold makes them, i.e. the
960 calls of a full alphafold_run.py run (4 passes x 48 layers x 5 blocks).

For every step it prints the simulated hardware time: a cycle model of a MAC
array built from the arithmetic units, clocked by the gate-level timing
simulation (timesim/run_timesim.py: one MAC = array multiplier settle + ripple
adder settle), plus the time to move the call's operands over the link.

    python timesim/alphafold_timesim.py ubiquitin                  # model only, any machine
    python timesim/alphafold_timesim.py ubiquitin --execute        # also run each block
    python timesim/alphafold_timesim.py ubiquitin --jax            # ... and show the JAX side
    python timesim/alphafold_timesim.py myprot --sequence MKT...    # any sequence
    python test-programs/alphafold_run.py ubiquitin --timesim       # live, during a real run

--execute pushes data through the gateway's AlphaFold block models
(grpc-server/alphafold_blocks.py) step by step, in-process or over gRPC with
--gateway, and shows the MSA and pair representations changing at every step.
It uses random weights and skips the attention modules (they stay on the host in
the real run), so it shows the dataflow and real per-call compute, not a
structure. The structure and pLDDT come from alphafold_run.py with real weights.

The hardware numbers are an estimate from a simple model (stated in the header),
not a cycle-accurate simulation of a real accelerator.
"""
import argparse
import csv
import inspect
import math
import os
import sys
import time
from dataclasses import dataclass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "grpc-server"))

NUM_LAYERS = 48
# AlphaFold 2 model_3 Evoformer sizes (alphafold/model/config.py).
C_M, C_Z, C_OPM, C_TRI, FACTOR, MAX_MSA = 256, 128, 32, 128, 4, 512
SEQUENCES = {
    "ubiquitin": "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
}
# (Haiku module, device program, representation it reads and updates), in call order.
BLOCKS = [
    ("msa_transition", "transition", "msa"),
    ("outer_product_mean", "outer_product_mean", "msa->pair"),
    ("triangle_multiplication_outgoing", "triangle_multiplication_outgoing", "pair"),
    ("triangle_multiplication_incoming", "triangle_multiplication_incoming", "pair"),
    ("pair_transition", "transition", "pair"),
]
BLOCK_NAMES = [b[0] for b in BLOCKS]


# ----------------------------------------------------------------- operand shapes
def weight_shapes(program, c):
    """Weight operands of a block, in wire order (sorted by name), as {name: shape}."""
    if program == "transition":
        h = FACTOR * c
        return {"input_layer_norm_offset": (c,), "input_layer_norm_scale": (c,),
                "transition1_bias": (h,), "transition1_weights": (c, h),
                "transition2_bias": (c,), "transition2_weights": (h, c)}
    if program.startswith("triangle_multiplication"):
        t = C_TRI
        shapes = {"center_layer_norm_offset": (t,), "center_layer_norm_scale": (t,),
                  "gating_linear_bias": (c,), "gating_linear_weights": (c, c),
                  "layer_norm_input_offset": (c,), "layer_norm_input_scale": (c,)}
        for side in ("left", "right"):
            for kind in ("gate", "projection"):
                shapes[f"{side}_{kind}_bias"] = (t,)
                shapes[f"{side}_{kind}_weights"] = (c, t)
        shapes["output_projection_bias"] = (c,)
        shapes["output_projection_weights"] = (t, c)
        return dict(sorted(shapes.items()))
    if program == "outer_product_mean":
        o = C_OPM
        return {"layer_norm_input_offset": (C_M,), "layer_norm_input_scale": (C_M,),
                "left_projection_bias": (o,), "left_projection_weights": (C_M, o),
                "output_b": (C_Z,), "output_w": (o, o, C_Z),
                "right_projection_bias": (o,), "right_projection_weights": (C_M, o)}
    raise KeyError(program)


def block_shapes(module, n_res, n_seq):
    """(weights {name: shape}, act shape, mask shape, result shape) for one call."""
    program = dict((b[0], b[1]) for b in BLOCKS)[module]
    msa, pair = (n_seq, n_res, C_M), (n_res, n_res, C_Z)
    if module == "msa_transition":
        return weight_shapes(program, C_M), msa, msa[:2], msa
    if module == "outer_product_mean":
        return weight_shapes(program, C_M), msa, msa[:2], pair
    return weight_shapes(program, C_Z), pair, pair[:2], pair


# ------------------------------------------------------------------- cost model
@dataclass
class Cost:
    macs: int        # multiply-accumulates
    vec_ops: int     # elementwise ops (add, compare, layer-norm steps; sigmoid/rsqrt count 4)
    bytes_in: int    # weights + act + mask, float32
    bytes_w: int     # of which weights
    bytes_out: int
    shape: str       # the act operand, for display


def block_cost(module, n_res, n_seq):
    weights, act, mask, out = block_shapes(module, n_res, n_seq)
    size = lambda s: math.prod(s)  # noqa: E731
    ln = lambda m, c: 8 * m * c  # noqa: E731  mean, var, normalise, scale, shift
    if module in ("msa_transition", "pair_transition"):
        m, c = size(act[:-1]), act[-1]
        h = FACTOR * c
        macs = 2 * m * c * h
        vec = ln(m, c) + m * (h + c) + m * h  # biases, ReLU
    elif module == "outer_product_mean":
        s, n = n_seq, n_res
        macs = 2 * s * n * C_M * C_OPM + s * n * n * C_OPM * C_OPM + n * n * C_OPM * C_OPM * C_Z
        vec = ln(s * n, C_M) + 4 * s * n * C_OPM + s * n * n + 2 * n * n * C_Z
    else:
        n, c, t = n_res, C_Z, C_TRI
        m = n * n
        macs = 4 * m * c * t + n ** 3 * t + m * t * c + m * c * c
        vec = ln(m, c) + ln(m, t) + 4 * (2 * m * t + m * c) + 8 * m * t + 3 * m * c
    w = 4 * sum(size(s) for s in weights.values())
    return Cost(macs, vec, w + 4 * (size(act) + size(mask)), w, 4 * size(out),
                "x".join(map(str, act)))


@dataclass
class Hardware:
    cycle_ns: float
    lanes: int
    link_gbs: float
    call_us: float
    weights_resident: bool
    source: str

    def step_time(self, cost, first_pass):
        """(compute s, transfer s) for one call."""
        cycles = math.ceil(cost.macs / self.lanes) + math.ceil(cost.vec_ops / self.lanes)
        compute = cycles * self.cycle_ns * 1e-9
        moved = cost.bytes_in + cost.bytes_out
        if self.weights_resident and not first_pass:
            moved -= cost.bytes_w  # weights stay on the device after the first pass
        transfer = moved / (self.link_gbs * 1e9) + self.call_us * 1e-6
        return compute, transfer


def hardware_from_timesim(lanes, link_gbs, call_us, weights_resident):
    """Clock from the gate-level timesim: one MAC per cycle = multiplier + adder settle."""
    path = os.path.join(HERE, "build", "timing.csv")
    mul, add, source = 3.050, 1.270, "default settle times (run timesim/run_timesim.py to measure)"
    if os.path.exists(path):
        with open(path) as f:
            rows = list(csv.DictReader(f))
        if rows:
            mul = max(float(r["settle_mul_ns"]) for r in rows)
            add = max(float(r["settle_add_ns"]) for r in rows)
            source = f"gate-level timesim ({os.path.relpath(path, REPO)})"
    hw = Hardware(mul + add, lanes, link_gbs, call_us, weights_resident, source)
    hw.mul_ns, hw.add_ns = mul, add
    return hw


# -------------------------------------------------------------------- execution
class Executor:
    """Runs each step's block on the gateway's NumPy models and keeps the representations."""

    def __init__(self, n_res, n_seq, gateway=None, seed=0):
        import alphafold_blocks
        self.rng = np.random.default_rng(seed)
        self.msa = self.rng.standard_normal((n_seq, n_res, C_M), dtype=np.float32)
        self.pair = self.rng.standard_normal((n_res, n_res, C_Z), dtype=np.float32) * 0.1
        self.msa_mask = np.ones((n_seq, n_res), np.float32)
        self.pair_mask = np.ones((n_res, n_res), np.float32)
        self.n_res, self.n_seq = n_res, n_seq
        self.weights = {}  # (layer, module) -> operands; the same for every pass, like real weights
        programs = {"transition": alphafold_blocks.transition,
                    "outer_product_mean": alphafold_blocks.outer_product_mean,
                    "triangle_multiplication_outgoing": alphafold_blocks.triangle_multiplication("ikc,jkc->ijc"),
                    "triangle_multiplication_incoming": alphafold_blocks.triangle_multiplication("kjc,kic->ijc")}
        for program, fn in programs.items():  # catch drift between this file and the device models
            names = [p for p in inspect.signature(fn).parameters if p not in ("act", "mask")]
            assert names == list(weight_shapes(program, C_M).keys()), program
        if gateway:
            import grpc
            import server
            import unary_sim_pb2
            import unary_sim_pb2_grpc
            channel = grpc.insecure_channel(gateway, options=[
                ("grpc.max_receive_message_length", -1), ("grpc.max_send_message_length", -1)])
            stub = unary_sim_pb2_grpc.SimulatorStub(channel)
            device = next(d.id for d in stub.ListDevices(unary_sim_pb2.ListDevicesRequest()).devices
                          if d.kind == "alphafold")
            self.seq = 0

            def call(program, operands):
                resp = stub.Execute(unary_sim_pb2.ExecuteRequest(
                    module=f"jit_{program}", device=device, seq=self.seq,
                    inputs=[server.encode(x) for x in operands]))
                self.seq += 1
                return server.decode(resp.outputs[0])
        else:
            def call(program, operands):
                return programs[program](*operands)
        self.call = call

    def _weights(self, layer, module):
        key = (layer, module)
        if key not in self.weights:
            shapes, _, _, _ = block_shapes(module, self.n_res, self.n_seq)
            ops = []
            for name, shape in shapes.items():
                if "scale" in name:
                    w = np.ones(shape, np.float32)
                elif "offset" in name or "bias" in name or name == "output_b":
                    w = np.zeros(shape, np.float32)
                else:
                    fan_in = math.prod(shape[:-1])
                    w = self.rng.standard_normal(shape, dtype=np.float32) / np.float32(math.sqrt(fan_in))
                    if name in ("transition2_weights", "output_projection_weights", "output_w"):
                        w *= np.float32(0.1)  # small last layer, as AlphaFold's residual blocks start
                ops.append(w)
            self.weights[key] = ops
        return self.weights[key]

    def operands(self, layer, module):
        """What goes on the wire for this call: weights in name order, then act and mask."""
        reads_msa = module in ("msa_transition", "outer_product_mean")
        act, mask = (self.msa, self.msa_mask) if reads_msa else (self.pair, self.pair_mask)
        return [*self._weights(layer, module), act, mask]

    def step(self, layer, module, program):
        """Runs one block, applies the residual update; returns (stats, wall seconds)."""
        operands = self.operands(layer, module)
        start = time.perf_counter()
        update = np.asarray(self.call(program, operands), dtype=np.float32)
        wall = time.perf_counter() - start
        self.last_operands, self.last_update = operands, update  # for the JAX-side check
        if module == "msa_transition":
            self.msa = self.msa + update
            rep = self.msa
        else:
            self.pair = self.pair + update
            rep = self.pair
        rms = lambda x: float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))  # noqa: E731
        return {"update_rms": rms(update), "rep_rms": rms(rep), "rep": "msa" if module == "msa_transition" else "pair",
                "finite": bool(np.isfinite(rep).all())}, wall


# ---------------------------------------------------------------------- display
COLORS = {"msa_transition": 36, "outer_product_mean": 35, "triangle_multiplication_outgoing": 33,
          "triangle_multiplication_incoming": 32, "pair_transition": 34}
SHORT = {"msa_transition": "msa_transition", "outer_product_mean": "outer_product_mean",
         "triangle_multiplication_outgoing": "tri_mul_outgoing",
         "triangle_multiplication_incoming": "tri_mul_incoming", "pair_transition": "pair_transition"}


def fmt_time(s):
    if s >= 1:
        return f"{s:8.3f} s "
    if s >= 1e-3:
        return f"{s * 1e3:8.3f} ms"
    return f"{s * 1e6:8.1f} us"


class Timeline:
    """Prints one line per timestep (or every Nth) with a live status bar on a terminal."""

    def __init__(self, name, n_res, n_seq, passes, layers, hw, every=1, delay=0.0,
                 color=None, out=sys.stdout):
        self.name, self.n_res, self.n_seq = name, n_res, n_seq
        self.passes, self.layers, self.hw = passes, layers, hw
        self.total = passes * layers * len(BLOCKS)
        self.every, self.delay, self.out = every, delay, out
        self.tty = out.isatty()
        self.color = self.tty if color is None else color
        self.step_no = 0
        self.t = 0.0
        self.pass_start = 0.0
        self.wall = 0.0
        self.per_block = {b: [0, 0.0, 0.0, 0, 0] for b in BLOCK_NAMES}  # calls, compute, xfer, macs, bytes
        self.costs = {b: block_cost(b, n_res, n_seq) for b in BLOCK_NAMES}
        self.last_stats = None
        self.jax = None  # alphafold_jax.JaxSide when the JAX side is shown

    def _c(self, text, code):
        return f"\033[{code}m{text}\033[0m" if self.color else text

    def _print(self, line):
        if self.tty:
            self.out.write("\r\033[K")
        self.out.write(line + "\n")

    def _status(self, p, layer):
        if not self.tty:
            return
        width = 30
        done = int(width * self.step_no / self.total)
        bar = "#" * done + "." * (width - done)
        self.out.write(f"\r\033[K[{bar}] {self.step_no}/{self.total}  pass {p} layer {layer:02d}  "
                       f"hardware t = {fmt_time(self.t).strip()}")
        self.out.flush()

    def header(self, executing=None, source=None, host_label="host", preamble=()):
        hw = self.hw
        mhz = 1e3 / hw.cycle_ns
        gmacs = hw.lanes * mhz / 1e3
        p = self._print
        p(self._c(f"AlphaFold 2 timesim: {self.name}, {self.n_res} residues, MSA depth {self.n_seq}", 1))
        if source:
            p(f"  sizes from {source}")
        p(f"  {self.passes} passes x {self.layers} Evoformer layers x {len(BLOCKS)} blocks = "
          f"{self.total} device calls (timesteps)")
        p(f"  hardware: {hw.lanes} MAC lanes @ {mhz:.0f} MHz ({gmacs:.0f} GMAC/s); "
          f"cycle {hw.cycle_ns:.2f} ns = multiplier {hw.mul_ns:.2f} + adder {hw.add_ns:.2f} ns settle")
        p(f"            clock from {hw.source}")
        p(f"  link: {hw.link_gbs:g} GB/s + {hw.call_us:g} us per call; weights "
          f"{'kept on the device after pass 0' if hw.weights_resident else 'sent with every call'}")
        p("  estimate from a simple cycle model; attention and the structure module stay on the host")
        if executing:
            p(f"  executing every block on the {executing}")
        cols = f"{'step':>5} {'hw time':>11}  {'pass':>4} {'layer':>5}  {'block':<17} {'act':>13} " \
               f"{'GMAC':>8} {'compute':>11} {'transfer':>11}"
        for line in preamble:
            p(line)
        if executing:
            cols += f"  {'rep':>4} {'rms':>8} {'update':>8} {host_label:>9}"
        if self.jax:
            cols += f"  {'jax cpu':>9} {'|dev-jax|':>9} check"
        p(self._c(cols, 2))

    def step(self, p, layer, module, stats=None, wall=None):
        cost = self.costs[module]
        compute, xfer = self.hw.step_time(cost, p == 0)
        self.step_no += 1
        self.t += compute + xfer
        acc = self.per_block[module]
        acc[0] += 1
        acc[1] += compute
        acc[2] += xfer
        acc[3] += cost.macs
        acc[4] += cost.bytes_in + cost.bytes_out
        if wall is not None:
            self.wall += wall
        self.last_stats = stats or self.last_stats
        if self.every and (self.step_no - 1) % self.every == 0:
            bound = "*" if xfer > compute else " "
            line = (f"{self.step_no:5d} {fmt_time(self.t)}  {p:4d} {layer:5d}  "
                    f"{self._c(f'{SHORT[module]:<17}', COLORS[module])} {cost.shape:>13} "
                    f"{cost.macs / 1e9:8.3f} {fmt_time(compute)} {fmt_time(xfer)}{bound}")
            if stats:
                flag = "" if stats["finite"] else self._c(" NaN/Inf", 31)
                rep_rms = "-" if stats["rep_rms"] is None else f"{stats['rep_rms']:.4f}"
                host = "-" if wall is None else fmt_time(wall).strip()
                line += f"  {stats['rep']:>4} {rep_rms:>8} {stats['update_rms']:8.4f} {host:>9}"
                if "jax_s" in stats:
                    verdict = self._c("ok", 32) if stats["jax_ok"] else self._c("FAIL", 31)
                    line += f"  {fmt_time(stats['jax_s']).strip():>9} {stats['jax_diff']:9.1e} {verdict}"
                line += flag
            self._print(line)
        if layer == self.layers - 1 and module == BLOCK_NAMES[-1]:
            self._pass_summary(p)
        self._status(p, layer)
        if self.delay:
            time.sleep(self.delay)

    def _pass_summary(self, p):
        dt = self.t - self.pass_start
        self.pass_start = self.t
        extra = ""
        if self.last_stats and self.last_stats["rep_rms"] is not None:
            extra = f", {self.last_stats['rep']} rms {self.last_stats['rep_rms']:.4f}"
        self._print(self._c(f"  -- pass {p} done: {fmt_time(dt).strip()} on the hardware, "
                            f"t = {fmt_time(self.t).strip()}{extra}", 1))

    def finish(self):
        if self.tty:
            self.out.write("\r\033[K")
        p = self._print
        p("")
        p(self._c(f"{'block':<34} {'calls':>5} {'compute':>11} {'transfer':>11} {'share':>6} {'GMAC':>9} {'MB moved':>9}", 1))
        for name in BLOCK_NAMES:
            calls, comp, xfer, macs, moved = self.per_block[name]
            share = 100 * (comp + xfer) / self.t if self.t else 0
            p(f"{name:<34} {calls:5d} {fmt_time(comp)} {fmt_time(xfer)} {share:5.1f}% "
              f"{macs / 1e9:9.2f} {moved / 2**20:9.1f}")
        comp = sum(v[1] for v in self.per_block.values())
        xfer = sum(v[2] for v in self.per_block.values())
        p(self._c(f"total hardware time for {self.name}'s Evoformer blocks: {fmt_time(self.t).strip()} "
                  f"(compute {fmt_time(comp).strip()}, transfer {fmt_time(xfer).strip()}; "
                  f"* = transfer-bound step)", 1))
        if self.wall:
            p(f"host wall time running the device models: {self.wall:.1f} s")
        if self.jax:
            j = self.jax
            compile_s = sum(c[1] for c in j.compiled.values())
            p(self._c(f"JAX side: {j.checks} CPU reference checks at rtol = atol = 1e-3 (as alphafold_run.py), "
                      f"{j.failures} outside tolerance, worst |device - JAX| {j.worst:.1e}", 1))
            p(f"  JAX CPU time {j.total_s:.1f} s for the checks, plus {compile_s:.1f} s compiling "
              f"{len(j.compiled)} XLA modules once")


# ------------------------------------------------------------------------- main
def protein_size(name, sequence=None, length=None, msa_depth=None):
    """(n_res, n_seq, where the sizes came from)."""
    feat = os.path.join(REPO, "alphafold_inputs", name, "features_model_3.npz")
    if sequence is None and length is None and os.path.exists(feat):
        with np.load(feat) as f:
            _, n_seq, n_res, _ = f["msa_feat"].shape
        return n_res, msa_depth or n_seq, os.path.relpath(feat, REPO)
    if length is None:
        sequence = sequence or SEQUENCES.get(name)
        if sequence is None:
            sys.exit(f"no features for {name}: pass --sequence or --length")
        length = len(sequence)
    depth = f"MSA depth {msa_depth} (--msa-depth)" if msa_depth else f"MSA depth assumed full ({MAX_MSA})"
    return length, msa_depth or MAX_MSA, f"sequence length; {depth}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog=__doc__.split("\n\n", 1)[1])
    parser.add_argument("name", help="protein name; sizes come from alphafold_inputs/<name>/ if present")
    parser.add_argument("--sequence", help="amino-acid sequence (overrides features)")
    parser.add_argument("--length", type=int, help="number of residues (overrides features)")
    parser.add_argument("--msa-depth", type=int, help=f"MSA rows in the Evoformer (AlphaFold uses up to {MAX_MSA})")
    parser.add_argument("--num-recycle", type=int, default=3, help="recycling passes after the first (default 3)")
    parser.add_argument("--layers", type=int, default=NUM_LAYERS, help="Evoformer layers per pass (default 48)")
    parser.add_argument("--lanes", type=int, default=1024, help="MAC lanes in the accelerator (default 1024)")
    parser.add_argument("--link-gbs", type=float, default=16.0, help="host link bandwidth, GB/s (default 16)")
    parser.add_argument("--call-us", type=float, default=10.0, help="fixed overhead per call, us (default 10)")
    parser.add_argument("--weights-resident", action="store_true", help="send weights only in the first pass")
    parser.add_argument("--execute", action="store_true", help="run every block on the gateway's device models")
    parser.add_argument("--gateway", metavar="HOST:PORT", help="with --execute: call a running gateway over gRPC")
    parser.add_argument("--jax", action="store_true",
                        help="show the JAX side: the XLA module and operands per block, and check every "
                             "step's device result against JAX on the CPU (implies --execute)")
    parser.add_argument("--show-jax", action="store_true", help="--jax, and also print each block's jaxpr")
    parser.add_argument("--every", type=int, default=1, help="print every Nth step; 0 = pass summaries only")
    parser.add_argument("--delay", type=float, default=0.0, help="seconds to pause per step, to watch it run")
    parser.add_argument("--no-color", action="store_true")
    args = parser.parse_args()

    n_res, n_seq, source = protein_size(args.name, args.sequence, args.length, args.msa_depth)
    hw = hardware_from_timesim(args.lanes, args.link_gbs, args.call_us, args.weights_resident)
    timeline = Timeline(args.name, n_res, n_seq, args.num_recycle + 1, args.layers, hw,
                        every=args.every, delay=args.delay, color=False if args.no_color else None)
    executor = None
    args.jax = args.jax or args.show_jax
    args.execute = args.execute or args.jax
    if args.execute:
        executor = Executor(n_res, n_seq, gateway=args.gateway)
    where = f"gateway at {args.gateway}" if args.gateway else "in-process device models"
    preamble = []
    if args.jax:
        import alphafold_jax
        timeline.jax = alphafold_jax.JaxSide()
        preamble.append(timeline._c("  JAX side: what offload() builds for each device call, and its CPU check", 1))
        for module, program, _ in BLOCKS:
            c = C_M if module in ("msa_transition", "outer_product_mean") else C_Z
            names = list(weight_shapes(program, c)) + ["act", "mask"]
            lines, closed = timeline.jax.describe(module, program, names, executor.operands(0, module))
            preamble += ["  " + line for line in lines]
            if args.show_jax:
                preamble += ["      " + line for line in str(closed).splitlines()]
    timeline.header(executing=f"{where} (random weights, attention skipped)" if executor else None,
                    source=source, preamble=preamble)
    for p in range(args.num_recycle + 1):
        for layer in range(args.layers):
            for module, program, _ in BLOCKS:
                stats = wall = None
                if executor:
                    stats, wall = executor.step(layer, module, program)
                    if timeline.jax:
                        jax_s, diff, ok = timeline.jax.check(program, executor.last_operands, executor.last_update)
                        stats.update(jax_s=jax_s, jax_diff=diff, jax_ok=ok)
                timeline.step(p, layer, module, stats, wall)
    timeline.finish()


if __name__ == "__main__":
    main()
