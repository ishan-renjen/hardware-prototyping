"""Static timing for a Yosys gate-level netlist, using a Liberty library's NLDM tables.

For a flattened combinational netlist (as written by `write_verilog -noattr -noexpr`):
  * every gate's delay and output slew are looked up in the library's tables at the
    slew arriving on each input and the actual load on its output net (the input
    capacitance of every gate it drives, plus a fixed load on primary outputs)
  * arrival times are propagated in topological order from the inputs (time 0, a
    fixed input slew); the critical path is the latest-arriving output, traced back
  * the per-gate, per-input delays are written back into the netlist as parameters
    of generated cell models, for an event-driven timing simulation in Icarus
    Verilog (a stand-in for SDF back-annotation)
Simplifications compared with a sign-off tool such as OpenSTA: rise and fall are not
tracked separately (each arc takes the worse of the two), no wire parasitics, one
corner (the library's), no unateness. It is a realistic estimate, not sign-off timing.
"""
import re
from collections import defaultdict, deque
from dataclasses import dataclass, field

from liberty import verilog_expr

INSTANCE = re.compile(r"^\s*(\S+)\s+(\\\S+\s|\S+)\s*\((.*?)\);", re.S | re.M)
PIN = re.compile(r"\.(\w+)\s*\(\s*([^()]*?)\s*\)")
PORT = re.compile(r"^\s*(input|output)\s+(?:\[(\d+):(\d+)\]\s+)?(\S+?)\s*;", re.M)
ASSIGN = re.compile(r"^\s*assign\s+(.+?)\s*=\s*(.+?)\s*;", re.M)
CONST = re.compile(r"^\d+'[bh][01xz]+$")


def _net(name):
    return name.strip().lstrip("\\").strip()


@dataclass
class Netlist:
    module: str
    text: str
    inputs: list = field(default_factory=list)    # bit nets
    outputs: list = field(default_factory=list)
    instances: list = field(default_factory=list)  # (cell, name, {pin: net})
    alias: dict = field(default_factory=dict)      # net -> net it is assigned from


def read_netlist(path):
    text = open(path).read()
    module = re.search(r"^\s*module\s+(\S+?)\s*\(", text, re.M).group(1)
    nl = Netlist(module, text)
    for direction, hi, lo, name in PORT.findall(text):
        bits = [f"{name}[{i}]" for i in range(int(lo), int(hi) + 1)] if hi else [name]
        (nl.inputs if direction == "input" else nl.outputs).extend(bits)
    for lhs, rhs in ASSIGN.findall(text):
        nl.alias[_net(lhs)] = _net(rhs)
    for cell, name, body in INSTANCE.findall(text):
        if cell in ("module", "input", "output", "wire", "assign", "endmodule") or not body.strip().startswith("."):
            continue
        nl.instances.append((cell, _net(name), {p: _net(n) for p, n in PIN.findall(body)}))
    return nl


@dataclass
class Timing:
    arrival: dict           # net -> ns
    slew: dict              # net -> ns
    load: dict              # net -> pF
    arc_delay: dict         # (instance, output pin, input pin) -> ns
    critical_delay: float   # latest primary-output arrival, ns
    critical_output: str
    path: list              # [(instance, cell, input pin -> output pin, delay, arrival)]
    area: float
    cells_used: dict        # cell -> count


def analyze(nl, cells, input_slew=0.05, output_load=0.005):
    """Static timing of the netlist with the library cells; see the module docstring."""
    def root(net):
        seen = set()
        while net in nl.alias and net not in seen:
            seen.add(net)
            net = nl.alias[net]
        return net

    driver, loads = {}, defaultdict(list)
    for idx, (cell, name, pins) in enumerate(nl.instances):
        lib = cells[cell]
        for pin, net in pins.items():
            if pin in lib.outputs:
                driver[net] = (idx, pin)
            elif pin in lib.inputs:
                loads[root(net)].append((idx, pin))
    load = defaultdict(float)
    for net, users in loads.items():
        for idx, pin in users:
            load[net] += cells[nl.instances[idx][0]].inputs[pin]
    for out in nl.outputs:
        load[root(out)] += output_load

    arrival, slew, pred = {}, {}, {}
    for net in nl.inputs:
        arrival[net], slew[net] = 0.0, input_slew

    def ready(net):
        net = root(net)
        if CONST.match(net):
            arrival.setdefault(net, 0.0)
            slew.setdefault(net, input_slew)
            return True
        return net in arrival

    pending = {idx: [p for p in pins if p in cells[cell].inputs]
               for idx, (cell, _, pins) in enumerate(nl.instances)}
    queue = deque(idx for idx in pending)
    arc_delay = {}
    stalls = 0
    while queue:
        idx = queue.popleft()
        cell, name, pins = nl.instances[idx]
        lib = cells[cell]
        if not all(ready(pins[p]) for p in pending[idx]):
            queue.append(idx)
            stalls += 1
            if stalls > 4 * len(nl.instances) + 10:
                raise RuntimeError("combinational loop or undriven net in the netlist")
            continue
        stalls = 0
        for out_pin in lib.outputs:
            out_net = pins.get(out_pin)
            if out_net is None:
                continue
            cap = load[root(out_net)]
            best = (0.0, None, 0.0)
            worst_slew = input_slew
            for arc in lib.arcs.get(out_pin, []):
                in_net = root(pins[arc.related_pin])
                d, s = arc.delay_and_slew(slew[in_net], cap)
                arc_delay[(name, out_pin, arc.related_pin)] = d
                worst_slew = max(worst_slew, s)
                if arrival[in_net] + d >= best[0]:
                    best = (arrival[in_net] + d, (idx, arc.related_pin, in_net, d), d)
            arrival[out_net], slew[out_net] = best[0], worst_slew
            if best[1]:
                pred[out_net] = best[1]

    critical_output = max(nl.outputs, key=lambda o: arrival.get(root(o), 0.0))
    path, net = [], root(critical_output)
    while net in pred:
        idx, in_pin, in_net, d = pred[net]
        cell, name, pins = nl.instances[idx]
        out_pin = next(p for p, n in pins.items() if n == net)
        path.append((name, cell, f"{in_pin} -> {out_pin}", d, arrival[net]))
        net = in_net
    path.reverse()
    used = defaultdict(int)
    for cell, _, _ in nl.instances:
        used[cell] += 1
    return Timing(arrival, slew, dict(load), arc_delay, arrival.get(root(critical_output), 0.0),
                  critical_output, path, sum(cells[c].area for c, _, _ in nl.instances), dict(used))


def _param(pin, out):
    return f"D_{pin}_{out}"


def cell_models(cells):
    """Verilog models of the cells: each input reaches each output through its own delay,
    a parameter set per instance from the timing analysis."""
    lines = ["`timescale 1ns/1ps", "// Generated by synth/sta.py from the Liberty library: logic from each",
             "// pin's function, one delay parameter per input -> output arc (set per instance).", ""]
    for name in sorted(cells):
        lib = cells[name]
        ins, outs = list(lib.inputs), list(lib.outputs)
        params = [f"{_param(i, o)} = 0.1" for o in outs for i in ins]
        header = f"module {name}"
        if params:
            header += " #(parameter real " + ", ".join(params) + ")"
        ports = [f"input wire {i}" for i in ins] + [f"output wire {o}" for o in outs]
        lines.append(f"{header} ({', '.join(ports)});")
        for o in outs:
            expr = verilog_expr(lib.outputs[o]) or "1'b0"
            for i in ins:
                lines.append(f"    wire {i}__{o};")
                lines.append(f"    assign #({_param(i, o)}) {i}__{o} = {i};")
                expr = re.sub(rf"\b{re.escape(i)}\b", f"{i}__{o}", expr)
            expr = {"1": "1'b1", "0": "1'b0"}.get(expr.strip(), expr)
            lines.append(f"    assign {o} = {expr};")
        lines += ["endmodule", ""]
    return "\n".join(lines)


def annotate(nl, timing, cells):
    """The netlist with each instance's arc delays set as parameters (ns)."""
    by_name = {name: (cell, pins) for cell, name, pins in nl.instances}

    def replace(m):
        cell, raw_name, body = m.group(1), m.group(2), m.group(3)
        name = _net(raw_name)
        if name not in by_name or cell not in cells:
            return m.group(0)
        lib = cells[cell]
        params = []
        for o in lib.outputs:
            for i in lib.inputs:
                d = timing.arc_delay.get((name, o, i))
                if d is not None:
                    params.append(f".{_param(i, o)}({max(d, 0.0):.4f})")
        head = f"{cell} #({', '.join(params)}) " if params else f"{cell} "
        return m.group(0).replace(f"{cell} {raw_name}", f"{head}{raw_name}", 1)

    return "`timescale 1ns/1ps\n" + INSTANCE.sub(replace, nl.text)
