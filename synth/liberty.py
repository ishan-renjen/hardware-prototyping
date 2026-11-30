"""Minimal Liberty (.lib) reader: the cells a netlist uses, with pins, logic and delay tables.

Reads just enough of an NLDM library for static timing and simulation models:
  * per cell: area, and per pin: direction, input capacitance, logic function
  * per timing arc (output pin <- related input pin): cell_rise / cell_fall delay and
    rise_transition / fall_transition slew tables, indexed by input slew (index_1, ns)
    and output load (index_2, pF), interpolated bilinearly like a timing tool does
Only the named cells are parsed, so reading a 13 MB library takes well under a second.
"""
import re
from dataclasses import dataclass, field

import numpy as np

TOKEN = re.compile(r'\s+|/\*.*?\*/|\\\n|("(?:[^"\\]|\\.)*")|([{}();:,])|([^\s{}();:,"]+)', re.S)


def _tokens(text):
    for m in TOKEN.finditer(text):
        tok = m.group(1) or m.group(2) or m.group(3)
        if tok:
            yield tok


def _parse(tokens):
    """Liberty group body -> list of (kind, name, args, body) with kind 'group', 'simple' or 'complex'."""
    items = []
    while True:
        tok = next(tokens, None)
        if tok is None or tok == "}":
            return items
        name = tok
        sep = next(tokens)
        if sep == ":":
            value = []
            for t in tokens:
                if t == ";":
                    break
                value.append(t)
            items.append(("simple", name, [" ".join(value)], None))
        elif sep == "(":
            args, depth = [], 1
            for t in tokens:
                if t == "(":
                    depth += 1
                elif t == ")":
                    depth -= 1
                    if depth == 0:
                        break
                elif t != ",":
                    args.append(t.strip('"'))
            after = next(tokens, ";")
            if after == "{":
                items.append(("group", name, args, _parse(tokens)))
            else:
                items.append(("complex", name, args, None))


def _floats(arg):
    return [float(x) for x in arg.replace("\\", " ").split(",") if x.strip()]


@dataclass
class Table:
    index_1: np.ndarray  # input slew, ns
    index_2: np.ndarray  # output load, pF
    values: np.ndarray   # [len(index_1), len(index_2)]

    def __call__(self, slew, load):
        """Bilinear interpolation, extrapolating linearly past the table edges."""
        def locate(axis, x):
            i = int(np.clip(np.searchsorted(axis, x) - 1, 0, len(axis) - 2))
            return i, (x - axis[i]) / (axis[i + 1] - axis[i])
        if len(self.index_1) == 1:
            i, ti = 0, 0.0
        else:
            i, ti = locate(self.index_1, slew)
        j, tj = locate(self.index_2, load)
        v = self.values
        i1 = min(i + 1, v.shape[0] - 1)
        top = v[i, j] * (1 - tj) + v[i, j + 1] * tj
        bottom = v[i1, j] * (1 - tj) + v[i1, j + 1] * tj
        return float(top * (1 - ti) + bottom * ti)


@dataclass
class Arc:
    related_pin: str
    tables: dict  # cell_rise / cell_fall / rise_transition / fall_transition -> Table

    def delay_and_slew(self, slew, load):
        d = max(self.tables[k](slew, load) for k in ("cell_rise", "cell_fall") if k in self.tables)
        s = max(self.tables[k](slew, load) for k in ("rise_transition", "fall_transition") if k in self.tables)
        return d, s


@dataclass
class Cell:
    name: str
    area: float
    inputs: dict = field(default_factory=dict)     # pin -> capacitance (pF)
    outputs: dict = field(default_factory=dict)    # pin -> liberty function string
    arcs: dict = field(default_factory=dict)       # output pin -> [Arc]


def _cell(name, body):
    cell = Cell(name, 0.0)
    for kind, key, args, sub in body:
        if kind == "simple" and key == "area":
            cell.area = float(args[0])
        if kind != "group" or key != "pin":
            continue
        attrs = {k: a[0] for t, k, a, _ in sub if t == "simple"}
        pin = args[0]
        if attrs.get("direction", "").strip('"') == "input":
            cell.inputs[pin] = float(attrs.get("capacitance", 0))
        elif attrs.get("direction", "").strip('"') == "output":
            cell.outputs[pin] = attrs.get("function", "").strip('"')
            arcs = []
            for t, k, _, timing in sub:
                if t != "group" or k != "timing":
                    continue
                tattrs = {kk: a[0].strip('"') for tt, kk, a, _ in timing if tt == "simple"}
                tables = {}
                for tt, kk, _, tbody in timing:
                    if tt == "group" and kk in ("cell_rise", "cell_fall", "rise_transition", "fall_transition"):
                        c = {ck: ca for ct, ck, ca, _ in tbody if ct == "complex"}
                        idx1 = np.array(_floats(c["index_1"][0])) if "index_1" in c else np.array([0.0])
                        idx2 = np.array(_floats(c["index_2"][0]))
                        vals = np.array([_floats(row) for row in c["values"]])
                        tables[kk] = Table(idx1, idx2, vals.reshape(len(idx1), len(idx2)))
                if tables and tattrs.get("timing_type", "combinational") == "combinational":
                    arcs.append(Arc(tattrs["related_pin"], tables))
            cell.arcs[pin] = arcs
    return cell


def read_cells(lib_path, names):
    """{cell name: Cell} for the given cell names, parsed from the library."""
    with open(lib_path) as f:
        text = f.read()
    cells = {}
    for name in sorted(set(names)):
        m = re.search(r'\bcell\s*\(\s*"?%s"?\s*\)\s*\{' % re.escape(name), text)
        if not m:
            raise KeyError(f"cell {name} not in {lib_path}")
        depth, i = 1, m.end()
        while depth:
            c = text[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            elif c == '"':
                i = text.index('"', i + 1)
            i += 1
        body = _parse(_tokens(text[m.end():i - 1] + "}"))
        cells[name] = _cell(name, body)
    return cells


def verilog_expr(function):
    """Liberty function -> Verilog expression: ! ' -> ~, + -> |, * -> &."""
    expr = function.replace("!", "~").replace("+", "|").replace("*", "&")
    expr = re.sub(r"(\w+)'", r"(~\1)", expr)
    return expr
