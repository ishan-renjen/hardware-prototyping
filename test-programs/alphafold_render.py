"""Renders an AlphaFold structure (PDB) to a PNG: cartoon views, confidence and distance map.

python alphafold_render.py ubiquitin                       # alphafold_outputs/ubiquitin/{device,host}.pdb
python alphafold_render.py model.pdb [-o out.png] [--residues 1-76] [--compare other.pdb]

Panels:
  * two cartoon views of the backbone (front, and turned 90 degrees), coloured by
    pLDDT in AlphaFold's colour bands. Helices and strands come from a small
    DSSP-style backbone hydrogen-bond calculation.
  * per-residue pLDDT with the secondary-structure track under it
  * the C-alpha distance map: what the Evoformer's pair representation is
    trained to predict (the distogram head)
With --compare (or for an alphafold_run.py output, which has host.pdb and
device.pdb), a third view shows the per-residue deviation between the two
structures after superposition, i.e. what running the blocks on the device changed.

Reads pLDDT from the B-factor column, as AlphaFold and alphafold_run.py write it.
Needs numpy and matplotlib only.
"""
import argparse
import os
import sys

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import Patch, Polygon, Rectangle  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PLDDT_BANDS = [  # AlphaFold's confidence colours
    (90, "#0053d6", "very high (>90)"),
    (70, "#65cbf3", "confident (70-90)"),
    (50, "#ffdb13", "low (50-70)"),
    (0, "#ff7d45", "very low (<50)"),
]
BG, INK, MUTED = "#ffffff", "#1f2328", "#57606a"
SS_COLORS = {"H": "#cf222e", "G": "#bf3989", "E": "#8250df", "-": "#8c959f"}
THREE_TO_ONE = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H",
                    ILE="I", LEU="L", LYS="K", MET="M", PHE="F", PRO="P", SER="S", THR="T", TRP="W",
                    TYR="Y", VAL="V")


# ---------------------------------------------------------------------- reading
def read_pdb(path, residues=None):
    """First chain's amino acids with a full backbone: dict of arrays."""
    res = {}
    chain = None
    with open(path) as f:
        for line in f:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith("ATOM") or line[16] not in " A":
                continue
            if chain is None:
                chain = line[21]
            if line[21] != chain:
                continue
            key = (int(line[22:26]), line[26])
            r = res.setdefault(key, {"name": line[17:20], "atoms": {}, "b": float(line[60:66])})
            r["atoms"][line[12:16].strip()] = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
    keys = [k for k in res if all(a in res[k]["atoms"] for a in ("N", "CA", "C", "O"))]
    if residues:
        lo, hi = residues
        keys = [k for k in keys if lo <= k[0] <= hi]
    if len(keys) < 4:
        sys.exit(f"{path}: fewer than 4 residues with a full backbone")
    get = lambda atom: np.array([res[k]["atoms"][atom] for k in keys])  # noqa: E731
    return {"num": np.array([k[0] for k in keys]), "name": [res[k]["name"] for k in keys],
            "N": get("N"), "CA": get("CA"), "C": get("C"), "O": get("O"),
            "plddt": np.array([res[k]["b"] for k in keys])}


def sequence(s):
    return "".join(THREE_TO_ONE.get(n, "X") for n in s["name"])


# ----------------------------------------------------------- secondary structure
def secondary_structure(s):
    """DSSP-style H (alpha helix), G (3-10 helix), E (strand) or '-' per residue."""
    n = len(s["CA"])
    N, C, O = s["N"], s["C"], s["O"]
    H = N.copy()  # amide hydrogen, placed opposite the previous carbonyl
    co = C[:-1] - O[:-1]
    H[1:] = N[1:] + co / np.linalg.norm(co, axis=1, keepdims=True)
    dist = lambda a, b: np.linalg.norm(a[:, None] - b[None], axis=-1)  # noqa: E731
    # Kabsch-Sander energy for C=O of i accepting from N-H of j (kcal/mol).
    energy = 0.084 * 332 * (1 / dist(O, N) + 1 / dist(C, H) - 1 / dist(O, H) - 1 / dist(C, N))
    hb = energy < -0.5
    no_donor = np.array([name == "PRO" for name in s["name"]])
    no_donor[0] = True
    hb[:, no_donor] = False
    idx = np.arange(n)
    hb[np.abs(idx[:, None] - idx[None]) < 2] = False
    chain_break = np.linalg.norm(C[:-1] - N[1:], axis=1) > 2.5
    ss = np.array(["-"] * n)

    def turn(k):
        t = np.zeros(n, bool)
        t[: n - k] = hb[idx[: n - k], idx[: n - k] + k]
        return t

    for k, code in ((3, "G"), (4, "H")):
        t = turn(k)
        for i in range(1, n - k):
            if t[i - 1] and t[i] and not chain_break[i - 1:i + k].any():
                for r in range(i, i + k):
                    if code == "H" or ss[r] == "-":
                        ss[r] = code
    bridge = np.zeros(n, bool)
    for i in range(1, n - 1):
        for j in range(1, n - 1):
            if abs(i - j) < 3:
                continue
            parallel = (hb[i - 1, j] and hb[j, i + 1]) or (hb[j - 1, i] and hb[i, j + 1])
            anti = (hb[i, j] and hb[j, i]) or (hb[i - 1, j + 1] and hb[j - 1, i + 1])
            if parallel or anti:
                bridge[i] = bridge[j] = True
    for i in range(n):  # a strand needs two neighbouring bridge residues
        if bridge[i] and ss[i] == "-" and ((i > 0 and bridge[i - 1]) or (i + 1 < n and bridge[i + 1])):
            ss[i] = "E"
    for i in range(1, n - 1):  # fill one-residue gaps inside a strand (beta bulges)
        if ss[i] == "-" and ss[i - 1] == "E" and ss[i + 1] == "E":
            ss[i] = "E"
    return "".join(ss)


def runs(ss, codes):
    """[(start, end)] inclusive index runs whose code is in codes."""
    out, start = [], None
    for i, c in enumerate(ss + "-"):
        if c in codes and start is None:
            start = i
        elif c not in codes and start is not None:
            out.append((start, i - 1))
            start = None
    return out


# ----------------------------------------------------------------------- geometry
def kabsch(mobile, target):
    """Rotation R and translation t with mobile @ R + t ~ target."""
    mc, tc = mobile.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((mobile - mc).T @ (target - tc))
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1, 1, d]) @ vt
    return r, tc - mc @ r


def view_frame(ca):
    """Proper rotation putting the longest extent along x and the depth along z."""
    centred = ca - ca.mean(0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    if np.linalg.det(vt) < 0:  # keep the handedness: a mirror image would flip helices
        vt[2] *= -1
    return centred @ vt.T


def spline(points, per=10):
    """Catmull-Rom curve through points; returns (samples, residue position of each)."""
    p = np.vstack([points[:1], points, points[-1:]])
    out, pos = [], []
    for k in range(len(points) - 1):
        p0, p1, p2, p3 = p[k], p[k + 1], p[k + 2], p[k + 3]
        for t in np.linspace(0, 1, per, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                              + (3 * p1 - p0 - 3 * p2 + p3) * t3))
            pos.append(k + t)
    out.append(points[-1])
    pos.append(len(points) - 1)
    return np.array(out), np.array(pos)


# -------------------------------------------------------------------- drawing
def plddt_color(v):
    return next(c for lo, c, _ in PLDDT_BANDS if v >= lo)


def mix(rgb, other, f):
    return tuple((1 - f) * a + f * b for a, b in zip(rgb, other))


def draw_cartoon(ax, xyz, ss, colors, title, layers=12):
    """Depth-sorted cartoon of a C-alpha trace already in view coordinates."""
    to_rgb = matplotlib.colors.to_rgb
    bg = to_rgb(BG)
    curve, pos = spline(xyz)
    z = curve[:, 2]
    depth = (z.max() - z) / max(np.ptp(z), 1e-6)  # 0 = nearest the viewer
    widths = {"H": 0.95, "G": 0.8, "E": 1.05, "-": 0.42}  # tube half-widths in Angstrom
    strand_ends = {e for _, e in runs(ss, "E")}

    pad = 6
    x0, x1 = curve[:, 0].min() - pad, curve[:, 0].max() + pad
    y0, y1 = curve[:, 1].min() - pad, curve[:, 1].max() + pad
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.figure.canvas.draw()  # final box size, so line widths can be set in Angstrom
    x0, x1 = ax.get_xlim()
    pts_per_a = ax.get_window_extent().width * 72 / ax.figure.dpi / (x1 - x0)

    segs = []  # (depth, kind, payload)
    for i in range(len(curve) - 1):
        r = int(round(pos[i]))
        code = ss[r]
        if any(e - 0.55 <= pos[i] <= e + 0.45 for e in strand_ends):
            continue  # replaced by the arrowhead
        d = (depth[i] + depth[i + 1]) / 2
        segs.append((d, "line", (curve[i:i + 2, :2], widths[code], to_rgb(colors[r]))))
    for e in strand_ends:
        a = np.searchsorted(pos, e - 0.55)
        b = min(np.searchsorted(pos, e + 0.45), len(curve) - 1)
        base, tip = curve[a, :2], curve[b, :2]
        direction = (tip - base) / max(np.linalg.norm(tip - base), 1e-6)
        normal = np.array([-direction[1], direction[0]])
        half = widths["E"] * 1.9
        tri = np.array([base + normal * half, tip, base - normal * half])
        segs.append((depth[a:b + 1].mean(), "arrow", (tri, to_rgb(colors[e]))))

    segs.sort(key=lambda s: -s[0])  # far first
    edges = np.array_split(np.arange(len(segs)), layers)
    for layer in edges:
        if not len(layer):
            continue
        group = [segs[k] for k in layer]
        lines = [g for g in group if g[1] == "line"]
        fog = lambda d: 0.5 * d  # noqa: E731
        scale = lambda d: 1.15 - 0.3 * d  # noqa: E731  nearer is wider
        if lines:
            outline = [mix(mix(c, (0, 0, 0), 0.55), bg, fog(d)) for d, _, (_, _, c) in lines]
            fill = [mix(c, bg, fog(d)) for d, _, (_, _, c) in lines]
            shine = [mix(mix(c, (1, 1, 1), 0.45), bg, fog(d)) for d, _, (_, _, c) in lines]
            seg_xy = [p for _, _, (p, _, _) in lines]
            w = np.array([2 * hw * scale(d) * pts_per_a for d, _, (_, hw, _) in lines])
            for color, width in ((outline, w + 1.1), (fill, w), (shine, w * 0.3)):
                ax.add_collection(LineCollection(seg_xy, colors=color, linewidths=width,
                                                 capstyle="round", joinstyle="round"))
        for d, kind, payload in group:
            if kind == "arrow":
                tri, c = payload
                ax.add_patch(Polygon(tri, closed=True, facecolor=mix(c, bg, fog(d)),
                                     edgecolor=mix(mix(c, (0, 0, 0), 0.55), bg, fog(d)), lw=0.8))
    for i, label in ((0, "N"), (len(xyz) - 1, "C")):
        ax.text(xyz[i, 0], xyz[i, 1] + 2.2, label, ha="center", va="bottom", fontsize=10,
                fontweight="bold", color=INK)
    ax.set_title(title, fontsize=10.5, color=INK)


def ss_track(ax, ss, num):
    ax.set_xlim(num[0] - 0.5, num[-1] + 0.5)
    ax.set_ylim(-1, 1)
    ax.axis("off")
    ax.plot([num[0], num[-1]], [0, 0], color=MUTED, lw=1)
    for a, b in runs(ss, "HG"):
        ax.add_patch(Rectangle((num[a] - 0.5, -0.55), b - a + 1, 1.1, color=SS_COLORS[ss[a]]))
    for a, b in runs(ss, "E"):
        x0, x1 = num[a] - 0.5, num[b] + 0.5
        head = min(1.5, (x1 - x0) / 2)
        ax.add_patch(Polygon([(x0, -0.35), (x1 - head, -0.35), (x1 - head, -0.7), (x1, 0),
                              (x1 - head, 0.7), (x1 - head, 0.35), (x0, 0.35)], color=SS_COLORS["E"]))


def render(s, out, title, compare=None, compare_label="host"):
    ss = secondary_structure(s)
    ca = s["CA"]
    num = s["num"]
    colors = [plddt_color(v) for v in s["plddt"]]
    front = view_frame(ca)
    side = front @ np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])  # turned 90 degrees about y

    n_views = 3 if compare is not None else 2
    fig = plt.figure(figsize=(5.2 * n_views + 4.2, 8.6), dpi=170)
    fig.patch.set_facecolor(BG)
    grid = fig.add_gridspec(3, n_views + 1, height_ratios=[5.2, 1.6, 0.35],
                            width_ratios=[1] * n_views + [0.9], hspace=0.25, wspace=0.08,
                            left=0.04, right=0.97, top=0.92, bottom=0.12)
    draw_cartoon(fig.add_subplot(grid[0, 0]), front, ss, [SS_COLORS[c] for c in ss], "secondary structure")
    draw_cartoon(fig.add_subplot(grid[0, 1]), side, ss, colors, "pLDDT confidence, turned 90°")

    deviation = None
    if compare is not None:
        r, t = kabsch(compare["CA"], ca)
        deviation = np.linalg.norm(compare["CA"] @ r + t - ca, axis=1)
        cmap = matplotlib.colors.ListedColormap(matplotlib.colormaps["magma_r"](np.linspace(0.1, 0.9, 256)))
        vmax = max(deviation.max(), 1e-3)
        dev_colors = [matplotlib.colors.to_hex(cmap(v / vmax)) for v in deviation]
        dev_ax = fig.add_subplot(grid[0, 2])
        draw_cartoon(dev_ax, front, ss, dev_colors,
                     f"Cα deviation from {compare_label} (max {deviation.max():.2g} Å)")
        cb = fig.colorbar(matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(0, vmax), cmap),
                          ax=dev_ax, orientation="horizontal", fraction=0.04, pad=0.02)
        cb.set_label("Å after superposition", fontsize=8)
        cb.ax.tick_params(labelsize=7)

    # pLDDT track and secondary structure
    ax = fig.add_subplot(grid[1, :n_views])
    for lo, c, _ in PLDDT_BANDS:
        hi = 100 if lo == 90 else next(l for l, _, _ in PLDDT_BANDS[::-1] if l > lo)
        ax.axhspan(lo, hi, color=c, alpha=0.13, lw=0)
    ax.plot(num, s["plddt"], color=INK, lw=1.4)
    ax.scatter(num, s["plddt"], c=colors, s=14, zorder=3, edgecolors="none")
    ax.set_xlim(num[0] - 0.5, num[-1] + 0.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("pLDDT", fontsize=9, color=INK)
    ax.tick_params(labelsize=8, colors=INK)
    ax.tick_params(labelbottom=False)
    for side_ in ("top", "right"):
        ax.spines[side_].set_visible(False)
    track = fig.add_subplot(grid[2, :n_views], sharex=ax)
    ss_track(track, ss, num)
    track.text(num[0] - 1.5, 0, "SS", ha="right", va="center", fontsize=8, color=MUTED)
    track.axis("on")
    track.set_yticks([])
    for side_ in ("top", "right", "left"):
        track.spines[side_].set_visible(False)
    track.set_xlabel("residue", fontsize=9, color=INK)
    track.tick_params(labelsize=8, colors=INK)

    # distance map
    ax = fig.add_subplot(grid[0:2, n_views])
    dmap = np.linalg.norm(ca[:, None] - ca[None], axis=-1)
    im = ax.imshow(dmap, cmap="viridis_r", vmin=0, vmax=min(30, dmap.max()),
                   extent=(num[0] - 0.5, num[-1] + 0.5, num[-1] + 0.5, num[0] - 0.5))
    ax.contour(num, num, dmap, levels=[8], colors="white", linewidths=0.6)
    ax.set_title("Cα distance map (white: 8 Å contacts)\nwhat the pair representation predicts",
                 fontsize=9.5, color=INK)
    ax.tick_params(labelsize=8, colors=INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Å", fontsize=8)
    cb.ax.tick_params(labelsize=7)

    handles = [Patch(color=c, label=label) for _, c, label in PLDDT_BANDS]
    handles += [Patch(color=SS_COLORS["H"], label="α-helix"), Patch(color=SS_COLORS["G"], label="3₁₀-helix"),
                Patch(color=SS_COLORS["E"], label="β-strand"), Patch(color=SS_COLORS["-"], label="loop")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8.5, frameon=False,
               bbox_to_anchor=(0.5, 0.0), title="pLDDT (model confidence)              secondary structure",
               title_fontsize=8.5)
    fig.suptitle(title, fontsize=13, color=INK, x=0.02, ha="left", y=0.985)
    fig.savefig(out, facecolor=BG)
    plt.close(fig)
    return ss, deviation


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__.split("\n\n", 1)[1])
    p.add_argument("structure", help="a PDB file, or a name under alphafold_outputs/ (uses device.pdb vs host.pdb)")
    p.add_argument("-o", "--out", help="PNG to write (default: next to the PDB)")
    p.add_argument("--residues", help="residue range to keep, e.g. 1-76")
    p.add_argument("--compare", help="second PDB of the same protein to compare against")
    p.add_argument("--title", help="figure title")
    args = p.parse_args()

    compare_label = "compare"
    path = args.structure
    out_dir = os.path.join(REPO, "alphafold_outputs", path)
    if not os.path.isfile(path) and os.path.isdir(out_dir):
        path = os.path.join(out_dir, "device.pdb")
        if args.compare is None and os.path.isfile(os.path.join(out_dir, "host.pdb")):
            args.compare, compare_label = os.path.join(out_dir, "host.pdb"), "host run"
    if not os.path.isfile(path):
        sys.exit(f"no PDB at {path}")
    rng = tuple(int(x) for x in args.residues.split("-")) if args.residues else None
    s = read_pdb(path, rng)
    other = None
    if args.compare:
        other = read_pdb(args.compare, rng)
        if not np.array_equal(other["num"], s["num"]):
            sys.exit("--compare structure has different residues")
    out = args.out or os.path.splitext(path)[0] + ".png"
    seq = sequence(s)
    title = args.title or f"{os.path.basename(path)}: {len(seq)} residues, mean pLDDT {s['plddt'].mean():.1f}"
    ss, deviation = render(s, out, title, other, compare_label)

    rg = np.sqrt(((s["CA"] - s["CA"].mean(0)) ** 2).sum(1).mean())
    print(f"{os.path.relpath(path)}: residues {s['num'][0]}-{s['num'][-1]} ({len(seq)})")
    print(f"  sequence  {seq}")
    print(f"  structure {ss}   (H alpha helix, G 3-10 helix, E strand)")
    print(f"  helices: {', '.join(f'{s['num'][a]}-{s['num'][b]}' for a, b in runs(ss, 'HG')) or 'none'}")
    print(f"  strands: {', '.join(f'{s['num'][a]}-{s['num'][b]}' for a, b in runs(ss, 'E')) or 'none'}")
    print(f"  mean pLDDT {s['plddt'].mean():.1f} (min {s['plddt'].min():.1f}), radius of gyration {rg:.1f} Å")
    if deviation is not None:
        print(f"  C-alpha deviation from {compare_label}: max {deviation.max():.2e} Å, "
              f"RMSD {np.sqrt((deviation ** 2).mean()):.2e} Å (after superposition)")
    print(f"wrote {os.path.relpath(out)}")


if __name__ == "__main__":
    main()
