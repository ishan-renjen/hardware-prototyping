"""Co-simulated vs GPU AlphaFold prediction vs the experimental structure, with confidence.

    python test-programs/alphafold_compare.py ubiquitin [--truth alphafold_inputs/ubiquitin/1ubq.pdb]

Reads alphafold_outputs/<name>/device.pdb (Evoformer blocks co-simulated through the
plugin) and host.pdb (plain JAX on the GPU), both written by alphafold_run.py with pLDDT
in the B-factor column, and the ground truth. Writes to alphafold_outputs/<name>/:
  compare_structures.png   three cartoons in one orientation: co-sim, GPU, ground truth;
                           predictions coloured by pLDDT, both superposed on the truth
  compare_confidence.png   per-residue pLDDT, co-sim vs GPU, and their difference
"""
import argparse
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from alphafold_render import (REPO, draw_cartoon, kabsch, read_pdb, secondary_structure,  # noqa: E402
                              view_frame)

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COSIM, GPU_C, TRUTH = "#257de0", "#f47230", "#9a9a9a"  # categorical slots 1, 2; neutral gray
CONF = matplotlib.colors.LinearSegmentedColormap.from_list(  # diverging red -> gray -> blue, low -> high
    "plddt", ["#a8282a", "#ec4647", "#f4a3a3", "#d9d9d9", "#84b9f3", "#257de0", "#0e3d7e"])
CONFIDENT = 70  # AlphaFold's "confident" threshold: the gray midpoint


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("name")
    p.add_argument("--truth", help="experimental PDB (default alphafold_inputs/<name>/1ubq.pdb)")
    args = p.parse_args()
    out_dir = os.path.join(REPO, "alphafold_outputs", args.name)
    truth = read_pdb(args.truth or os.path.join(REPO, "alphafold_inputs", args.name, "1ubq.pdb"))
    preds = {"co-simulated": read_pdb(os.path.join(out_dir, "device.pdb")),
             "GPU": read_pdb(os.path.join(out_dir, "host.pdb"))}
    for s in preds.values():
        assert np.array_equal(s["num"], truth["num"]), "residue numbering differs from the ground truth"

    # One orientation for all three: the truth's view frame, predictions superposed onto it.
    truth_xyz = view_frame(truth["CA"])
    views, rmsd = {}, {}
    for label, s in preds.items():
        r, t = kabsch(s["CA"], truth_xyz)
        views[label] = s["CA"] @ r + t
        rmsd[label] = np.sqrt(((views[label] - truth_xyz) ** 2).sum(1).mean())
    lo = 2 * CONFIDENT - 100  # equal arms around the midpoint keep the scale linear; lower values clip
    norm = matplotlib.colors.Normalize(lo, 100, clip=True)

    fig = plt.figure(figsize=(15, 5.6), dpi=170)
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 0.035], hspace=0.08, wspace=0.05)
    axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
    for ax, (label, s) in zip(axes, preds.items()):
        colors = [matplotlib.colors.to_hex(CONF(norm(v))) for v in s["plddt"]]
        draw_cartoon(ax, views[label], secondary_structure(s), colors,
                     f"{label}\nmean pLDDT {s['plddt'].mean():.1f}")
    draw_cartoon(axes[2], truth_xyz, secondary_structure(truth), [TRUTH] * len(truth["CA"]),
                 "ground truth \nno confidence score")
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm, CONF), cax=fig.add_subplot(grid[1, :2]),
                      orientation="horizontal")
    cb.set_label("pLDDT (prediction confidence, 0-100)", fontsize=9, color=INK)
    cb.ax.tick_params(labelsize=8, colors=MUTED)
    fig.suptitle(f"{args.name}: AlphaFold 2 with the Evoformer blocks co-simulated vs on the GPU vs experiment",
                 fontsize=12, color=INK, x=0.02, ha="left")
    path = os.path.join(out_dir, "compare_structures.png")
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {os.path.relpath(path, REPO)}")

    # Confidence across the protein: one measure per axis, no dual scale.
    num = truth["num"]
    cosim, gpu = preds["co-simulated"]["plddt"], preds["GPU"]["plddt"]
    fig, (ax, dax) = plt.subplots(2, 1, figsize=(11, 5.6), dpi=170, sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1], "hspace": 0.12})
    for y in (50, 70, 90):
        ax.axhline(y, color=GRID, lw=1, zorder=0)
        ax.text(num[-1] + 1, y, {50: "low", 70: "confident", 90: "very high"}[y], fontsize=7.5,
                color=MUTED, va="center")
    ax.plot(num, gpu, color=GPU_C, lw=2.6, label=f"GPU (mean {gpu.mean():.2f})", solid_capstyle="round")
    ax.plot(num, cosim, color=COSIM, lw=2, ls=(0, (4, 3)), label=f"co-simulated (mean {cosim.mean():.2f})")
    ax.set_ylim(max(0, lo - 5), 100)
    ax.set_ylabel("pLDDT", fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax.set_title(f"{args.name}: per-residue confidence, co-simulated vs GPU "
                 f"(lines overlap where the runs agree)", fontsize=11, color=INK, loc="left")
    diff = np.abs(cosim - gpu)
    dax.bar(num, diff, width=0.7, color=MUTED)
    dax.set_ylabel("|Δ pLDDT|", fontsize=9, color=INK)
    dax.set_xlabel("residue", fontsize=9, color=INK)
    dax.set_ylim(0, max(diff.max() * 1.2, 0.05))
    dax.text(0.99, 0.9, f"max {diff.max():.2g} (the PDB B-factor column keeps 2 decimals)", transform=dax.transAxes, ha="right", va="top",
             fontsize=8, color=MUTED)
    for a in (ax, dax):
        a.tick_params(labelsize=8, colors=MUTED)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            a.spines[side].set_color(GRID)
    dax.set_xlim(num[0] - 0.5, num[-1] + 0.5)
    path = os.path.join(out_dir, "compare_confidence.png")
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {os.path.relpath(path, REPO)}")
    print(f"Cα RMSD to ground truth: " + ", ".join(f"{k} {v:.3f} Å" for k, v in rmsd.items())
          + f"; max |Δ pLDDT| {diff.max():.2e}")


if __name__ == "__main__":
    main()
