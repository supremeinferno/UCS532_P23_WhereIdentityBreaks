"""
tools/detstudy_figure.py - the detection study's per-video figure (Fig. 3 in docs/v2_paper_skeleton.md),
drawn from <out>/results.json only, so no number is typed by hand.

    python tools/detstudy_figure.py [--out runs/v2/detstudy]

Four panels: two-wheelers near a bus or truck and visible, near and partly hidden, far and visible, far and
partly hidden. In each, one line per video joins its recall with COCO weights (left) to its recall with
UVH-26 weights (right), at the pre-registered score threshold and the primary image size. A line rises
where UVH-26 finds more. Blue: UVH-26 higher; orange: COCO higher; grey: equal. The slope says the
same, so colour is never the only cue. Marker area grows with the video's number of boxes in the panel.
Videos with fewer than 50 boxes there (the pre-registered minimum) are drawn dashed and faint. Mostly
hidden boxes are left out, as in every test.

The figure is descriptive (pre-registration §9, per video). Writes <out>/fig_recall_by_video.png and .pdf.
"""
import os, json, argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                  # noqa: E402
from matplotlib.lines import Line2D              # noqa: E402

PANELS = [("near", "visible", "Near, visible"), ("near", "partly", "Near, partly hidden"),
          ("far", "visible", "Far, visible"), ("far", "partly", "Far, partly hidden")]
A, B = "UVH-26", "COCO"
MIN_BOXES = 50
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
UP, DOWN, SAME = "#257de0", "#f47230", "#8c8c8c"     # palette slots 1 and 2 (validated), neutral grey


def area(n, top):
    return 36 + 264 * (n / top if top else 0)        # points^2: at least an 8 px marker


def panel_rows(recs, near, vis):
    return sorted((r for r in recs if r["near"] == near and r["vis"] == vis), key=lambda r: r["video"])


def draw(results, path_base):
    recs = results["secondary"]["by_video"]
    t = results["operating_point"]
    top = max([r["boxes"] for r in recs if r["vis"] in ("visible", "partly")] or [1])
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.55), sharey=True, facecolor=SURFACE)
    counts = {}
    for ax, (near, vis, title) in zip(axes, PANELS):
        ax.set_facecolor(SURFACE)
        rows = panel_rows(recs, near, vis)
        up = n = 0
        for r in rows:
            y0, y1, k = r[f"recall_{B}"], r[f"recall_{A}"], r["boxes"]
            few = k < MIN_BOXES
            c = UP if y1 > y0 else DOWN if y1 < y0 else SAME
            if not few:
                n += 1; up += y1 > y0
            ax.plot([0, 1], [y0, y1], color=c, lw=2.0 if not few else 1.2, ls="--" if few else "-",
                    alpha=0.45 if few else 1.0, solid_capstyle="round", zorder=2)
            for x, y in ((0, y0), (1, y1)):
                ax.scatter([x], [y], s=area(k, top), zorder=3, linewidths=1.2 if few else 2.0,
                           facecolors=SURFACE if few else c, edgecolors=c if few else SURFACE, alpha=0.6 if few else 1.0)
        counts[(near, vis)] = (up, n)
        ax.set_title(title, fontsize=8.5, color=INK, pad=4)
        ax.set_xticks([0, 1], [B, A])
        ax.set_xlim(-0.35, 1.35); ax.set_ylim(-0.03, 1.03)
        ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
        txt = f"UVH-26 higher in {up} of {n}" if n else f"no video with {MIN_BOXES}+ boxes"
        ax.text(0.5, -0.17, txt, transform=ax.transAxes, ha="center", va="top", fontsize=7.5, color=INK)
    axes[0].set_ylabel(f"Recall at score {t:g}")
    handles = [Line2D([], [], color=UP, lw=2, label="UVH-26 higher"), Line2D([], [], color=DOWN, lw=2, label="COCO higher"),
               Line2D([], [], color=SAME, lw=2, label="equal"),
               Line2D([], [], color=INK2, lw=1.2, ls="--", alpha=0.6, label=f"fewer than {MIN_BOXES} boxes")]
    sizes = sorted({max(1, round(top * f, -1) if top >= 20 else top) for f in (0.1, 0.5, 1.0)})
    handles += [Line2D([], [], ls="", marker="o", markersize=area(s, top) ** 0.5, markerfacecolor=INK2,
                       markeredgecolor=SURFACE, label=f"{s:g} boxes") for s in sizes]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 0.0), handlelength=1.8, columnspacing=1.2)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.88, bottom=0.36, wspace=0.12)
    for ext, meta in (("png", None), ("pdf", {"CreationDate": None})):      # no date, so the same results give the same file
        fig.savefig(f"{path_base}.{ext}", dpi=300, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.05, metadata=meta)
    plt.close(fig)
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(description="The detection study's per-video figure, from results.json.")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs/v2/detstudy"))
    a = ap.parse_args(argv)
    R = json.load(open(os.path.join(a.out, "results.json")))
    counts = draw(R, os.path.join(a.out, "fig_recall_by_video"))
    print("wrote", os.path.join(a.out, "fig_recall_by_video.png"), "and .pdf;",
          {f"{n}/{v}": f"UVH-26 higher in {u} of {k}" for (n, v), (u, k) in counts.items()})
    return counts


if __name__ == "__main__":
    main()
