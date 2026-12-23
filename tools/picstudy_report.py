"""
tools/picstudy_report.py - the tables and the figure of the picture test, made from <out>/results.json only, so no number
is typed by hand.

    python tools/picstudy_report.py [--out runs/v2/pictures]

Writes <out>/report_tables.md, <out>/fig_gaps.png and <out>/fig_gaps.pdf. In the figure, every row is one comparison of the
rules (docs/v2_pictures_preregistration.md, Section 5). A marker is the gap: how much more often the two-wheelers of that row
are missed than their partners. Thick line: the interval. Thin line: the wider interval that decides the verdict.
"""
import os, sys, json, argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                  # noqa: E402
from matplotlib.lines import Line2D              # noqa: E402
import yaml                                      # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from p23 import picstudy as PS                   # noqa: E402

NAMES = {"main": "Beside a bus or truck, against the rest", "in front of the bus or truck": "  in front of the bus or truck",
         "not in front of it": "  not in front of it", "partners beside another vehicle": "Beside a bus or truck, against beside another vehicle",
         "beside another vehicle, partners clear": "Beside another vehicle, against clear of any", "hidden less than 5%": "Main, hidden less than 5%",
         "size within a factor 1.25": "Main, size within a factor of 1.25", "size within a factor 1.5": "Main, size within a factor of 1.5",
         "lenient matching": "Main, lenient matching"}
INK, INK2, GRID, SURFACE, BAND = "#191919", "#666666", "#e6e6e6", "#ffffff", "#f3f3f3"
STYLE = {"COCO": ("#f47230", "o"), "UVH-26": ("#257de0", "s")}        # palette slots 1 and 2, as in the first study's figure


def points(x, sign=True):
    return f"{100 * x:+.1f}" if sign else f"{100 * x:.1f}"


def span(ci):
    return f"[{points(ci[0])}, {points(ci[1])}]"


def tables(R, P):
    """The results as markdown. Shares are in percent, gaps and differences in points."""
    out = [f"Pictures: {R['pictures']:,} in {R['groups']:,} groups. Label check: COCO found {points(R['labels_fit']['found'], False)}% of "
           f"{R['labels_fit']['boxes']:,} tall, uncovered cars, buses and trucks. A box counts from a score of {R['score_at_least']:g}.", ""]
    for size, r in R["sizes"].items():
        out += [f"### Pictures scaled to {size}", "", "| Comparison | Two-wheelers | Pictures | Detector | Found | Partners found | Gap, with interval | Wider interval | Verdict |",
                "|---|---|---|---|---|---|---|---|---|"]
        for k, x in r["compare"].items():
            for n in ("COCO", "UVH-26"):
                d = x[n]
                out.append(f"| {NAMES[k].strip()} | {x['two_wheelers']:,} | {x['pictures']:,} | {n} | {points(d['found'], False)} | {points(d['partners_found'], False)} | "
                           f"{points(d['gap'])} {span(d['gap_interval'])} | {span(PS.wider(d['gap'], d['gap_interval'], P))} | {d['verdict']} |")
        out += ["", "UVH-26 minus COCO:", "", "| Comparison | Gap, in points | Share found, relative to the partners | Verdict |", "|---|---|---|---|"]
        for k, x in r["compare"].items():
            d = x["difference"]
            out.append(f"| {NAMES[k].strip()} | {points(d['gap'])} {span(d['gap_interval'])} | {d['share']:+.2f} [{d['share_interval'][0]:+.2f}, {d['share_interval'][1]:+.2f}] | {d['verdict']} |")
        out += ["", "| All mostly visible two-wheelers | Number | COCO found | UVH-26 found | UVH-26 minus COCO | Verdict |", "|---|---|---|---|---|---|"]
        for k, x in r["found"].items():
            d = x["difference"]
            out.append(f"| {k.capitalize()} | {x['two_wheelers']:,} | {points(x['COCO'], False)} | {points(x['UVH-26'], False)} | {points(d['value'])} {span(d['interval'])} | {d['verdict']} |")
        out += ["", "Precision (the share of a detector's two-wheeler boxes that are right): " + ", ".join(f"{n} {points(v, False)}%" for n, v in sorted(r["precision"].items())) + ".", ""]
    out += ["### Other detectors trained on COCO, main comparison, pictures scaled to 640", "", "| Detector | Found | Partners found | Gap, with interval | Wider interval | Verdict |",
            "|---|---|---|---|---|---|"]
    for n, x in R["other_detectors"].items():
        d = x[n]
        out.append(f"| {n} | {points(d['found'], False)} | {points(d['partners_found'], False)} | {points(d['gap'])} {span(d['gap_interval'])} | {span(PS.wider(d['gap'], d['gap_interval'], P))} | {d['verdict']} |")
    return "\n".join(out) + "\n"


def draw(R, P, path_base, size="640"):
    rows = [(NAMES[k], x, ("COCO", "UVH-26")) for k, x in R["sizes"][size]["compare"].items()]
    rows += [(f"Main, {n} (COCO)", x, (n,)) for n, x in R["other_detectors"].items()]
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "text.color": INK})
    fig, ax = plt.subplots(figsize=(7.0, 0.36 * len(rows) + 1.0), facecolor=SURFACE)
    lim = 100 * P["large_gap"]
    ax.axvspan(-lim, lim, color=BAND, zorder=0, lw=0)
    ax.axvline(0, color=INK2, lw=1, zorder=1)
    for i, (label, x, dets) in enumerate(rows):
        y = -i
        for k, n in enumerate(dets):
            c, m = STYLE.get(n, STYLE["COCO"])
            d, at = x[n], y + (0.17 - 0.34 * k if len(dets) == 2 else 0)
            for ci, w in ((PS.wider(d["gap"], d["gap_interval"], P), 1.0), (d["gap_interval"], 3.0)):
                ax.plot([100 * v for v in ci], [at, at], color=c, lw=w, solid_capstyle="butt", zorder=2)
            ax.scatter([100 * d["gap"]], [at], s=42, marker=m, color=c, edgecolors=SURFACE, linewidths=1.2, zorder=3)
        first = label == NAMES["main"]
        ax.text(-0.015, y, label.strip() if not label.startswith("  ") else "    " + label.strip(), transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=8, color=INK, fontweight="bold" if first else "normal")
        ax.text(1.015, y, f"{x['two_wheelers']:,}", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7.5, color=INK2)
    ax.text(1.015, 0.85, "two-\nwheelers", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7, color=INK2)
    ax.text(0, -len(rows) + 0.12, f"grey: less than {lim:g} points", ha="center", va="center", fontsize=7, color=INK2, zorder=3,
            bbox=dict(facecolor=BAND, edgecolor="none", pad=1.5))
    ax.set_ylim(-len(rows) - 0.2, 0.6)
    lo, hi = ax.get_xlim()
    ax.set_xlim(min(lo, -1.6 * lim), max(hi, 1.6 * lim))
    ax.set_yticks([]); ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("Gap in points. Right of 0: missed more often than their partners")
    handles = [Line2D([], [], color=c, marker=m, lw=3, markersize=6, markeredgecolor=SURFACE, label={"COCO": "Trained on everyday photos (COCO)", "UVH-26": "Trained on Indian traffic (UVH-26)"}[n])
               for n, (c, m) in STYLE.items()]
    ax.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.0), borderaxespad=0.2)
    for ext, meta in (("png", None), ("pdf", {"CreationDate": None})):      # no date, so the same results give the same file
        fig.savefig(f"{path_base}.{ext}", dpi=300, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.05, metadata=meta)
    plt.close(fig)
    return len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Tables and figure of the picture test, from results.json.")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "v2", "pictures"))
    a = ap.parse_args(argv)
    with open(os.path.join(ROOT, "configs", "pictures.yaml"), encoding="utf-8") as f:
        P = yaml.safe_load(f)
    with open(os.path.join(a.out, "results.json"), encoding="utf-8") as f:
        R = json.load(f)
    with open(os.path.join(a.out, "report_tables.md"), "w", encoding="utf-8") as f:
        f.write(tables(R, P))
    n = draw(R, P, os.path.join(a.out, "fig_gaps"))
    print(f"wrote report_tables.md and fig_gaps (.png, .pdf) with {n} comparisons in {a.out}")
    return n


if __name__ == "__main__":
    main()
