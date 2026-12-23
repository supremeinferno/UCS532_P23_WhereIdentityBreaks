"""
tools/waiting_figure.py - draw the figure of the tracker test from its saved results, and print the main table.

    python tools/waiting_figure.py          # reads runs/v2/waiting/results.json, writes fig_kept.png and .pdf beside it
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "runs/v2/waiting")
ALONE, WITH, INK, SOFT = "#8a8a86", "#2a78d6", "#1f1f1d", "#6b6b67"
PUBLISHED = {"StrongSORT": "IEEE TMM 2023", "Deep OC-SORT": "ICIP 2023", "BoostTrack++": "arXiv 2024",
             "Hybrid-SORT": "AAAI 2024", "FastTracker": "arXiv 2025", "OC-SORT": "CVPR 2023"}
PANELS = (("target", "Behind a bus or truck"), ("other", "All other occlusions"))


def rows(J):
    """[(name, arm alone, arm with the waiting list)], from the weakest to the strongest, ours last. The setting of every
    tracker is the one chosen in tools/waiting_test.py."""
    A, c = J["arms"], J["chosen"]
    names = sorted((k for k in c if k != "ours"), key=lambda k: A[c[k]]["other_kept"])
    return [(k, c[k], f"{c[k]} + waiting list") for k in names] + [("Ours", None, c["ours"])]


def table(J):
    """The main table, as it stands on the front page and in the result document."""
    A = J["arms"]
    n, o = (A[J["chosen"]["ours"]][k] for k in ("target", "other"))
    line = lambda name, v: (f"| {name} | {v['target_kept']} | {v['other_kept']} | {v['IDF1']:.1f} | {v['HOTA']:.1f} | {v['IDSW']:,} |")
    out = [f"| Tracker, all on the same boxes | Kept behind a bus or truck, of {n} | Kept in other occlusions, of {o} | IDF1 | HOTA | "
           "Identity switches |", "|---|---|---|---|---|---|"]
    for name, a, b in rows(J):
        if a:
            out += [line(f"{name} ({PUBLISHED[name]})", A[a]), line("+ our waiting list", A[b])]
        else:
            out.append(line("**Ours**", A[b]))
    return "\n".join(out)


def parts(J):
    """What each part of our tracker adds, starting from the public OC-SORT with the same score limit and memory."""
    A, ours = J["arms"], J["chosen"]["ours"]
    base = f"OC-SORT t0.5 {ours.split()[1]}"
    line = lambda name, v: f"| {name} | {v['target_kept']} | {v['other_kept']} | {v['IDF1']:.1f} | {v['HOTA']:.1f} |"
    return "\n".join(["| Step | Kept behind a bus or truck | Kept in other occlusions | IDF1 | HOTA |", "|---|---|---|---|---|",
                      line("OC-SORT", A[base]), line("+ its own option for low-score boxes", A[f"{base} low"]),
                      line("+ known road users shown again at once", A[f"{ours}, no re-match"]),
                      line("+ waiting list, by place, size and time", A[f"{ours}, place only"]),
                      line("+ look = **ours**", A[ours])])


def main():
    with open(os.path.join(OUT, "results.json")) as f:
        J = json.load(f)
    arms, R = J["arms"], rows(J)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 0.42 * len(R) + 1.35), sharey=True)
    for ax, (key, title) in zip(axes, PANELS):
        n = arms[R[0][1]][key]
        for y, (name, a, b) in enumerate(R):
            q = arms[b][f"{key}_kept"]
            if a:
                p = arms[a][f"{key}_kept"]
                ax.plot([100 * p / n, 100 * q / n], [y, y], color=WITH, lw=1.6, alpha=0.45, zorder=1)
                ax.scatter(100 * p / n, y, s=46, color=ALONE, edgecolor="white", lw=1.2, zorder=2)
                ax.annotate(f"{p}", (100 * p / n, y), (-7 if q >= p else 7, 0), textcoords="offset points", va="center",
                            ha="right" if q >= p else "left", color=SOFT, fontsize=8)
            ax.scatter(100 * q / n, y, s=58 if a else 80, color=WITH, edgecolor="white", lw=1.2, zorder=3)
            ax.annotate(f"{q}", (100 * q / n, y), (7 if not a or q >= p else -7, 0), textcoords="offset points", va="center",
                        ha="left" if not a or q >= p else "right", color=INK, fontsize=8, fontweight="normal" if a else "bold")
        ax.set_title(f"{title} ({n})", loc="left", fontsize=9.5, color=INK)
        ax.set_xlim(0, 65)
        ax.set_xlabel("identities kept, %", color=SOFT)
        ax.grid(axis="x", color="#e6e6e2", lw=0.8); ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=SOFT)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c9c9c4")
    axes[0].set_yticks(range(len(R)), [r[0] for r in R], color=INK)
    axes[0].set_ylim(-0.6, len(R) - 0.4)
    h = [axes[0].scatter([], [], s=46, color=ALONE), axes[0].scatter([], [], s=58, color=WITH)]
    fig.legend(h, ["tracker alone", "with our waiting list"], loc="upper right", ncol=2, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.99, 1.0), labelcolor=INK, handletextpad=0.2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for e in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_kept.{e}"), dpi=200, metadata={"CreationDate": None} if e == "pdf" else None)
    print(table(J), parts(J), sep="\n\n")


if __name__ == "__main__":
    main()
