"""p23/figures.py - every figure in the report, drawn from the result tables.

Colours: one fixed colour per tracker arm (validated for colour-blind separation);
causes and data sources use their own colours. Every bar carries its value as text.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import core as C

ARM_COLOR = {C.ARM_A: "#2a78d6", C.ARM_AP: "#eb6834", C.ARM_B: "#1baf7a", C.ARM_C: "#eda100", C.ARM_O: "#e87ba4"}
CAUSE_COLOR = {"occlusion": "#008300", "detector miss": "#6250d6", "association": "#e34948"}
SOURCE_COLOR = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dc"

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 220, "font.size": 10, "axes.edgecolor": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "legend.frameon": False})


def _save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def rankings(A, B, inp, path, title):
    """MOTA, IDF1 and event survival S for each arm: does the ranking hold at occlusion events?"""
    a = A[A.input == inp].set_index("arm"); b = B[B.input == inp].set_index("arm")
    arms = [x for x in ARM_COLOR if x in a.index]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
    for ax, (lab, vals) in zip(axes, [("MOTA", [a.loc[x, "MOTA"] for x in arms]),
                                      ("IDF1", [a.loc[x, "IDF1"] for x in arms]),
                                      ("Event survival S (x100)", [100 * b.loc[x, "S"] for x in arms])]):
        y = np.arange(len(arms))
        ax.barh(y, vals, color=[ARM_COLOR[x] for x in arms], height=0.64)
        for yi, v in zip(y, vals):
            ax.text(max(v, 0) + 1, yi, f"{v:.1f}", va="center", fontsize=9, color=INK)
        ax.set_yticks(y); ax.set_yticklabels([x.strip() for x in arms] if ax is axes[0] else [])
        ax.invert_yaxis(); ax.set_xlim(min(0, min(vals) - 5), max(105, max(vals) + 12)); ax.set_title(lab)
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"{title}: {inp} boxes", x=0.01, ha="left", fontsize=9.5, color=MUTED)
    _save(fig, path)


def gap_sweep(Sk, ci, ks, path, title, long_life=90):
    """Identity survival against the length of an injected gap: one panel per tracker.

    Solid line + 95% band: the tracker keeps a lost track for `long_life` frames (longer
    than any gap), so the curve measures its motion prediction. Dashed: its public
    default lifetime, which mostly restates that setting.
    """
    trackers = [("SORT", "#2a78d6", "o"), ("ByteTrack", "#1baf7a", "s"), ("OC-SORT", "#e87ba4", "D")]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
    for ax, (tr, col, mk) in zip(axes, trackers):
        for arm in [a for a in Sk.index if a.split(",")[0] == tr]:
            y = [Sk.loc[arm, k] for k in ks]
            lab = arm.split(", ", 1)[1]
            if arm.endswith(f"{long_life} frames"):
                lo = [ci[arm][k][0] for k in ks]; hi = [ci[arm][k][1] for k in ks]
                ax.fill_between(ks, lo, hi, color=col, alpha=0.13, lw=0)
                ax.plot(ks, y, color=col, lw=2, marker=mk, ms=6, mec="white", mew=1.3, label=lab)
            else:
                ax.plot(ks, y, color=col, lw=1.3, ls=(0, (4, 3)), label=lab)
        ax.axhline(0.5, color=MUTED, lw=0.8)
        ax.set_xscale("log"); ax.set_xticks(ks); ax.set_xticklabels(ks); ax.minorticks_off()
        ax.set_ylim(-0.03, 1.05); ax.set_xlabel("injected gap k (frames)"); ax.set_title(tr)
        ax.legend(loc="lower left", fontsize=8)
    axes[0].set_ylabel("identity survival S(k)")
    fig.suptitle(f"How long can an object stay hidden? {title}, oracle boxes; line at S = 0.5", x=0.01, ha="left",
                 fontsize=9.5, color=MUTED)
    _save(fig, path)


def second_association(ST, inputs, path, title):
    """Survival with and without ByteTrack's low-score round, partial vs full occlusions."""
    t = ST[(ST.stratum == "depth") & ST.arm.isin([C.ARM_B, C.ARM_C])]
    groups = [(i, d) for i in inputs if i in set(t.input) for d in ("partial", "full")]
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    for j, arm in enumerate([C.ARM_B, C.ARM_C]):
        v = [t[(t.input == i) & (t.value == d) & (t.arm == arm)].S.mean() for i, d in groups]
        n = [t[(t.input == i) & (t.value == d) & (t.arm == arm)].events.sum() for i, d in groups]
        x = np.arange(len(groups)) + (j - 0.5) * 0.37
        ax.bar(x, np.nan_to_num(v), 0.34, color=ARM_COLOR[arm], label=arm.strip())
        for xi, vi, ni in zip(x, v, n):
            if vi == vi:
                ax.text(xi, vi + 0.02, f"{vi:.2f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{i}\n{'partial (0.5-0.9)' if d == 'partial' else 'full (>=0.9)'}" for i, d in groups], fontsize=8.5)
    ax.set_ylim(0, 1.15); ax.set_ylabel("event survival S"); ax.grid(axis="x", visible=False)
    ax.set_title(f"Ablation: ByteTrack's second association ({title})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    _save(fig, path)


def switch_causes(SW, inputs, path, title):
    """Identity switches per arm, split by the automatically diagnosed cause."""
    order = [(i, a) for i in inputs for a in ARM_COLOR if ((SW.input == i) & (SW.arm == a)).any()]
    fig, ax = plt.subplots(figsize=(8.2, 0.34 * len(order) + 1.5))
    left = np.zeros(len(order))
    for c, col in CAUSE_COLOR.items():
        v = np.array([SW[(SW.input == i) & (SW.arm == a)][c].iloc[0] for i, a in order], float)
        ax.barh(range(len(order)), v, left=left, color=col, height=0.66, label=c, edgecolor="white", linewidth=1.5)
        left += v
    for y, tot in enumerate(left):
        ax.text(tot + max(left.max(), 1) * 0.01 + 0.2, y, f"{int(tot)}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([f"{i} / {a.strip()}" for i, a in order], fontsize=8.5)
    ax.invert_yaxis(); ax.set_xlabel("identity switches"); ax.grid(axis="y", visible=False)
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.set_title(f"Identity switches by diagnosed cause ({title})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12 - 2.0 / (0.34 * len(order) + 1.5) * 0.1), ncol=3)
    _save(fig, path)


def occlusion(stats, path):
    """O5: how much of each source is hidden, with one definition (Eq. 1) for all."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw=dict(width_ratios=[1, 1.3]))
    names = [s["source"] for s in stats]
    v = [100 * s["share_hidden_50"] for s in stats]
    cols = SOURCE_COLOR[:len(stats)]
    a1.barh(range(len(stats)), v, color=cols, height=0.6)
    for i, (x, s) in enumerate(zip(v, stats)):
        a1.text(x + 0.5, i, f"{x:.1f}%  ({s['objects_per_frame']:.1f} obj/frame)", va="center", fontsize=8.5)
    a1.set_yticks(range(len(stats))); a1.set_yticklabels(names); a1.invert_yaxis()
    a1.set_xlim(0, max(v) * 1.9 + 1); a1.set_xlabel("% of boxes at least half hidden")
    a1.set_title("Share of road users >= 50% hidden"); a1.grid(axis="y", visible=False)
    grid = np.linspace(0, 1, 101)
    for s, col in zip(stats, cols):
        o = np.sort(np.asarray(s["occ_values"]))
        a2.plot(grid, 1 - np.searchsorted(o, grid, side="left") / max(len(o), 1), color=col, lw=2, label=s["source"])
    a2.set_xlabel("hidden fraction (Eq. 1)"); a2.set_ylabel("share of boxes at least this hidden")
    a2.set_yscale("log"); a2.set_ylim(1e-3, 1.05); a2.set_title("How hidden: complementary distribution")
    a2.legend(loc="lower left", fontsize=8.5)
    _save(fig, path)


def case_montage(case, strips, path, n=4):
    """The first n case-study strips stacked, each labelled with its switch number, cause and class."""
    import cv2
    allrows = [(i, r, p) for i, (r, p) in enumerate(zip(case.itertuples(), strips)) if p]
    # one switch of each cause first (round robin), so the figure shows every kind of failure
    by = {}
    for t in allrows:
        by.setdefault(t[1].cause, []).append(t)
    rows = []
    while len(rows) < n and any(by.values()):
        for c in list(by):
            if by[c] and len(rows) < n:
                rows.append(by[c].pop(0))
    rows.sort(key=lambda t: t[0])
    if not rows:
        return None
    W = 1600
    tiles = []
    for i, r, p in rows:
        im = cv2.imread(p)
        im = cv2.resize(im, (W, max(1, int(im.shape[0] * W / im.shape[1]))))
        bar = np.full((44, W, 3), 255, np.uint8)
        cv2.putText(bar, f"Switch {i + 1}: {r.cause} ({case['class'].iloc[i] if 'class' in case else ''}), frames {r.from_frame}-{r.frame}, "
                         f"id {r.old_id} -> {r.new_id}", (8, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (20, 20, 20), 2)
        tiles += [bar, im]
    cv2.imwrite(path, np.vstack(tiles))
    return path
