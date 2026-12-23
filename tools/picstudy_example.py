"""
tools/picstudy_example.py - draws one picture of the picture test with the comparison on it: the two-wheelers beside a bus or
truck, their partners of the same size, and which of them a detector found.

    python tools/picstudy_example.py --frame 12 [--detector COCO] [--cover X Y W H] [--out runs/v2/pictures/example.jpg]

--frame is the picture's number in configs/pictures_list.csv. The pictures are not in this repository: run the fetch stage of
tools/picstudy_run.py first. BMD-45 is CC BY 4.0, so a drawn picture must name its source and say that it was cropped and marked.
--cover hides a number plate: that part of the picture gets one colour, its own average. Give it once per plate.
"""
import os, sys, argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                  # noqa: E402
import pandas as pd                              # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from p23 import detstudy as DS, picstudy as PS   # noqa: E402

FOUND, MISSED, VEHICLE = "#257de0", "#f47230", "#ffffff"       # blue and orange as in the figures


def compared(name, boxes, dets, det, S, P):
    """The two-wheelers of the main comparison in one picture -> [(role, found, box)], and the buses and trucks beside them.
    role: "beside" (beside a bus or truck) or "partner"."""
    q = PS.to_sequence([name], {name: boxes})
    B, _ = PS.table(q, {"D": dets.assign(frame=1)}, {"D": det}, S, P)
    pairs = PS.partners(B, "big", ["other", "clear"], P["size_ratio"], S["vis_edges"][0])
    box = q.gt_all.set_index("id")[PS.BOX]
    near, part = {i for i, _ in pairs}, {int(k) for _, j in pairs for k in j}
    out = [(role, bool(B.hit_D[k] >= S["conf"]), tuple(box.loc[B.id[k]])) for role, rows in (("beside", near), ("partner", part)) for k in sorted(rows)]
    big = q.gt_all[q.gt_all.cls.isin(DS.ids_for(q.class_names, P["classes"]["big"]))]
    reach = [any(DS.gap_matrix(PS.C.to_xyxy([b]), PS.C.to_xyxy([v]))[0, 0] <= S["near_mult"] * b[3] for r, _, b in out if r == "beside") for v in big[PS.BOX].values]
    return out, [tuple(v) for v in big[PS.BOX].values[reach]] if len(big) else []


def draw(image, marks, vehicles, path, detector):
    """The part of the picture that holds every marked box, with the boxes drawn on it."""
    every = [b for _, _, b in marks] + vehicles
    pad = 0.6 * max(b[3] for _, _, b in marks)
    H, W = image.shape[:2]
    x1, y1 = max(0, min(b[0] for b in every) - pad), max(0, min(b[1] for b in every) - pad)
    x2, y2 = min(W, max(b[0] + b[2] for b in every) + pad), min(H, max(b[1] + b[3] for b in every) + pad)
    w = 7.0
    fig, ax = plt.subplots(figsize=(w, w * (y2 - y1) / (x2 - x1)))
    ax.imshow(image, interpolation="lanczos")
    for x, y, bw, bh in vehicles:
        ax.add_patch(plt.Rectangle((x, y), bw, bh, fill=False, ec=VEHICLE, lw=1.5, ls=(0, (4, 3))))
    for role, ok, (x, y, bw, bh) in marks:
        c = FOUND if ok else MISSED
        ax.add_patch(plt.Rectangle((x, y), bw, bh, fill=False, ec=c, lw=2.5))
        ax.text(x + bw / 2, max(y - 4, y1 + 12), f"{'beside' if role == 'beside' else 'partner'}: {'found' if ok else 'missed'}", ha="center", va="bottom", fontsize=7, color="white",
                bbox=dict(facecolor=c, edgecolor="none", pad=1.5), clip_on=True)
    ax.set_xlim(x1, x2); ax.set_ylim(y2, y1); ax.axis("off")
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0, pil_kwargs=dict(quality=88), metadata=None)
    plt.close(fig)
    return f"{detector}: " + ", ".join(f"{sum(ok for r, ok, _ in marks if r == role)} of {sum(r == role for r, _, _ in marks)} {word} found" for role, word in (("beside", "beside a bus or truck"), ("partner", "partners")))


def cover(image, parts):
    """A copy of the picture in which each part (x, y, w, h) has one colour, its own average."""
    out = image.copy()
    for x, y, w, h in parts:
        out[y:y + h, x:x + w] = out[y:y + h, x:x + w].mean((0, 1))
    return out


def main():
    import picstudy_run as RUN
    import yaml
    from p23.util import load_config
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame", type=int, required=True)
    ap.add_argument("--detector", default="COCO")
    ap.add_argument("--cover", type=int, nargs=4, action="append", default=[], metavar=("X", "Y", "W", "H"), help="a number plate to hide, in pixels of the whole picture")
    ap.add_argument("--runs", default=os.path.join(ROOT, "runs", "v2", "pictures"), help="folder with the detectors' boxes")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "v2", "pictures", "example.jpg"))
    a = ap.parse_args()
    S = load_config(os.path.join(ROOT, "configs", "default.yaml"))["detection_study"]
    with open(os.path.join(ROOT, "configs", "pictures.yaml"), encoding="utf-8") as f:
        P = yaml.safe_load(f)
    picture = pd.read_csv(os.path.join(ROOT, P["pictures"])).set_index("frame").picture[a.frame]
    name, det = os.path.basename(picture), {**S["detectors"], **P["more_detectors"]}[a.detector]
    d = pd.read_csv(RUN.cache(a.runs, a.detector, S["imgsz"]))
    marks, vehicles = compared(name, RUN.labels(P["test"])[0][name], d[d.frame == a.frame], det, S, P)
    if not marks:
        sys.exit(f"picture {a.frame} has no two-wheeler in the main comparison")
    print(draw(cover(plt.imread(RUN.local(P, picture)), a.cover), marks, vehicles, a.out, a.detector), "->", a.out)


if __name__ == "__main__":
    main()
