"""
tools/picstudy_explore.py - looks at the picture test that were NOT planned. They came after the one analysis, they can suggest
the next question, and they prove nothing.

    python tools/picstudy_explore.py [--out runs/v2/pictures]

Reads the saved boxes of the detectors and the labels, and writes <out>/exploratory.json:
  1. found by hidden share and by height;
  2. partly hidden two-wheelers against mostly visible ones of the same size in the same picture;
  3. the main comparison with ridden two-wheelers only, because those away from the bus may be parked more often;
  4. the main comparison by distance to the bus or truck in the picture, because "beside" may be too loose;
  5. UVH-26 and COCO at the same precision;
  6. the giant boxes that UVH-26 draws around small two-wheelers, and both detectors without such boxes.
"""
import os, sys, argparse
import numpy as np
import pandas as pd
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from p23 import core as C, detstudy as DS, picstudy as PS    # noqa: E402
from p23.util import load_config, dump                       # noqa: E402

TWO = ("UVH-26", "COCO")
AWAY = {"touching": (-1, 0), "up to a quarter of its height away": (0, 0.25), "a quarter to a half": (0.25, 0.5), "a half to one": (0.5, 1)}
SHARES, HEIGHTS = [0, 0.05, 0.25, 0.5, 0.75, 0.9, 1.0001], [0, 48, 64, 96, 128, 192, 10000]


def bands(B, column, edges, t):
    """Two-wheelers and the percentage found, per band of a column."""
    x = B.assign(band=pd.cut(B[column], edges, right=False))
    return [dict(low=float(b.left), high=float(b.right), two_wheelers=len(g), **{n: round(100 * float((g[f"hit_{n}"] >= t).mean()), 1) for n in TWO})
            for b, g in x.groupby("band", observed=True)]


def hidden_pairs(B, S, P):
    """Every partly hidden two-wheeler with the mostly visible ones of its size in the same picture."""
    return PS.partners(B.assign(side=B.vis, occ=0.0), "partly", ["visible"], P["size_ratio"], 1.0)


def ridden(B, seq, persons):
    """For every two-wheeler: does at least half of a found person lie inside its label?"""
    box, per = seq.gt_all.set_index(["frame", "id"])[PS.BOX], dict(tuple(persons.groupby("frame")))
    out = np.zeros(len(B), bool)
    for f, x in B.groupby("frame"):
        if f in per:
            g = C.to_xyxy(box.loc[[(f, i) for i in x.id]].values)
            out[x.index] = (_inside(C.to_xyxy(per[f][PS.BOX].values), g) >= 0.5).any(0)
    return out


def _inside(a, b):
    """Share of each box of a that lies inside each box of b."""
    w = np.clip(np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]), 0, None)
    return w.prod(-1) / np.maximum((a[:, 2:] - a[:, :2]).prod(-1), 1e-9)[:, None]


def giant(d, t):
    """Boxes of at least score t that hold another such box less than a quarter of their size (90% of it lies inside)."""
    out = np.zeros(len(d), bool)
    d = d.assign(row=np.arange(len(d)))[d.conf.to_numpy() >= t]
    for _, x in d.groupby("frame"):
        b = C.to_xyxy(x[PS.BOX].values)
        area = (b[:, 2:] - b[:, :2]).prod(1)
        out[x.row] = ((_inside(b, b) >= 0.9) & (area[:, None] < 0.25 * area[None])).any(0)
    return out


def explore(S, P, seq, group, dets):
    two, t = {n: S["detectors"][n] for n in TWO}, S["conf"]
    pair = {n: dets[n] for n in TWO}
    B, D = PS.table(seq, pair, two, S, P)
    far, e = ["other", "clear"], S["vis_edges"][0]
    beside = lambda B: ((B.vis == "visible") & (B.side == "big")).to_numpy()
    R = dict(note="not planned; made after the analysis", by_hidden_share=bands(B, "occ", SHARES, t), by_height_mostly_visible=bands(B[B.vis == "visible"], "h", HEIGHTS, t))
    R["partly_hidden_against_mostly_visible"] = PS.compare(B, hidden_pairs(B, S, P), group, TWO, t, S, P)
    B["ridden"] = ridden(B, seq, dets["RT-DETR-X"][lambda d: (d.cls == "person") & (d.conf >= S["rider_conf"])])
    vis = B[B.vis == "visible"]
    R["ridden_share_percent"] = {k: round(100 * float(g.ridden.mean()), 1) for k, g in vis.groupby("side")}
    only = B.assign(side=np.where(B.ridden, B.side, "parked or unclear"))
    R["main_comparison_ridden_only"] = PS.compare(only, PS.partners(only, "big", far, P["size_ratio"], e), group, TWO, t, S, P)
    R["main_comparison_by_distance"], away = {}, B.gap / B.h
    for name, (low, high) in AWAY.items():
        some = B.assign(side=np.where((B.side == "big") & ~((away > low) & (away <= high)), "beside, another distance", B.side))
        pairs = PS.partners(some, "big", far, P["size_ratio"], e)
        if pairs:
            R["main_comparison_by_distance"][name] = PS.compare(some, pairs, group, TWO, t, S, P)
    same, at = DS.equal_precision_thresholds(D, S)
    E = B.assign(**{f"hit_{n}": B[f"hit_{n}"].where(B[f"hit_{n}"] >= at[n]) for n in TWO})
    R["same_precision"] = dict(precision=same, score_at_least=at, beside_a_bus_or_truck=PS.found(E, beside(E), group, TWO, 0.0, S, P))
    names = {n: d.cls.isin(two[n]["tw"]) for n, d in pair.items()}
    big = {n: pd.Series(False, d.index) for n, d in pair.items()}
    for n, d in pair.items():
        big[n][names[n]] = giant(d[names[n]], t)
    B2, D2 = PS.table(seq, {n: d[~big[n]] for n, d in pair.items()}, two, S, P)
    count = {n: int((names[n] & (d.conf >= t)).sum()) for n, d in pair.items()}
    R["giant_boxes"] = dict(two_wheeler_boxes=count, giant={n: int(big[n].sum()) for n in TWO}, precision={n: DS.precision(D[n], t) for n in TWO},
                            precision_without={n: DS.precision(D2[n], t) for n in TWO}, beside_a_bus_or_truck_without=PS.found(B2, beside(B2), group, TWO, t, S, P))
    return R


def main():
    import picstudy_run as RUN
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "v2", "pictures"))
    a = ap.parse_args()
    if not os.path.exists(os.path.join(a.out, "results.json")):
        sys.exit("the planned analysis comes first: python tools/picstudy_run.py analyse")
    S = load_config(os.path.join(ROOT, "configs", "default.yaml"))["detection_study"]
    with open(os.path.join(ROOT, "configs", "pictures.yaml"), encoding="utf-8") as f:
        P = yaml.safe_load(f)
    lst = pd.read_csv(os.path.join(ROOT, P["pictures"]))
    seq = PS.to_sequence([os.path.basename(p) for p in lst.picture], RUN.labels(P["test"])[0])
    R = explore(S, P, seq, lst.group.to_numpy(), {n: pd.read_csv(RUN.cache(a.out, n, S["imgsz"])) for n in (*TWO, "RT-DETR-X")})
    dump(R, os.path.join(a.out, "exploratory.json"))
    print("wrote", os.path.join(a.out, "exploratory.json"))


if __name__ == "__main__":
    main()
