"""
p23/picstudy.py - the picture test: are two-wheelers beside a bus or truck missed more often than others?

Rules: docs/v2_pictures_preregistration.md. Settings: configs/pictures.yaml. Run it with tools/picstudy_run.py.

Hidden share, "beside", the rider rule and the matching are the detection study's own, used unchanged (p23/detstudy.py,
p23/core.py). This file adds what single pictures need: which pictures take part, which two-wheelers are compared with
which, and intervals over pictures. The pictures are treated as the frames of one long "video": picture k of the list
is frame k.
"""
import os, json, collections, contextlib
import numpy as np
import pandas as pd

from p23 import core as C, detstudy as DS

BOX = ["x", "y", "w", "h"]


# ----------------------------------------------------------------------------
# labels, and the choice of pictures (no detector is involved)
# ----------------------------------------------------------------------------
def read_labels(path):
    """A COCO-style label file -> ({picture: [(class, x, y, w, h), ...]}, {picture: its path in the dataset}).

    A picture is known by its file name. BMD-45 and UVH-26 number their pictures from one common list, so the same name
    is the same picture (rules, Section 3)."""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    cls = {c["id"]: c["name"] for c in d["categories"]}
    where = {i["id"]: i["file_name"] for i in d["images"]}
    name = {k: os.path.basename(p) for k, p in where.items()}
    if len(set(name.values())) != len(name):
        raise ValueError(f"{path}: two pictures have the same file name")
    boxes = {n: [] for n in name.values()}
    for a in d["annotations"]:
        boxes[name[a["image_id"]]].append((cls[a["category_id"]], *map(float, a["bbox"])))
    return boxes, {name[k]: p for k, p in where.items()}


def to_sequence(names, boxes):
    """The pictures, in this order, as a Sequence with the hidden share of every box (Eq. 1)."""
    classes = sorted({b[0] for n in names for b in boxes[n]})
    num = {c: i + 1 for i, c in enumerate(classes)}
    rows = [(k, i, *b[1:], 1, num[b[0]], 1.0) for k, n in enumerate(names, 1) for i, b in enumerate(boxes[n], 1)]
    g = pd.DataFrame(rows, columns=C.GT_COLS)
    q = C.Sequence("pictures", g, g.copy(), len(names), class_names={i: c for c, i in num.items()})
    return C.add_occlusion(q)


def beside(seq, tw, others, mult):
    """For every two-wheeler: is a box of `others` within mult x its height, and does it stand in front of all of those
    (its bottom edge is not higher than theirs, so none of them can be covering it)? -> {(frame, id): (beside, in front)}"""
    a, b = DS.ids_for(seq.class_names, tw), DS.ids_for(seq.class_names, others)
    out = {}
    for f, x in seq.gt_all.groupby("frame"):
        t = x[x.cls.isin(a)]
        tb, ob = C.to_xyxy(t[BOX].values), C.to_xyxy(x[x.cls.isin(b)][BOX].values)
        reach = DS.gap_matrix(tb, ob) <= mult * t.h.to_numpy()[:, None]
        front = (~reach | (ob[None, :, 3] <= tb[:, None, 3])).all(1)
        out.update({(int(f), int(i)): (bool(r), bool(r and q)) for i, r, q in zip(t.id, reach.any(1), front)})
    return out


class Layouts:
    """Finds the pictures that hold the same boxes as a given picture."""

    def __init__(self, boxes):
        self.names = [n for n in boxes if boxes[n]]
        who = np.repeat(np.arange(len(self.names)), [len(boxes[n]) for n in self.names])
        xy = _xyxy([b for n in self.names for b in boxes[n]])
        o = np.argsort(xy[:, 0], kind="stable")
        self.who, self.xy = who[o], xy[o]

    def like(self, boxes, iou, share, least):
        """Names of the pictures in which at least `share` of these boxes have a box with IoU >= iou. A picture with
        fewer than `least` boxes says too little and is like no other."""
        if len(boxes) < least:
            return []
        n = collections.Counter()
        for b in _xyxy(boxes):
            w = b[2] - b[0]               # IoU >= iou bounds how far the left edges can lie apart
            i, j = np.searchsorted(self.xy[:, 0], [b[0] - (1 - iou) / iou * w - 1e-6, b[0] + (1 - iou) * w + 1e-6])
            hit = C.iou_matrix(b[None], self.xy[i:j])[0] >= iou
            n.update(set(self.who[i:j][hit].tolist()))
        return sorted(self.names[k] for k, m in n.items() if m >= share * len(boxes))


def _xyxy(boxes):
    return C.to_xyxy(np.array([b[1:] for b in boxes], float).reshape(-1, 4))


def choose(val, seen, S, P):
    """Which pictures take part (rules, Section 3) -> (names in order, a group number for each, the counts).

    Pictures that show the same scene (Layouts.like, in either direction) share a group: they are resampled together."""
    L = P["layout"]
    n = {"labelled": len(val)}
    new = [x for x in sorted(val, key=lambda x: int(os.path.splitext(x)[0])) if x not in seen]
    n["not in UVH-26 by name"] = len(new)
    q = to_sequence(new, val)
    by = beside(q, P["classes"]["tw"], P["classes"]["big"], S["near_mult"])
    occ = {(int(f), int(i)): o for f, i, o in zip(q.gt_all.frame, q.gt_all.id, q.gt_all.occ)}
    use = {f for (f, i), (yes, _) in by.items() if yes and occ[f, i] < S["vis_edges"][1]}
    new = [x for f, x in enumerate(new, 1) if f in use]
    n["with a two-wheeler beside a bus or truck"] = len(new)
    old = Layouts(seen)
    new = [x for x in new if not old.like(val[x], **L)]
    n["not the scene of a UVH-26 picture"] = len(new)
    new = [x for x in new if int(os.path.splitext(x)[0]) not in P["looked_at"]]
    n["not opened while planning"] = len(new)
    own, head = Layouts({x: val[x] for x in new}), {x: x for x in new}

    def top(x):
        while head[x] != x:
            x = head[x]
        return x
    for x in new:
        for y in own.like(val[x], **L):
            head[top(x)] = top(y)
    ids = {h: i for i, h in enumerate(dict.fromkeys(top(x) for x in new), 1)}
    n["groups of pictures"] = len(ids)
    return new, [ids[top(x)] for x in new], n


# ----------------------------------------------------------------------------
# matching
# ----------------------------------------------------------------------------
@contextlib.contextmanager
def lenient(P, thr):
    """While this is open, a detected box that lies mostly inside a labelled two-wheeler also matches it.

    COCO boxes the vehicle without its rider, and the labels include the rider. If the rider is not found, the joined
    box is too small, and a two-wheeler that was found counts as missed. This check shows how much that matters."""
    strict = DS.pair_score

    def score(d, dj, g, gj):
        s = strict(d, dj, g, gj)
        w = np.minimum(d[:, None, 2:], g[None, :, 2:]) - np.maximum(d[:, None, :2], g[None, :, :2])
        inside = np.where((w > 0).all(-1), w.prod(-1), 0) / np.maximum((d[:, 2:] - d[:, :2]).prod(-1), 1e-9)[:, None]
        tall = (d[:, 3] - d[:, 1])[:, None] >= P["lenient"]["height"] * (g[:, 3] - g[:, 1])[None]
        return np.where((inside >= P["lenient"]["inside"]) & tall, np.maximum(s, thr), s)
    DS.pair_score = score
    try:
        yield
    finally:
        DS.pair_score = strict


def table(seq, dets, detectors, S, P):
    """Every labelled two-wheeler with the score of its match by each detector (hit_<name>, NaN if missed), and each
    detector's own two-wheeler boxes. dets: {detector: DataFrame frame, x, y, w, h, conf, cls}.

    side: big (beside a bus or truck), other (beside another vehicle, but no bus or truck) or clear.
    front: it stands in front of every bus and truck beside it.
    near, vis: the locked words for beside a bus or truck and for the hidden share (detstudy.add_cells)."""
    B, D = None, {}
    groups = dict(tw=P["classes"]["tw"], big=P["classes"]["big"], person=[], skip=[])
    for n, det in detectors.items():
        g, D[n] = DS.evaluate(seq, dets[n], groups, {"tw": det["tw"], "person": det["person"]}, S)
        g = g.rename(columns={"hit": f"hit_{n}"})
        B = g if B is None else B.merge(g[["frame", "id", f"hit_{n}"]], on=["frame", "id"], how="outer", validate="1:1")
    B = DS.add_cells(B, S)
    key = list(zip(B.frame, B.id))
    big, other = (beside(seq, P["classes"]["tw"], P["classes"][k], S["near_mult"]) for k in ("big", "other"))
    B["side"] = ["big" if big[k][0] else "other" if other[k][0] else "clear" for k in key]
    B["front"] = [big[k][1] for k in key]
    w = seq.gt_all.set_index(["frame", "id"]).w
    B["w"] = [float(w[k]) for k in key]
    return B, D


def labels_fit(seq, det, S, P):
    """Share of the tall, uncovered cars, buses and trucks in the labels that have a COCO car, bus or truck box on them.
    Labels and pictures that do not belong together would give almost none. No two-wheeler is looked at."""
    g = seq.gt_all[seq.gt_all.cls.isin(DS.ids_for(seq.class_names, P["fit"]["classes"]))
                   & (seq.gt_all.h >= P["fit"]["height"]) & (seq.gt_all.occ < P["uncovered"])]
    d = dict(tuple(det[det.cls.isin(["car", "bus", "truck"]) & (det.conf >= S["conf"])].groupby("frame")))
    ok = [C.iou_matrix(C.to_xyxy(x[BOX].values), C.to_xyxy(d[f][BOX].values)).max(1) >= S["match_iou"] if f in d
          else np.zeros(len(x), bool) for f, x in g.groupby("frame")]
    ok = np.concatenate(ok) if ok else np.zeros(0, bool)
    return dict(boxes=int(len(ok)), found=float(ok.mean()) if len(ok) else 0.0)


# ----------------------------------------------------------------------------
# the comparison
# ----------------------------------------------------------------------------
def partners(B, side, sides, ratio, hidden_below, front=None):
    """Every two-wheeler of `side` with its partners: the two-wheelers of `sides` in the same picture whose height and
    width both differ by at most `ratio`. All have a hidden share below hidden_below. With front=True (or False), only
    those two-wheelers of `side` that stand (or do not stand) in front of the bus or truck. -> [(row, partner rows), ...]
    B must be numbered 0, 1, 2, ... (reset_index)."""
    s, out = B[B.occ < hidden_below], []
    for _, x in s.groupby("frame"):
        a, b = x[(x.side == side) & (True if front is None else x.front == front)], x[x.side.isin(sides)]
        for i, h, w in zip(a.index, a.h, a.w):
            far = np.maximum(np.abs(np.log(b.h.to_numpy() / h)), np.abs(np.log(b.w.to_numpy() / w)))
            j = b.index.to_numpy()[far <= np.log(ratio) + 1e-9]
            if len(j):
                out.append((i, j))
    return out


def resample(X, group, stat, S, level=95.0):
    """stat of the column sums of X, and its interval from resampling whole groups of pictures (as core.fast_cluster_boot)."""
    X = np.asarray(X, float)
    if not len(X):
        return float("nan"), [float("nan")] * 2
    _, inv = np.unique(np.asarray(group), return_inverse=True)
    m = inv.max() + 1
    sums = np.column_stack([np.bincount(inv, weights=c, minlength=m) for c in X.T])
    pick = np.random.default_rng(S["seed"]).integers(0, m, (S["n_boot"], m))
    with np.errstate(divide="ignore", invalid="ignore"):
        v = stat(*(c[pick].sum(1) for c in sums.T))
        return float(stat(*X.sum(0))), [float(x) for x in np.nanpercentile(v, [(100 - level) / 2, (100 + level) / 2])]


def wider(x, ci, P):
    """An interval around x, made wider by the guard (rules, Section 6)."""
    return [x + P["guard"] * (c - x) for c in ci]


def verdict(gap, ci, P):
    """The word for a gap: partners found minus these found."""
    (lo, hi), big = wider(gap, ci, P), P["large_gap"]
    if lo > 0:
        return "missed more often" if gap >= big else "missed slightly more often"
    if hi < 0:
        return "missed less often"
    return "no large difference" if -big < lo and hi < big else "not clear"


def change(gap, cg, share, cs, P):
    """Is the first detector's gap smaller than the second's? A detector that finds little cannot have a large gap, so
    this is said only if the gap in points and the share found relative to the partners both say it."""
    g, s = wider(gap, cg, P), wider(share, cs, P)
    if g[1] < 0 and s[0] > 0:
        return "smaller gap"
    return "larger gap" if g[0] > 0 and s[1] < 0 else "not clear"


def compare(B, pairs, group, detectors, t, S, P, level=95.0):
    """How often the two-wheelers of `pairs` and their partners are found, per detector.

    Each of these two-wheelers counts once and is set against the mean of its partners. gap = partners found minus these
    found; share = these found / partners found. With two detectors, also the first one's gap and share minus the
    second's. group: the group number of every picture, in order."""
    group = np.asarray(group)
    i = np.array([a for a, _ in pairs], int)
    cl = group[B.frame.to_numpy()[i] - 1] if len(i) else group[:0]
    out = dict(two_wheelers=len(i), pictures=int(B.frame.iloc[i].nunique()), partners=int(sum(len(j) for _, j in pairs)))
    X = {}
    for n in detectors:
        hit = (B[f"hit_{n}"] >= t).to_numpy(float)
        X[n] = np.column_stack([hit[i], [hit[j].mean() for _, j in pairs]]) if len(i) else np.zeros((0, 2))
        one = np.ones((len(i), 1))
        gap, ci = resample(np.hstack([X[n], one]), cl, lambda a, b, k: (b - a) / k, S, level)
        share, cs = resample(X[n], cl, lambda a, b: a / b, S, level)
        out[n] = dict(found=float(X[n][:, 0].mean()) if len(i) else float("nan"), partners_found=float(X[n][:, 1].mean()) if len(i) else float("nan"),
                      gap=gap, gap_interval=ci, share=share, share_interval=cs, level=level, verdict=verdict(gap, ci, P))
    if len(detectors) == 2:
        x, y = detectors
        Z = np.hstack([X[x], X[y], np.ones((len(i), 1))])
        g, cg = resample(Z, cl, lambda a, b, c, d, k: ((b - a) - (d - c)) / k, S)
        s, cs = resample(Z, cl, lambda a, b, c, d, k: a / b - c / d, S)
        out["difference"] = dict(of=f"{x} minus {y}", gap=g, gap_interval=cg, share=s, share_interval=cs, verdict=change(g, cg, s, cs, P))
    return out


def found(B, mask, group, detectors, t, S, P):
    """Share of the two-wheelers in mask that each detector finds, and the first detector's minus the second's."""
    group, s = np.asarray(group), B[mask]
    X = np.column_stack([(s[f"hit_{n}"] >= t).to_numpy(float) for n in detectors] + [np.ones(len(s))])
    cl = group[s.frame.to_numpy() - 1]
    out = dict(two_wheelers=len(s), pictures=int(s.frame.nunique()))
    for k, n in enumerate(detectors):
        out[n] = float(X[:, k].mean()) if len(s) else float("nan")
    if len(detectors) == 2:
        d, ci = resample(X, cl, lambda a, b, k: (a - b) / k, S)
        lo, hi = wider(d, ci, P)
        out["difference"] = dict(of=" minus ".join(detectors), value=d, interval=ci, verdict="more" if lo > 0 else "fewer" if hi < 0 else "not clear")
    return out
