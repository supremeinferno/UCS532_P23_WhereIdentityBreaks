"""p23/detstudy.py - v2 detection study: are two-wheelers near buses and trucks missed more often,
and do Indian-trained weights (UVH-26) miss fewer of them than COCO weights?

Pre-registered in docs/v2_detection_preregistration.md before any detector ran on the study videos.
The numbers (thresholds, cell edges, minimum sizes) live in configs/default.yaml under
detection_study; this file only implements the rules. Boxes are [x1, y1, x2, y2] in pixels.
Nothing here runs a detector, so every function is tested on synthetic boxes.
"""
import numpy as np
import pandas as pd
from p23.core import iou_matrix, to_xyxy, in_ignore, fast_cluster_boot


# ----------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------
def gap_matrix(a, b):
    """Shortest distance between each box of a and each box of b (0 when they touch or overlap)."""
    a = np.asarray(a, float).reshape(-1, 4); b = np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.full((len(a), len(b)), np.inf)
    dx = np.maximum(0, np.maximum(b[None, :, 0] - a[:, None, 2], a[:, None, 0] - b[None, :, 2]))
    dy = np.maximum(0, np.maximum(b[None, :, 1] - a[:, None, 3], a[:, None, 1] - b[None, :, 3]))
    return np.hypot(dx, dy)


def join_riders(veh, per, min_overlap=0.5, below=0.1):
    """Each vehicle box joined with the person boxes riding it (one box per vehicle).

    A person rides a vehicle when all three hold, on the bare boxes:
      1. they overlap horizontally by at least min_overlap of the narrower box's width;
      2. the person's bottom edge lies between the vehicle's top and its bottom + below x its height;
      3. the person's top edge is above the vehicle's top edge.
    A person who fits several vehicles rides the one it overlaps most horizontally (the first on ties).
    A vehicle may carry several people. Vehicles without riders keep their own box.
    """
    veh = np.asarray(veh, float).reshape(-1, 4); per = np.asarray(per, float).reshape(-1, 4)
    out = veh.copy()
    if len(veh) == 0 or len(per) == 0:
        return out
    h = veh[:, 3] - veh[:, 1]
    ovx = np.minimum(veh[:, None, 2], per[None, :, 2]) - np.maximum(veh[:, None, 0], per[None, :, 0])
    minw = np.minimum((veh[:, 2] - veh[:, 0])[:, None], (per[:, 2] - per[:, 0])[None, :])
    ok = ((ovx > 0) & (ovx >= min_overlap * minw)
          & (per[None, :, 3] >= veh[:, None, 1]) & (per[None, :, 3] <= veh[:, None, 3] + below * h[:, None])
          & (per[None, :, 1] < veh[:, None, 1]))
    best = np.where(ok, ovx, -np.inf).argmax(0)
    for j in np.flatnonzero(ok.any(0)):
        i = best[j]
        out[i, :2] = np.minimum(out[i, :2], per[j, :2])
        out[i, 2:] = np.maximum(out[i, 2:], per[j, 2:])
    return out


def pair_score(d, dj, g, gj):
    """Match score between detections and GT boxes: the best IoU over bare and rider-joined boxes,
    on both sides. This makes 'riders inside the box' and 'riders boxed separately' count alike."""
    return np.maximum.reduce([iou_matrix(d, g), iou_matrix(d, gj), iou_matrix(dj, g), iou_matrix(dj, gj)])


# ----------------------------------------------------------------------------
# class groups
# ----------------------------------------------------------------------------
def _norm(s):
    return str(s).lower().replace(" ", "").replace("-", "").replace("_", "")


def ids_for(names, wanted):
    """Class ids whose name is in wanted (names compared without case, spaces, '-' or '_')."""
    w = {_norm(x) for x in wanted}
    return {int(k) for k, v in names.items() if _norm(v) in w}


# ----------------------------------------------------------------------------
# one video, one detector
# ----------------------------------------------------------------------------
def evaluate(seq, dets, gt_groups, det_groups, P, frames=None):
    """Match one detector's boxes to one video's two-wheelers, frame by frame.

    seq        Sequence after core.add_occlusion (gt_all has occ), with seq.ignore regions
    dets       DataFrame: frame, x, y, w, h, conf, cls (class name), every class, conf >= P['min_conf']
    gt_groups  dict tw / big / person / skip -> GT class names
    det_groups dict tw / person -> detector class names
    frames     the frames the detector ran on (every k-th frame); default: every frame

    Returns (G, D):
    G  one row per GT two-wheeler box outside ignore regions, in EVERY frame: frame, id, cls, occ,
       h and gap (height of the rider-joined box, and its distance to the nearest bus or truck box),
       ev (True if the frame was evaluated) and hit (score of the matched detection; NaN if none or
       not evaluated). Full-frame rows set the minimum sizes; only ev rows give recall.
    D  one row per two-wheeler-class detection in the evaluated frames: frame, conf, label
       (tp, fp or ignored).

    Matching is greedy, highest score first, so the result at any score threshold t is exactly the
    first part of this one run: recall(t) = mean(hit >= t) over ev rows, precision(t) = tp / (tp + fp)
    over conf >= t.
    """
    names = seq.class_names
    tw, big = ids_for(names, gt_groups["tw"]), ids_for(names, gt_groups["big"])
    person, skip = ids_for(names, gt_groups["person"]), ids_for(names, gt_groups.get("skip", []))
    if not tw:
        raise ValueError(f"{seq.name}: none of the two-wheeler classes {gt_groups['tw']} is in {names}")
    g = seq.gt_all
    d = dets[dets.conf >= P["min_conf"]]
    dtw = d[d.cls.map(_norm).isin({_norm(x) for x in det_groups["tw"]})]
    dper = d[d.cls.map(_norm).isin({_norm(x) for x in det_groups.get("person", [])}) & (d.conf >= P["rider_conf"])]
    ev = set(range(1, int(seq.n_frames) + 1)) if frames is None else {int(f) for f in frames}
    dtw, dper = dtw[dtw.frame.isin(ev)], dper[dper.frame.isin(ev)]
    every = sorted(set(int(f) for f in g[g.cls.isin(tw)].frame) | set(int(f) for f in dtw.frame))
    gb, db, pb = (dict(tuple(x.groupby("frame"))) for x in (g, dtw, dper))
    thr = P["match_iou"]
    G, D = [], []
    for f in every:
        fr = gb.get(f); dd = db.get(f)
        if fr is not None:
            t = fr[fr.cls.isin(tw)]
            t = t[~in_ignore(t.frame.values, t[["x", "y", "w", "h"]].values, seq.ignore)]
            tb = to_xyxy(t[["x", "y", "w", "h"]].values)
            tj = join_riders(tb, to_xyxy(fr[fr.cls.isin(person)][["x", "y", "w", "h"]].values),
                             P["rider_min_overlap"], P["rider_below"])
            gap = gap_matrix(tj, to_xyxy(fr[fr.cls.isin(big)][["x", "y", "w", "h"]].values)).min(1, initial=np.inf)
            sk = to_xyxy(fr[fr.cls.isin(skip)][["x", "y", "w", "h"]].values)
        else:
            t = g.iloc[:0]; tb = tj = sk = np.zeros((0, 4)); gap = np.zeros(0)
        hit = np.full(len(tb), np.nan)
        if f in ev and dd is not None and len(dd):
            dd = dd.sort_values("conf", ascending=False, kind="stable")
            ign = in_ignore(dd.frame.values, dd[["x", "y", "w", "h"]].values, seq.ignore)
            xb = to_xyxy(dd[["x", "y", "w", "h"]].values)
            pf = pb.get(f, dper.iloc[:0])
            xj = join_riders(xb, to_xyxy(pf[["x", "y", "w", "h"]].values), P["rider_min_overlap"], P["rider_below"])
            S = pair_score(xb, xj, tb, tj)
            Ssk = pair_score(xb, xj, sk, sk) if len(sk) else np.zeros((len(xb), 0))
            free = np.ones(len(tb), bool)
            for i, c in enumerate(dd.conf.values):
                if ign[i]:
                    D.append((f, c, "ignored")); continue
                s = np.where(free, S[i], -1.0)
                j = int(s.argmax()) if len(s) else -1
                if j >= 0 and s[j] >= thr:
                    free[j] = False; hit[j] = c
                    D.append((f, c, "tp"))
                elif Ssk.shape[1] and Ssk[i].max() >= thr:
                    D.append((f, c, "ignored"))
                else:
                    D.append((f, c, "fp"))
        for k, (_, r) in enumerate(t.iterrows()):
            G.append((f, int(r["id"]), names.get(int(r.cls), str(r.cls)), float(r.occ), float(tj[k, 3] - tj[k, 1]),
                      float(gap[k]), f in ev, hit[k]))
    G = pd.DataFrame(G, columns=["frame", "id", "cls", "occ", "h", "gap", "ev", "hit"])
    D = pd.DataFrame(D, columns=["frame", "conf", "label"])
    return G, D


def add_cells(G, P):
    """Hidden-share band (visible / partly / mostly) and near / far, as pre-registered."""
    lo, hi = P["vis_edges"]
    G = G.copy()
    G["vis"] = np.select([G.occ < lo, G.occ < hi], ["visible", "partly"], "mostly")
    G["near"] = np.where(G.gap <= P["near_mult"] * G.h, "near", "far")
    return G


# ----------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------
def precision(D, t):
    x = D[(D.conf >= t) & (D.label != "ignored")]
    return float((x.label == "tp").mean()) if len(x) else float("nan")


def sign_test(diffs):
    """Exact two-sided sign test on per-video differences; ties are dropped."""
    from scipy.stats import binomtest
    diffs = np.asarray(diffs, float)
    pos, neg = int((diffs > 0).sum()), int((diffs < 0).sum())
    return pos, neg, (float(binomtest(pos, pos + neg, 0.5).pvalue) if pos + neg else 1.0)


def paired(B, a, b, mask, t, P):
    """Recall of detector a minus detector b on the GT boxes in mask, at score threshold t.

    B has one row per GT box in every frame (video, id, ev, hit_<detector>, ...). The minimum sizes
    (P['min_boxes_per_video'], P['min_cell_boxes']) count every frame's boxes, so they do not depend
    on the frame step; recall uses only the evaluated frames (ev).
    """
    s = B[mask]
    full = s.groupby("video").size()
    el = sorted(full[full >= P["min_boxes_per_video"]].index)
    s = s[s.video.isin(el) & s.ev.astype(bool)]
    ka = (s[f"hit_{a}"] >= t).to_numpy(float); kb = (s[f"hit_{b}"] >= t).to_numpy(float)
    per = pd.DataFrame({"video": s.video.values, "ka": ka, "kb": kb}).groupby("video").agg(
        n=("ka", "size"), ra=("ka", "mean"), rb=("kb", "mean"))
    pos, neg, p = sign_test(per.ra - per.rb)
    out = dict(boxes_all_frames=int(full[el].sum()), boxes=int(len(s)), videos=int(len(el)),
               objects=int(s.groupby("video").id.nunique().sum()),
               recall_a=float(ka.mean()) if len(s) else float("nan"),
               recall_b=float(kb.mean()) if len(s) else float("nan"),
               videos_a_higher=pos, videos_b_higher=neg, sign_p=p,
               per_video={v: dict(n_all_frames=int(full[v]), n=int(r.n), recall_a=float(r.ra), recall_b=float(r.rb))
                          for v, r in per.iterrows()})
    out["diff"] = out["recall_a"] - out["recall_b"]
    vids = s.video.to_numpy()
    objs = (s.video.astype(str) + ":" + s.id.astype(str)).to_numpy()
    out["ci_videos"] = [float(x) for x in fast_cluster_boot(ka, vids, P["n_boot"], P["seed"], kept_b=kb)]
    out["ci_objects"] = [float(x) for x in fast_cluster_boot(ka, objs, P["n_boot"], P["seed"], kept_b=kb)]
    out["testable"] = bool(out["videos"] >= P["min_cell_videos"] and out["boxes_all_frames"] >= P["min_cell_boxes"])
    return out


def decide(res, prec_a, prec_b, P):
    """Pre-registered verdict for 'a minus b' (a = UVH-26, b = COCO in the primary test)."""
    if not res["testable"]:
        return "too few boxes or videos: descriptive only"
    sig = res["sign_p"] < P["alpha"]
    if sig and res["ci_videos"][0] > 0:
        return "a higher" if prec_a >= prec_b - P["precision_margin"] else "a higher recall but clearly lower precision: no win"
    if sig and res["ci_videos"][1] < 0:
        return "b higher" if prec_b >= prec_a - P["precision_margin"] else "b higher recall but clearly lower precision: no win"
    return "no clear difference"


def equal_precision_thresholds(Ds, P):
    """For each detector, the lowest score threshold on the 0.05..0.95 grid whose precision reaches
    the lower of the two detectors' precisions at the operating point."""
    target = min(precision(D, P["conf"]) for D in Ds.values())
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    out = {}
    for n, D in Ds.items():
        ok = [t for t in grid if precision(D, t) >= target]
        out[n] = float(ok[0]) if ok else float("nan")
    return target, out


def _boot_videos(per, stat, P):
    """95% interval of stat over resampled whole videos. per: one row of sums per video."""
    X = per.to_numpy(float)
    if len(X) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(P["seed"])
    S = X[rng.integers(0, len(X), (P["n_boot"], len(X)))].sum(1)
    v = stat(pd.DataFrame(S, columns=per.columns))
    return [float(x) for x in np.nanpercentile(np.asarray(v, float), [2.5, 97.5])]


def near_far_gap(B, dets, vis, t, P):
    """Recall far from buses and trucks minus recall near them, per detector, on GT boxes whose
    hidden-share band is in vis; plus the first detector's gap minus the second's.

    Only videos with at least P['min_boxes_per_video'] boxes both near and far, counted over every
    frame, are used. Recall uses the evaluated frames.
    """
    s = B[B.vis.isin(vis)]
    rows = []
    for v, x in s.groupby("video"):
        e = x[x.ev.astype(bool)]
        r = dict(video=v, all_near=int((x.near == "near").sum()), all_far=int((x.near == "far").sum()),
                 n_near=int((e.near == "near").sum()), n_far=int((e.near == "far").sum()))
        for d in dets:
            hit = e[f"hit_{d}"] >= t
            r[f"{d}_near"] = int((hit & (e.near == "near")).sum()); r[f"{d}_far"] = int((hit & (e.near == "far")).sum())
        rows.append(r)
    per = pd.DataFrame(rows).set_index("video") if rows else pd.DataFrame()
    el = per[(per.all_near >= P["min_boxes_per_video"]) & (per.all_far >= P["min_boxes_per_video"])] if len(per) else per
    gap = lambda q, d: q[f"{d}_far"] / q.n_far - q[f"{d}_near"] / q.n_near
    out = dict(videos=int(len(el)), boxes_near_all_frames=int(el.all_near.sum()) if len(el) else 0,
               boxes_near=int(el.n_near.sum()) if len(el) else 0, boxes_far=int(el.n_far.sum()) if len(el) else 0)
    out["testable"] = bool(out["videos"] >= P["min_cell_videos"] and out["boxes_near_all_frames"] >= P["min_cell_boxes"])
    tot = el.sum() if len(el) else None
    for d in dets:
        if tot is None:
            out[d] = dict(gap=float("nan")); continue
        pos, neg, p = sign_test(gap(el, d))
        out[d] = dict(recall_near=float(tot[f"{d}_near"] / tot.n_near), recall_far=float(tot[f"{d}_far"] / tot.n_far),
                      gap=float(gap(tot, d)), videos_far_higher=pos, videos_near_higher=neg, sign_p=p,
                      ci_videos=_boot_videos(el, lambda q, d=d: gap(q, d), P))
    if len(dets) >= 2 and tot is not None:
        a, b = dets[0], dets[1]
        pos, neg, p = sign_test(gap(el, a) - gap(el, b))
        out["gap_difference"] = dict(of=f"{a} minus {b}", value=float(gap(tot, a) - gap(tot, b)),
                                     videos_positive=pos, videos_negative=neg, sign_p=p,
                                     ci_videos=_boot_videos(el, lambda q: gap(q, a) - gap(q, b), P))
    out["per_video"] = {v: {k: int(x) for k, x in r.items()} for v, r in el.iterrows()} if len(el) else {}
    return out


def recall_by(B, dets, by, t):
    """Pooled recall at threshold t for each detector, by the columns in by, over the evaluated
    frames (descriptive only)."""
    agg = {"boxes": ("id", "size"), "videos": ("video", "nunique")}
    for d in dets:
        agg[f"recall_{d}"] = (f"hit_{d}", lambda x, t=t: float((x >= t).mean()))
    return B[B.ev.astype(bool)].groupby(by, observed=True).agg(**agg).reset_index()
