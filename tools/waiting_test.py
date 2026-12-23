"""
tools/waiting_test.py - learn the re-match rule and test our tracker (p23/waiting.py) against the public one.

    python tools/waiting_test.py            # all 12 videos, about 12 minutes on an Apple M4

Events: a road user is at least half hidden for a while and visible before and after. Target events: a small
road user (person, bicycle, motorbike, small electric vehicle) hidden by a bus, truck or heavy vehicle.
Main measure: the last ID in the 3 seconds before hiding equals the first ID in the 3 seconds after.
Strict measure (the one used in our earlier tests): the same with 5 frames on each side.

OC-SORT runs with two score limits, three memory lengths, and without and with its option for low-score boxes ("low").
Fairness: the rule used on a video is learned from the other 11 videos only, and never from a target event.
All boxes are the same for every tracker (YOLOv8m, results/detections/traffic). The memory length of ours
(30 or 90 frames) and the best setting of OC-SORT are chosen on the events that are NOT target events.
"""
import argparse
import glob
import json
import os
import pickle
import shutil
import sys
import time
from multiprocessing import get_context

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(k, "1")
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "data/ext"), os.path.join(ROOT, "data/ext/TrackEval")):
    if p not in sys.path:
        sys.path.insert(0, p)
from p23 import core as C, data as D, waiting as W

SMALL, BIG = {1, 7, 8, 14}, {2, 3, 4, 5, 13}
OFFICIAL = {f"OC-SORT t{t} L{L}": (t, L) for t in (0.5, 0.3) for L in (30, 90, 300)}     # score limit, memory in frames at 30 fps
LIVES = (30, 90)
MORE = ((("runs/v2/detstudy/dets/COCO_1280", "runs/v2/waiting/boxes"),
         {"person": 0, "bicycle": 1, "car": 2, "motorcycle": 3, "bus": 5, "truck": 7}, False),
        (("runs/v2/detstudy/dets/UVH-26_1280",), {"bicycle": 1, "Two-wheeler": 3}, True))


def _inside(a, b):
    """Share of each box of a that lies inside each box of b."""
    w = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    h = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    return w * h / np.maximum((a[:, 2:4] - a[:, :2]).prod(1), 1e-9)[:, None]


def no_giants(b):
    """UVH-26 sometimes draws a huge two-wheeler box around a small one: drop a box that holds another one of less
    than a quarter of its size."""
    area = (b[:, 2:4] - b[:, :2]).prod(1)
    return b[~((_inside(b, b) >= 0.9) & (area[:, None] < 0.25 * area[None])).any(0)]


def join(b):
    """One list of boxes from several detectors: of two boxes of one kind with an overlap above 0.6, the surer stays."""
    b = b[np.argsort(-b[:, 4], kind="stable")]
    kind = np.select([b[:, 5] == 0, np.isin(b[:, 5], [1, 3])], [0, 1], 2)
    iou, keep = C.iou_matrix(b[:, :4], b[:, :4]), np.ones(len(b), bool)
    for i in range(len(b)):
        if keep[i]:
            keep[i + 1:] &= ~((iou[i, i + 1:] > 0.6) & (kind[i + 1:] == kind[i]))
    return b[keep]


def detections(name, boxes="yolov8"):
    """{frame: rows of x1, y1, x2, y2, score, COCO class}. boxes="three" adds YOLO11-X and the two-wheelers of UVH-26."""
    d = pd.read_csv(f"{ROOT}/results/detections/traffic/{name}_yolov8.txt.gz", header=None)
    out = {int(f): [np.c_[C.to_xyxy(g[[2, 3, 4, 5]].values), g[6].values, g[7].values]] for f, g in d.groupby(0)}
    for path, cls, two in (MORE if boxes == "three" else ()):
        path = next((q for q in (f"{ROOT}/{p}/{name}.csv.gz" for p in path) if os.path.exists(q)), None)
        if path is None:
            continue
        d = pd.read_csv(path)
        d = d[(d.conf >= 0.1) & d.cls.isin(cls)]
        for f, g in d.groupby("frame"):
            b = np.c_[C.to_xyxy(g[["x", "y", "w", "h"]].values), g.conf.values, g.cls.map(cls).values.astype(float)]
            out.setdefault(int(f), []).append(no_giants(b) if two else b)
    return {f: join(np.concatenate(v)) if boxes == "three" else v[0] for f, v in out.items()}


def load(name):
    s = D.load_traffic_sequence(f"{ROOT}/data/fasttracker/{name}")
    C.add_occlusion(s)
    ev = C.extract_events(s, 0.5)
    ev["target"] = ev.cls.isin(SMALL) & ev.occluder_cls.isin(BIG)
    return s, ev


def looks(s, cache):
    """The looks of one video. What was computed before is read from the cache folder."""
    import cv2
    from p23 import look
    cv2.setNumThreads(1)
    lk = look.Looks(lambda f: cv2.imread(s.frame_path(int(f))), look.DetectorFeatures(f"{ROOT}/{look.WEIGHTS}"))
    path = f"{cache}/{s.name}.pkl"
    if os.path.exists(path):
        with open(path, "rb") as f:
            lk.done = pickle.load(f)
    return lk


def keep(lk, s, cache):
    with open(f"{cache}/{s.name}.pkl.part", "wb") as f:
        pickle.dump(lk.done, f)
    os.replace(f"{cache}/{s.name}.pkl.part", f"{cache}/{s.name}.pkl")


def before_after(match, gid, start, end, n):
    """kept / switched / lost / untracked, from the last ID in the n frames before and the first in the n after."""
    a = next((match[f][gid] for f in range(start - 1, start - 1 - n, -1) if gid in match.get(f, {})), None)
    b = next((match[f][gid] for f in range(end + 1, end + 1 + n) if gid in match.get(f, {})), None)
    return "untracked" if a is None else "lost" if b is None else "kept" if a == b else "switched"


def learn(P):
    """Logistic regression on standardised features, one per group. P: compared pairs with their truth."""
    from scipy.optimize import minimize
    rule = {}
    for g, nm in ((0, "small"), (1, "vehicle")):
        d = P[P.group == g]
        X, y = d[list(W.FEATURES)].values.astype(float), d.right.values.astype(bool)
        default = np.nanmedian(X, axis=0)
        X = np.where(np.isnan(X), default, X)
        mu, sd = X.mean(0), X.std(0) + 1e-9
        Z = np.c_[(X - mu) / sd, np.ones(len(X))]

        def loss(w):
            z = Z @ w
            grad = Z.T @ (1 / (1 + np.exp(-z)) - y)
            return np.logaddexp(0, np.where(y, -z, z)).sum() + (w[:-1] ** 2).sum() / 2, grad + np.r_[w[:-1], 0]
        w = minimize(loss, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B").x
        rule[nm] = dict(names=list(W.FEATURES), mean=mu.tolist(), sd=sd.tolist(), weights=w[:-1].tolist(),
                        bias=float(w[-1]), default=default.tolist(), pairs=len(d), same=int(y.sum()))
    return rule


def place_only(P):
    return P.assign(look=0.0, colour=0.0)


def pairs(a):
    """All compared pairs of one video, with the truth: do both tracks follow the same road user?"""
    name, boxes, lives, cache = a
    s, ev = load(name)
    size, dets, lk, res = (s.height, s.width), detections(name, boxes), looks(s, cache), []
    for L in lives:
        log = []
        trk, _ = W.run(dets, 1, s.n_frames, s.fps, size, life=round(L * s.fps / 30), looks=lk, log=log)
        who = {}
        for f, m in sorted(C.match_frames(s.gt, trk).items()):
            for g, i in m.items():
                who.setdefault(i, []).append((f, g))
        most = lambda v: max(set(v), key=v.count) if v else -1
        P = pd.DataFrame(log)
        P["true_new"] = [most([g for _, g in who.get(i, [])[:10]]) for i in P.new]
        P["true_old"] = [most([g for f, g in who.get(i, []) if f <= t][-10:]) for i, t in zip(P.old, P["first"])]
        P["right"] = (P.true_new == P.true_old) & (P.true_new >= 0)
        near = 3 * s.fps
        P["target"] = [any(r.gt_id in (p, q) and r.start - near <= t1 and r.end + near >= t0 for r in ev[ev.target].itertuples())
                       for p, q, t0, t1 in zip(P.true_new, P.true_old, P["last"], P["first"])]
        res.append(P.assign(seq=name, life=L))
    keep(lk, s, cache)                                         # needed again when tracking
    return pd.concat(res, ignore_index=True)


def trackers(s, dets, boxes, lives, rules, lk):
    """{name: function that tracks the video}: the public trackers alone, then ours in its three versions."""
    size, frames = (s.height, s.width), lambda L: int(round(L * s.fps / 30))
    plain = {f: d[:, :5] for f, d in dets.items()}
    arms = {n: (lambda t=t, L=L: C.run_ocsort(plain, 1, s.n_frames, frames(L), t, size=size)) for n, (t, L) in OFFICIAL.items()}
    for n, (t, L) in OFFICIAL.items():                                   # the same code with its option for low-score boxes
        arms[f"{n} low"] = lambda t=t, L=L: W.run(dets, 1, s.n_frames, s.fps, size, life=frames(L), det_thresh=t, at_once=False)[0]
    path = f"{ROOT}/runs/v2/waiting/public/{s.name}.csv.gz"              # from tools/waiting_public.py
    if boxes == "yolov8" and os.path.exists(path):
        for k, d in pd.read_csv(path).groupby("tracker"):
            arms[k] = lambda d=d[["frame", "id", "x", "y", "w", "h", "score"]].values: d
    ours = lambda L, **kw: W.run(dets, 1, s.n_frames, s.fps, size, life=frames(L), **kw)
    for L in lives:
        arms[f"ours L{L}, no re-match"] = lambda L=L: ours(L)
        arms[f"ours L{L}, place only"] = lambda L=L: ours(L, rule=rules[L, "place"])
        arms[f"ours L{L}"] = lambda L=L: ours(L, rule=rules[L, "all"], looks=lk)
    return arms


def track(a):
    """Trackers on one video: the outcome of every event, and files for TrackEval. top: names of public trackers to run
    again with our waiting list on top (None: run every tracker without it)."""
    name, boxes, lives, rules, te, cache, top = a
    s, ev = load(name)
    C.write_gt_for_trackeval(s, te)
    dets, lk = detections(name, boxes), looks(s, cache)
    arms = trackers(s, dets, boxes, lives, rules, lk)
    if top is not None:
        rule = rules[max(lives), "all"]
        arms = {f"{n} + waiting list": (lambda f=arms[n]: W.on_top(f(), dets, s.fps, rule=rule, looks=lk)) for n in top}
    rows, given = [], []
    for arm, fn in arms.items():
        trk = fn()
        trk, w = trk if isinstance(trk, tuple) else (trk, None)
        C.write_tracks_for_trackeval(trk, s, arm.replace(" ", "_"), te)
        m = C.match_frames(s.gt, trk)
        for r in ev.itertuples():
            rows.append((name, arm, r.gt_id, r.cls, r.start, r.end, r.target,
                         before_after(m, r.gt_id, r.start, r.end, int(3 * s.fps)), C.outcome(m, r.gt_id, r.start, r.end)))
        given += [(name, arm, *x) for x in judge(w.links, m)] if w else []
    keep(lk, s, cache)
    return (pd.DataFrame(rows, columns="seq arm gt_id cls start end target kept_3s strict".split()), (name, s.n_frames),
            pd.DataFrame(given, columns="seq arm frame id last first truth_old truth_new".split()))


def judge(links, match):
    """For every identity that the list gave back: the true road user it was on before, and the one it is on after
    (-1: nobody in the ground truth)."""
    on = {}
    for f, m in sorted(match.items()):
        for g, i in m.items():
            on.setdefault(i, []).append((f, g))
    most = lambda v: max(set(v), key=v.count) if v else -1
    return [(f, i, last, first, most([g for t, g in on.get(i, []) if t <= last][-10:]), most([g for t, g in on.get(i, []) if t >= f][:10]))
            for f, i, last, first in links]


def family(arm):
    """Tracker's name without its settings: "OC-SORT t0.3 L90" -> "OC-SORT"."""
    return arm.split(" t0")[0].removesuffix(" 1s").removesuffix(" 3s")


def best_settings(E):
    """For every public tracker the setting that keeps most of the events that are NOT target events."""
    k = E[~E.target & (E.kept_3s == "kept") & ~E.arm.str.startswith("ours")].groupby("arm").size()
    return k.groupby(family).idxmax().to_dict()


class _Seq:
    def __init__(self, name, n):
        self.name, self.n_frames = name, n


def trackeval(a):
    seqs, arms, te = a
    return C.trackeval_scores([_Seq(*x) for x in seqs], arms, te)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "runs/v2/waiting"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--boxes", choices=("yolov8", "three"), default="yolov8")
    ap.add_argument("--lives", type=int, nargs="+", default=list(LIVES))
    ap.add_argument("--videos", nargs="+")
    a = ap.parse_args()
    os.environ["YOLO_OFFLINE"] = "True"
    te, cache = os.path.join(a.out, "te"), os.path.join(ROOT, "data/looks")
    shutil.rmtree(te, ignore_errors=True)
    os.makedirs(te)
    os.makedirs(cache, exist_ok=True)
    C.setup_public_code(os.path.join(ROOT, "data/ext"))
    names = a.videos or sorted(os.path.basename(os.path.dirname(p.rstrip("/")))
                               for p in glob.glob(f"{ROOT}/data/fasttracker/*/gt/"))
    t0 = time.time()
    with get_context("spawn").Pool(a.workers) as pool:
        P = pd.concat(pool.map(pairs, [(n, a.boxes, a.lives, cache) for n in names], chunksize=1), ignore_index=True)
        P.round(6).to_csv(f"{a.out}/pairs.csv.gz", index=False)
        use = P[(P.true_new >= 0) & (P.true_old >= 0) & ~P.target]
        print(f"{len(names)} videos, {len(use)} pairs to learn from, {time.time() - t0:.0f} s", flush=True)
        rules = {n: {(L, k): learn(f(use[(use.seq != n) & (use.life == L)])) for L in a.lives
                     for k, f in (("place", place_only), ("all", lambda d: d))} for n in names}
        final = {f"L{L}": learn(use[use.life == L]) for L in a.lives}
        jobs = lambda top: [(n, a.boxes, a.lives, rules[n], te, cache, top) for n in names]
        res = pool.map(track, jobs(None), chunksize=1)
        E = pd.concat([r[0] for r in res], ignore_index=True)
        chosen = best_settings(E)
        more = pool.map(track, jobs(list(chosen.values())), chunksize=1)
        E = pd.concat([E] + [r[0] for r in more], ignore_index=True)
        G = pd.concat([r[2] for r in res + more], ignore_index=True)
        G.to_csv(f"{a.out}/given_back.csv.gz", index=False)
        E.to_csv(f"{a.out}/events.csv.gz", index=False)
        arms = list(E.arm.unique())
        seqs = [r[1] for r in res]
        print(f"tracking done, {time.time() - t0:.0f} s", flush=True)
        M = pd.concat(pool.map(trackeval, [(seqs, [x.replace(" ", "_")], te) for x in arms], chunksize=1), ignore_index=True)
    M["arm"] = M.tracker.str.replace("_", " ")
    M = M.drop(columns="tracker")
    M.to_csv(f"{a.out}/trackeval.csv", index=False)
    shutil.rmtree(te)
    al = M[M.seq == "ALL"].set_index("arm")
    rows = {}
    for x in arms:
        d = E[E.arm == x]
        t, o = d[d.target], d[~d.target]
        rows[x] = dict(target=len(t),
                       **{f"target_{k}": int((t.kept_3s == k).sum()) for k in ("kept", "switched", "lost", "untracked")},
                       target_strict=int((t.strict == "kept").sum()), other=len(o), other_kept=int((o.kept_3s == "kept").sum()),
                       other_strict=int((o.strict == "kept").sum()),
                       **{k: round(float(al.loc[x, k]), 2) for k in ("HOTA", "IDF1", "MOTA")}, IDSW=int(al.loc[x, "IDSW"]))
    G = G[(G.truth_old >= 0) & (G.truth_new >= 0)].assign(right=lambda d: d.truth_old == d.truth_new)
    for x, d in G.groupby("arm"):
        rows[x].update(given_back_right=int(d.right.sum()), given_back_wrong=int((~d.right).sum()))
    chosen["ours"] = max((f"ours L{L}" for L in a.lives), key=lambda x: rows[x]["other_kept"])
    with open(f"{a.out}/results.json", "w") as f:
        json.dump(dict(boxes=a.boxes, videos=len(names), chosen=chosen, arms=rows, rule=final), f, indent=1)
    print(pd.DataFrame(rows).T.to_string())
    print("chosen on the other events:", chosen)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
