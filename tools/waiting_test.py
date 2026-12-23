"""
tools/waiting_test.py - learn the re-match rule and test our tracker (p23/waiting.py) against the public one.

    python tools/waiting_test.py            # all 12 videos, about 4 minutes on an Apple M4

Events: a road user is at least half hidden for a while and visible before and after. Target events: a small
road user (person, bicycle, motorbike, small electric vehicle) hidden by a bus, truck or heavy vehicle.
Main measure: the last ID in the 3 seconds before hiding equals the first ID in the 3 seconds after.
Strict measure (the one used in our earlier tests): the same with 5 frames on each side.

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
PLACE = 6                                                             # the first 6 features need no picture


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


def looks(s):
    import cv2
    from p23 import look
    cv2.setNumThreads(1)
    return look.Looks(lambda f: cv2.imread(s.frame_path(int(f))), look.DetectorFeatures(f"{ROOT}/{look.WEIGHTS}"))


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
    name, boxes, lives, te = a
    s, ev = load(name)
    size, dets, lk, res = (s.height, s.width), detections(name, boxes), looks(s), []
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
    with open(f"{te}/{name}.pkl", "wb") as f:                 # the looks are needed again when tracking
        pickle.dump(lk.done, f)
    return pd.concat(res, ignore_index=True)


def track(a):
    """Every tracker on one video: outcome of every event, and files for TrackEval."""
    name, boxes, lives, rules, te = a
    s, ev = load(name)
    C.write_gt_for_trackeval(s, te)
    size, dets, lk = (s.height, s.width), detections(name, boxes), looks(s)
    with open(f"{te}/{name}.pkl", "rb") as f:
        lk.done = pickle.load(f)
    plain = {f: d[:, :5] for f, d in dets.items()}
    rows, links = [], {}
    frames = lambda L: int(round(L * s.fps / 30))
    arms = {n: (lambda t=t, L=L: C.run_ocsort(plain, 1, s.n_frames, frames(L), t, size=size)) for n, (t, L) in OFFICIAL.items()}
    for L in lives:
        def ours(L=L, **kw):
            trk, t = W.run(dets, 1, s.n_frames, s.fps, size, life=frames(L), **kw)
            links[L, bool(kw), kw.get("looks") is not None] = t.links
            return trk
        arms[f"ours L{L}, no re-match"] = ours
        arms[f"ours L{L}, place only"] = lambda L=L, f=ours: f(rule=rules[L, "place"])
        arms[f"ours L{L}"] = lambda L=L, f=ours: f(rule=rules[L, "all"], looks=lk)
    for arm, fn in arms.items():
        trk = fn()
        C.write_tracks_for_trackeval(trk, s, arm.replace(" ", "_"), te)
        m = C.match_frames(s.gt, trk)
        for r in ev.itertuples():
            rows.append((name, arm, r.gt_id, r.cls, r.start, r.end, r.target,
                         before_after(m, r.gt_id, r.start, r.end, int(3 * s.fps)), C.outcome(m, r.gt_id, r.start, r.end)))
    ours_links = {f"L{L}": len(v) for (L, rule, look), v in links.items() if look}
    return pd.DataFrame(rows, columns="seq arm gt_id cls start end target kept_3s strict".split()), (name, s.n_frames, ours_links)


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
    te = os.path.join(a.out, "te")
    shutil.rmtree(te, ignore_errors=True)
    os.makedirs(te)
    C.setup_public_code(os.path.join(ROOT, "data/ext"))
    names = a.videos or sorted(os.path.basename(os.path.dirname(p.rstrip("/"))) for p in glob.glob(f"{ROOT}/data/fasttracker/*/gt/"))
    t0 = time.time()
    with get_context("spawn").Pool(a.workers) as pool:
        P = pd.concat(pool.map(pairs, [(n, a.boxes, a.lives, te) for n in names], chunksize=1), ignore_index=True)
        P.round(4).to_csv(f"{a.out}/pairs.csv.gz", index=False)
        use = P[(P.true_new >= 0) & (P.true_old >= 0) & ~P.target]
        print(f"{len(names)} videos, {len(use)} pairs to learn from, {time.time() - t0:.0f} s", flush=True)
        rules = {n: {(L, k): learn(f(use[(use.seq != n) & (use.life == L)])) for L in a.lives
                     for k, f in (("place", place_only), ("all", lambda d: d))} for n in names}
        final = {f"L{L}": learn(use[use.life == L]) for L in a.lives}
        res = pool.map(track, [(n, a.boxes, a.lives, rules[n], te) for n in names], chunksize=1)
        E = pd.concat([r[0] for r in res], ignore_index=True)
        E.to_csv(f"{a.out}/events.csv.gz", index=False)
        arms = list(E.arm.unique())
        seqs = [r[1][:2] for r in res]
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
        rows[x] = dict(target=len(t), **{f"target_{k}": int((t.kept_3s == k).sum()) for k in ("kept", "switched", "lost", "untracked")},
                       target_strict=int((t.strict == "kept").sum()), other=len(o), other_kept=int((o.kept_3s == "kept").sum()),
                       other_strict=int((o.strict == "kept").sum()),
                       **{k: round(float(al.loc[x, k]), 2) for k in ("HOTA", "IDF1", "MOTA")}, IDSW=int(al.loc[x, "IDSW"]))
    best = lambda xs: max(xs, key=lambda x: rows[x]["other_kept"])
    chosen = dict(ours=best([f"ours L{L}" for L in a.lives]), official=best(list(OFFICIAL)))
    json.dump(dict(boxes=a.boxes, chosen=chosen, arms=rows, links={r[1][0]: r[1][2] for r in res}, videos=len(names), rule=final), open(f"{a.out}/results.json", "w"), indent=1)
    print(pd.DataFrame(rows).T.to_string())
    print("chosen on the other events:", chosen)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
