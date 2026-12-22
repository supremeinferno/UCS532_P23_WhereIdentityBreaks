"""
p23/core.py - the evaluation core of "Where Identity Breaks" (UCS532, Topic P23).

What lives here (and what does not):
  * REUSED, not re-implemented: the trackers SORT (Bewley 2016), ByteTrack (Zhang 2022)
    and OC-SORT (Cao 2023), and the metrics MOTA / IDF1 / HOTA (official TrackEval).
    setup_public_code() clones each at a pinned commit and applies only the small,
    listed compatibility patches plus ONE behavioural switch (ByteTrack's 2nd round).
  * IMPLEMENTED by us: the occlusion measure (Eq. 1), occlusion events and the
    kept/switched/lost outcome (Eq. 2), the oracle detector, the controlled gap
    sweep and k50 (Eq. 3), switch attribution, the case-study draw, the negative
    controls and the cluster bootstrap.
"""
import os, re, sys, io, glob, json, math, shutil, subprocess, contextlib, importlib
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

# Pinned commits, so the notebook gives the same answer next month.
SORT_COMMIT = "2236dff5019565958b84df7d871d41cc1db58ac7"
BYTE_COMMIT = "d1bf0191adff59bc8fcfeaa0b33d3d1642552a99"
OCSORT_COMMIT = "8462e7e729a93ccd3bd995c0a79a890336cb3a0b"
TEVAL_COMMIT = "12c8791b303e0a0b50f753af204249e622d0281a"

GT_COLS = ["frame", "id", "x", "y", "w", "h", "flag", "cls", "vis"]


# ----------------------------------------------------------------------------
# 1. Public tracker code
# ----------------------------------------------------------------------------
def _sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"command failed: {cmd}\n{r.stdout}\n{r.stderr}")
    return r.stdout


def _clone(url, commit, dst):
    if not os.path.isdir(dst):
        _sh(f"git clone -q {url} {dst}")
    _sh(f"git -C {dst} checkout -q {commit}")


def _patch(text, old, new, what):
    """Replace exactly one occurrence, and fail loudly if the code changed."""
    if text.count(old) != 1:
        raise RuntimeError(f"patch '{what}' expected 1 match, found {text.count(old)}")
    return text.replace(old, new)


def setup_public_code(root="ext"):
    """Clone SORT, ByteTrack, OC-SORT and TrackEval and make them importable.

    The only edits are compatibility shims (documented one by one below) and
    ONE behavioural switch: `args.no_second`, which empties ByteTrack's
    low-score detection set. That switch is arm (c) of the proposal.
    """
    os.makedirs(root, exist_ok=True)
    _clone("https://github.com/noahcao/OC_SORT.git", OCSORT_COMMIT, f"{root}/OC_SORT")
    _clone("https://github.com/ifzhang/ByteTrack.git", BYTE_COMMIT, f"{root}/ByteTrack")
    _clone("https://github.com/JonathonLuiten/TrackEval.git", TEVAL_COMMIT, f"{root}/TrackEval")

    pub = f"{root}/pubcode"
    os.makedirs(f"{pub}/byte", exist_ok=True)
    open(f"{pub}/__init__.py", "w").close()
    open(f"{pub}/byte/__init__.py", "w").close()

    # --- OC-SORT: its three tracker files are used exactly as published
    os.makedirs(f"{pub}/ocsort", exist_ok=True)
    open(f"{pub}/ocsort/__init__.py", "w").close()
    for f in ["ocsort.py", "association.py", "kalmanfilter.py"]:
        shutil.copy(f"{root}/OC_SORT/trackers/ocsort_tracker/{f}", f"{pub}/ocsort/{f}")

    # --- SORT (2016): drop the GUI backend and the image reader (only its demo uses them)
    _clone("https://github.com/abewley/sort.git", SORT_COMMIT, f"{root}/sort")
    s = open(f"{root}/sort/sort.py").read()
    s = _patch(s, "matplotlib.use('TkAgg')\n", "", "sort: no TkAgg")
    s = _patch(s, "from skimage import io\n", "", "sort: no skimage")
    open(f"{pub}/sort_official.py", "w").write(s)

    # --- ByteTrack: copy the four tracker files out of the heavy yolox package
    src = f"{root}/ByteTrack/yolox/tracker"
    for f in ["kalman_filter.py", "basetrack.py"]:
        shutil.copy(f"{src}/{f}", f"{pub}/byte/{f}")

    m = open(f"{src}/matching.py").read()
    m = m.replace("np.float)", "float)")                       # numpy >= 1.24
    m = _patch(m, "from cython_bbox import bbox_overlaps as bbox_ious\n",
               "from .iou_shim import bbox_ious\n", "matching: numpy IoU")
    m = _patch(m, "from yolox.tracker import kalman_filter\n",
               "from . import kalman_filter\n", "matching: local import")
    open(f"{pub}/byte/matching.py", "w").write(m)

    # Plain-numpy replacement for the compiled cython_bbox IoU (same maths).
    open(f"{pub}/byte/iou_shim.py", "w").write(
        "import numpy as np\n"
        "def bbox_ious(a, b):\n"
        "    a = np.asarray(a, float); b = np.asarray(b, float)\n"
        "    if len(a) == 0 or len(b) == 0:\n"
        "        return np.zeros((len(a), len(b)))\n"
        "    # cython_bbox uses the '+1' pixel convention; keep it.\n"
        "    aw = a[:, 2] - a[:, 0] + 1; ah = a[:, 3] - a[:, 1] + 1\n"
        "    bw = b[:, 2] - b[:, 0] + 1; bh = b[:, 3] - b[:, 1] + 1\n"
        "    iw = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]) + 1\n"
        "    ih = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]) + 1\n"
        "    inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)\n"
        "    return inter / ((aw * ah)[:, None] + (bw * bh)[None, :] - inter)\n")

    b = open(f"{src}/byte_tracker.py").read()
    b = _patch(b, "import torch\nimport torch.nn.functional as F\n", "", "byte: no torch")
    b = _patch(b, "from yolox.tracker import matching\n", "from . import matching\n", "byte: local import")
    b = b.replace("np.float)", "float)")
    # The single behavioural switch (arm c): no low-score second association.
    b = _patch(b, "        scores_second = scores[inds_second]\n",
               "        scores_second = scores[inds_second]\n"
               "        if getattr(self.args, 'no_second', False):\n"
               "            dets_second = dets_second[:0]; scores_second = scores_second[:0]\n",
               "byte: no_second switch")
    open(f"{pub}/byte/byte_tracker.py", "w").write(b)

    for p in [root, f"{root}/TrackEval"]:
        ap = os.path.abspath(p)
        if ap not in sys.path:
            sys.path.insert(0, ap)
    importlib.invalidate_caches()
    return pub


# ----------------------------------------------------------------------------
# 2. Data
# ----------------------------------------------------------------------------
@dataclass
class Sequence:
    name: str
    gt_all: pd.DataFrame          # every annotated box (used as possible occluders)
    gt: pd.DataFrame              # boxes that are evaluated
    n_frames: int
    fps: float = 30.0
    width: int = 1920
    height: int = 1080
    img_dir: str = None           # folder of frames, or None (ground truth only)
    img_pattern: str = "{:06d}.jpg"
    class_names: dict = field(default_factory=dict)
    pedestrian_only: bool = False     # keep only class-1 boxes with flag 1 (not used by our datasets)
    img_offset: int = 0               # file number = frame number + img_offset (0-based file names)
    ignore: pd.DataFrame = None       # don't-care regions (frame, x, y, w, h); FastTracker has one per video

    def frame_path(self, f):
        return os.path.join(self.img_dir, self.img_pattern.format(f + self.img_offset)) if self.img_dir else None


def in_ignore(frames, xywh, ignore):
    """True for each box whose centre lies inside an ignore region of the same frame.

    v2 fix: v1 scored FastTracker's ignore-region box as an object in every frame.
    Boxes in a don't-care region are now left out of TrackEval, GT and tracker alike.
    """
    frames = np.asarray(frames).astype(int).reshape(-1)
    out = np.zeros(len(frames), bool)
    if ignore is None or len(ignore) == 0 or len(frames) == 0:
        return out
    b = np.asarray(xywh, float).reshape(-1, 4)
    cx, cy = b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
    for f, g in ignore.groupby("frame"):
        rows = np.flatnonzero(frames == int(f))
        if len(rows) == 0:
            continue
        r = g[["x", "y", "w", "h"]].values
        x, y = cx[rows][:, None], cy[rows][:, None]
        hit = ((x >= r[:, 0]) & (x <= r[:, 0] + r[:, 2]) & (y >= r[:, 1]) & (y <= r[:, 1] + r[:, 3])).any(1)
        out[rows[hit]] = True
    return out


def load_mot_txt(path):
    df = pd.read_csv(path, header=None)
    df = df.iloc[:, :9]
    while df.shape[1] < 9:
        df[df.shape[1]] = 1.0
    df.columns = GT_COLS
    df[["frame", "id", "cls"]] = df[["frame", "id", "cls"]].astype(int)
    return df


def load_mot_sequence(seq_dir, pedestrian_only=False):
    """Folder layout used by DanceTrack: <seq>/gt/gt.txt, <seq>/seqinfo.ini, optional <seq>/img1/.

    DanceTrack uses this layout with every row a person (class 1).
    """
    name = os.path.basename(seq_dir.rstrip("/"))
    ini = f"{seq_dir}/seqinfo.ini"
    info = dict(re.findall(r"^(\w+)\s*=\s*(.*?)\s*$", open(ini).read(), re.M)) if os.path.exists(ini) else {}
    g = load_mot_txt(f"{seq_dir}/gt/gt.txt")
    if not pedestrian_only and (g.flag != 0).sum() == 0:   # a dataset that writes 0 in the "conf" column
        g["flag"] = 1
    ev = g[(g.cls == 1) & (g.flag == 1)].copy() if pedestrian_only else g[g.flag != 0].copy()
    img, pattern, offset = None, "{:06d}.jpg", 0
    files = sorted(f for f in glob.glob(f"{seq_dir}/img1/*") if os.path.splitext(f)[0][-1].isdigit())
    if files:                                            # learn the file-name pattern from disk
        stem, ext = os.path.splitext(os.path.basename(files[0]))
        img, pattern = f"{seq_dir}/img1", "{:0" + str(len(stem)) + "d}" + ext
        if int(stem) == 0 and int(g.frame.min()) >= 1:   # 0-based file names, 1-based annotations
            offset = -1
    # seqinfo.ini fields, with fall-backs read from the data itself
    n = int(info.get("seqLength", 0)) or max(int(g.frame.max()), len(files))
    fps = float(info.get("frameRate", 0)) or 30.0
    w, h = int(info.get("imWidth", 0)), int(info.get("imHeight", 0))
    if (not w or not h) and files:
        import cv2
        h, w = cv2.imread(files[0]).shape[:2]
    return Sequence(name, g if pedestrian_only else ev.copy(), ev, n, fps, w or 1920, h or 1080,
                    img, pattern, {1: "person"}, pedestrian_only, offset)


# ----------------------------------------------------------------------------
# 3. Geometry: IoU and the hidden fraction (Eq. 1)
# ----------------------------------------------------------------------------
def to_xyxy(a):
    a = np.asarray(a, float).reshape(-1, 4)
    return np.c_[a[:, 0], a[:, 1], a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]]


def iou_matrix(a, b):
    """IoU between two sets of [x1, y1, x2, y2] boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    iw = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    ih = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def _union_area(rects):
    """Exact area of a union of rectangles (coordinate compression)."""
    if len(rects) == 1:
        r = rects[0]
        return (r[2] - r[0]) * (r[3] - r[1])
    xs = np.unique(rects[:, [0, 2]]); ys = np.unique(rects[:, [1, 3]])
    cx = (xs[:-1] + xs[1:]) / 2; cy = (ys[:-1] + ys[1:]) / 2
    cov = np.zeros((len(cx), len(cy)), bool)
    for r in rects:
        cov |= ((cx > r[0]) & (cx < r[2]))[:, None] & ((cy > r[1]) & (cy < r[3]))[None, :]
    return float((np.diff(xs)[:, None] * np.diff(ys)[None, :] * cov).sum())


def add_occlusion(seq):
    """Eq. 1: share of each box covered by boxes nearer the camera.

    'Nearer' = lower bottom edge in the image (valid for an elevated camera).
    Adds columns occ (0..1) and occluder (id of the box hiding it most) to
    seq.gt_all and seq.gt.
    """
    g = seq.gt_all
    occ = np.zeros(len(g)); who = np.full(len(g), -1)
    pos = {i: k for k, i in enumerate(g.index)}
    for _, fr in g.groupby("frame"):
        bx = to_xyxy(fr[["x", "y", "w", "h"]].values)
        ids = fr["id"].values
        area = (bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1])
        for i in range(len(bx)):
            front = np.where(bx[:, 3] > bx[i, 3])[0]
            if len(front) == 0 or area[i] <= 0:
                continue
            c = bx[front].copy()
            c[:, 0] = np.maximum(c[:, 0], bx[i, 0]); c[:, 1] = np.maximum(c[:, 1], bx[i, 1])
            c[:, 2] = np.minimum(c[:, 2], bx[i, 2]); c[:, 3] = np.minimum(c[:, 3], bx[i, 3])
            ok = (c[:, 2] > c[:, 0]) & (c[:, 3] > c[:, 1])
            if not ok.any():
                continue
            c, fr_idx = c[ok], front[ok]
            k = pos[fr.index[i]]
            occ[k] = min(1.0, _union_area(c) / area[i])
            who[k] = ids[fr_idx[np.argmax((c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1]))]]
    g["occ"] = occ; g["occluder"] = who
    seq.gt = seq.gt.drop(columns=["occ", "occluder"], errors="ignore").join(g[["occ", "occluder"]])
    return seq


# ----------------------------------------------------------------------------
# 4. Occlusion events
# ----------------------------------------------------------------------------
def extract_events(seq, thr=0.5, use_visibility=False, border=8):
    """An event = a maximal run of hidden frames with a visible frame on both sides.

    Hidden means occ >= thr, or (optionally) annotator visibility < thr, or the
    object has no box in that frame (CVAT 'outside').

    v2 fix: a run of missing boxes next to a box that touches the image border
    (within `border` pixels) is the object leaving the picture and coming back,
    not an occlusion, so an event that contains one is dropped. So is an event
    whose box centre enters an ignore region (the don't-care rule TrackEval uses).
    The occluder of an event is read at its most-hidden frame that has a box (v1
    could read it at a missing frame, where no occluder is known). Column
    `absent` counts the event's frames without a box.
    """
    cls_of = dict(zip(seq.gt_all["id"], seq.gt_all["cls"]))
    W, H = seq.width, seq.height
    ev = []
    for gid, tr in seq.gt.groupby("id"):
        tr = tr.sort_values("frame")
        f0, f1 = int(tr.frame.iloc[0]), int(tr.frame.iloc[-1])
        n = f1 - f0 + 1
        hidden = np.ones(n, bool)                        # absent frames stay hidden
        present = np.zeros(n, bool); edge = np.zeros(n, bool)
        occ = np.zeros(n); who = np.full(n, -1)
        idx = tr.frame.values - f0
        h = tr.occ.values >= thr
        if use_visibility:
            h |= tr.vis.values < thr
        hidden[idx] = h; present[idx] = True; occ[idx] = tr.occ.values; who[idx] = tr.occluder.values
        x1, y1 = tr.x.values, tr.y.values
        edge[idx] = ((x1 <= border) | (y1 <= border) | (x1 + tr.w.values >= W - border)
                     | (y1 + tr.h.values >= H - border))
        dont_care = np.zeros(n, bool)
        dont_care[idx] = in_ignore(tr.frame.values, tr[["x", "y", "w", "h"]].values, seq.ignore)
        occ_box = occ.copy()                             # Eq. 1 value where a box exists
        occ[hidden & (occ < thr)] = 1.0                  # absent or flagged: fully hidden
        k = 0
        while k < n:
            if hidden[k]:
                j = k
                while j + 1 < n and hidden[j + 1]:
                    j += 1
                if k > 0 and j < n - 1:                  # visible before and after
                    gone = np.flatnonzero(~present[k:j + 1]) + k
                    if len(gone):                        # runs of missing boxes; their neighbours have boxes
                        first = gone[np.r_[True, np.diff(gone) > 1]]
                        last = gone[np.r_[np.diff(gone) > 1, True]]
                        exits = any(edge[a - 1] or edge[b + 1] for a, b in zip(first, last))
                    else:
                        exits = False
                    if not exits and not dont_care[k:j + 1].any():
                        cand = np.flatnonzero(present[k:j + 1] & (who[k:j + 1] >= 0)) + k
                        peak = cand[int(np.argmax(occ_box[cand]))] if len(cand) else k + int(np.argmax(occ[k:j + 1]))
                        ev.append(dict(seq=seq.name, gt_id=int(gid), cls=int(tr.cls.iloc[0]),
                                       start=f0 + k, end=f0 + j, dur=j - k + 1,
                                       max_occ=float(occ[k:j + 1].max()),
                                       occluder_cls=int(cls_of.get(int(who[peak]), -1)),
                                       absent=int(len(gone))))
                k = j + 1
            else:
                k += 1
    return pd.DataFrame(ev)


def match_frames(gt, trk, thr=0.5):
    """Per frame, Hungarian matching of tracker boxes to GT objects at IoU >= thr.

    Returns {frame: {gt_id: tracker_id}}.
    """
    out = {}
    if len(trk) == 0:
        return out
    tg = {f: d for f, d in pd.DataFrame(trk[:, :6], columns=["frame", "id", "x", "y", "w", "h"]).groupby("frame")}
    for f, g in gt.groupby("frame"):
        t = tg.get(f)
        if t is None:
            continue
        iou = iou_matrix(to_xyxy(g[["x", "y", "w", "h"]].values), to_xyxy(t[["x", "y", "w", "h"]].values))
        r, c = linear_sum_assignment(-iou)
        gi, ti = g["id"].values, t["id"].values
        out[int(f)] = {int(gi[a]): int(ti[b]) for a, b in zip(r, c) if iou[a, b] >= thr}
    return out


def outcome(match, gid, start, end, w=5, lookback=5):
    """kept / switched / lost for one object and one hidden interval [start, end].

    Entry identity = tracker id on the object in the last visible frames before
    the interval. 'untracked' means the object had no identity to lose.
    """
    entry = None
    for f in range(start - 1, start - 1 - lookback, -1):
        entry = match.get(f, {}).get(gid)
        if entry is not None:
            break
    if entry is None:
        return "untracked"
    seen_other = False
    for f in range(end + 1, end + 1 + w):
        t = match.get(f, {}).get(gid)
        if t == entry:
            return "kept"
        if t is not None:
            seen_other = True
    return "switched" if seen_other else "lost"


def score_events(events, match, w=5):
    e = events.copy()
    e["outcome"] = [outcome(match, r.gt_id, r.start, r.end, w) for r in e.itertuples()]
    return e


# ----------------------------------------------------------------------------
# 5. Detections
# ----------------------------------------------------------------------------
def oracle_detections(seq, thr=0.5):
    """Ground-truth boxes of VISIBLE objects only, score 1.0.

    A direct copy of the ground truth would keep boxes through occlusions and
    would therefore never hide anything.
    """
    g = seq.gt[seq.gt.occ < thr]
    return {int(f): np.c_[to_xyxy(d[["x", "y", "w", "h"]].values), np.ones(len(d))]
            for f, d in g.groupby("frame")}


def yolo_detections(seq, cache, weights="yolov8m.pt", conf=0.1, classes=(0, 1, 2, 3, 5, 7),
                    imgsz=1280, device=None):
    """Run YOLOv8 once and cache. conf=0.1 keeps ByteTrack's low-score tier."""
    if os.path.exists(cache):
        return load_detections(cache)
    from ultralytics import YOLO
    model = YOLO(weights)
    rows = []
    for f in range(1, seq.n_frames + 1):
        p = seq.frame_path(f)
        if not p or not os.path.exists(p):
            continue
        r = model.predict(p, conf=conf, classes=list(classes), imgsz=imgsz,
                          device=device, verbose=False)[0]
        b = r.boxes.xyxy.cpu().numpy(); s = r.boxes.conf.cpu().numpy(); c = r.boxes.cls.cpu().numpy()
        rows += [[f, -1, x1, y1, x2 - x1, y2 - y1, sc, int(k)] for (x1, y1, x2, y2), sc, k in zip(b, s, c)]
    os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(cache, header=False, index=False)
    return load_detections(cache)


def load_detections(path):
    if os.path.getsize(path) == 0:
        return {}
    d = pd.read_csv(path, header=None)
    return {int(f): np.c_[to_xyxy(g[[2, 3, 4, 5]].values), g[6].values] for f, g in d.groupby(0)}


def drop_target(dets, seq_gt, gid, frames, thr=0.5):
    """Delete the detections that sit on object `gid` during `frames` (the injected gap)."""
    out = dict(dets)
    boxes = seq_gt[(seq_gt["id"] == gid) & (seq_gt.frame.isin(list(frames)))]
    for r in boxes.itertuples():
        d = out.get(r.frame)
        if d is None or len(d) == 0:
            continue
        iou = iou_matrix(to_xyxy([[r.x, r.y, r.w, r.h]]), d[:, :4])[0]
        out[r.frame] = d[iou < thr]
    return out


# ----------------------------------------------------------------------------
# 6. Trackers (public code)
# ----------------------------------------------------------------------------
class _Args:
    def __init__(self, **k):
        self.__dict__.update(k)


def run_sort(dets, f0, f1, max_age=1, min_hits=3, iou_threshold=0.3, high=0.5):
    """Official SORT. It receives the boxes scoring >= high, the same set as ByteTrack's first round."""
    from pubcode import sort_official as S
    S.KalmanBoxTracker.count = 0
    trk = S.Sort(max_age=max_age, min_hits=min_hits, iou_threshold=iou_threshold)
    rows = []
    for f in range(f0, f1 + 1):
        d = dets.get(f)
        d = d[d[:, 4] >= high] if d is not None and len(d) else np.empty((0, 5))
        for x1, y1, x2, y2, tid in trk.update(d):
            rows.append([f, int(tid), x1, y1, x2 - x1, y2 - y1, 1.0])
    return np.array(rows, float).reshape(-1, 7)


def run_byte(dets, f0, f1, fps=30.0, track_buffer=30, track_thresh=0.5, match_thresh=0.8,
             no_second=False, size=(1080, 1920)):
    """Official ByteTrack. no_second=True switches off the low-score association."""
    from pubcode.byte import byte_tracker as B
    from pubcode.byte.basetrack import BaseTrack
    BaseTrack._count = 0
    args = _Args(track_thresh=track_thresh, track_buffer=track_buffer,
                 match_thresh=match_thresh, mot20=False, no_second=no_second)  # 'mot20' is just the name of a ByteTrack option
    trk = B.BYTETracker(args, frame_rate=fps)
    rows = []
    for f in range(f0, f1 + 1):
        d = dets.get(f)
        d = d if d is not None and len(d) else np.empty((0, 5))
        for t in trk.update(d.copy(), size, size):       # equal sizes -> no rescaling
            x, y, w, h = t.tlwh
            if w * h > 10:
                rows.append([f, t.track_id, x, y, w, h, t.score])
    return np.array(rows, float).reshape(-1, 7)


def run_ocsort(dets, f0, f1, max_age=30, det_thresh=0.5, inertia=0.2, delta_t=3,
               min_hits=3, iou_threshold=0.3, size=(1080, 1920)):
    """Official OC-SORT. inertia=0 switches off its observation-centric momentum (OCM).

    det_thresh=0.5 gives it the same high-score boxes as ByteTrack's first round.
    """
    from pubcode.ocsort import ocsort as O
    O.KalmanBoxTracker.count = 0
    trk = O.OCSort(det_thresh=det_thresh, max_age=max_age, min_hits=min_hits,
                   iou_threshold=iou_threshold, delta_t=delta_t, inertia=inertia, use_byte=False)
    rows = []
    for f in range(f0, f1 + 1):
        d = dets.get(f)
        d = d if d is not None and len(d) else np.empty((0, 5))
        for x1, y1, x2, y2, tid in trk.update(d.copy(), size, size):
            rows.append([f, int(tid), x1, y1, x2 - x1, y2 - y1, 1.0])
    return np.array(rows, float).reshape(-1, 7)


def _byte_buffer(life, fps):
    """ByteTrack keeps a lost track for int(fps / 30 * track_buffer) frames.
    Return the track_buffer that makes that exactly `life` frames."""
    return life * 30.0 / fps + 1e-6


def byte_default_life(fps):
    """Frames ByteTrack keeps a lost track at its public default (track_buffer = 30)."""
    return int(fps / 30.0 * 30)


ARM_A, ARM_AP, ARM_B, ARM_C, ARM_O = ("a  SORT", "a' SORT, matched lifetime", "b  ByteTrack",
                                      "c  ByteTrack, no 2nd round", "o  OC-SORT")
ARM_CODE = {ARM_A: "a", ARM_AP: "ap", ARM_B: "b", ARM_C: "c", ARM_O: "o"}


def make_arms(fps=30.0):
    """The five arms of the study (Table 2 of the report).

    a   SORT, public default: a lost track is deleted after 1 missed frame.
    a'  SORT holding a lost track as long as ByteTrack does (the proposal's
        primary comparison: it removes 'ByteTrack simply waits longer').
    b   ByteTrack, public default (track_buffer = 30).
    c   ByteTrack with the low-score second association switched off (ablation).
    o   OC-SORT (2023), the modern SORT successor, same lifetime as ByteTrack.
    """
    L = byte_default_life(fps)
    return {
        ARM_A:  lambda d, a, b: run_sort(d, a, b, max_age=1),
        ARM_AP: lambda d, a, b: run_sort(d, a, b, max_age=L),
        ARM_B:  lambda d, a, b: run_byte(d, a, b, fps, 30),
        ARM_C:  lambda d, a, b: run_byte(d, a, b, fps, 30, no_second=True),
        ARM_O:  lambda d, a, b: run_ocsort(d, a, b, max_age=L),
    }


def make_sweep_arms(fps=30.0, long_life=90):
    """Gap-sweep arms: each tracker at its default lifetime and at one longer than any gap."""
    L = byte_default_life(fps)
    tb_long = _byte_buffer(long_life, fps)
    return {
        "SORT, default (1 frame)":             lambda d, a, b: run_sort(d, a, b, max_age=1),
        f"ByteTrack, default ({L} frames)":    lambda d, a, b: run_byte(d, a, b, fps, 30),
        f"OC-SORT, matched ({L} frames)":       lambda d, a, b: run_ocsort(d, a, b, max_age=L),
        f"SORT, {long_life} frames":           lambda d, a, b: run_sort(d, a, b, max_age=long_life),
        f"ByteTrack, {long_life} frames":      lambda d, a, b: run_byte(d, a, b, fps, tb_long),
        f"OC-SORT, {long_life} frames":        lambda d, a, b: run_ocsort(d, a, b, max_age=long_life),
    }


# ----------------------------------------------------------------------------
# 7. TrackEval (official metrics)
# ----------------------------------------------------------------------------
def _np_compat():
    for n, t in [("float", float), ("int", int), ("bool", bool)]:
        if not hasattr(np, n):
            setattr(np, n, t)


def write_gt_for_trackeval(seq, root, bench="P23", split="train"):
    d = f"{root}/gt/{bench}-{split}/{seq.name}/gt"
    os.makedirs(d, exist_ok=True)
    g = seq.gt_all[GT_COLS].copy()
    g = g[~in_ignore(g.frame.values, g[["x", "y", "w", "h"]].values, seq.ignore)]
    if not seq.pedestrian_only:
        # TrackEval's MOT evaluator scores one class (pedestrian = 1) and drops the
        # rest, so every row is written as class 1 with its evaluation flag set.
        g["cls"] = 1; g["flag"] = 1; g["vis"] = 1.0
    g.to_csv(f"{d}/gt.txt", header=False, index=False)
    open(f"{d}/../seqinfo.ini", "w").write(
        f"[Sequence]\nname={seq.name}\nimDir=img1\nframeRate={int(round(seq.fps))}\n"
        f"seqLength={seq.n_frames}\nimWidth={seq.width}\nimHeight={seq.height}\nimExt=.jpg\n")


def write_tracks_for_trackeval(trk, seq, tracker, root, bench="P23", split="train"):
    d = f"{root}/trackers/{bench}-{split}/{tracker}/data"
    os.makedirs(d, exist_ok=True)
    trk = np.asarray(trk, float).reshape(-1, 7) if len(trk) else np.empty((0, 7))
    trk = trk[~in_ignore(trk[:, 0], trk[:, 2:6], seq.ignore)]
    with open(f"{d}/{seq.name}.txt", "w") as fh:
        for r in trk:
            fh.write(f"{int(r[0])},{int(r[1])},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f},{r[5]:.2f},1,-1,-1,-1\n")


def trackeval_scores(seqs, trackers, root, bench="P23", split="train"):
    """MOTA, IDF1, HOTA, IDSW, FP, FN for each tracker over `seqs` (COMBINED row too)."""
    _np_compat()
    with contextlib.redirect_stdout(io.StringIO()):      # hide optional-dataset import notes
        import trackeval
    ec = trackeval.Evaluator.get_default_eval_config()
    ec.update(USE_PARALLEL=False, PRINT_RESULTS=False, PRINT_CONFIG=False, PRINT_ONLY_COMBINED=True,
              TIME_PROGRESS=False, OUTPUT_SUMMARY=False, OUTPUT_DETAILED=False, PLOT_CURVES=False,
              OUTPUT_EMPTY_CLASSES=False, DISPLAY_LESS_PROGRESS=True, BREAK_ON_ERROR=True,
              RETURN_ON_ERROR=False, LOG_ON_ERROR=None)
    # 'MotChallenge2DBox' is TrackEval's name for the plain-text box FORMAT we write; no MOT data is used
    dc = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dc.update(GT_FOLDER=f"{root}/gt", TRACKERS_FOLDER=f"{root}/trackers", BENCHMARK=bench,
              SPLIT_TO_EVAL=split, TRACKERS_TO_EVAL=list(trackers), DO_PREPROC=True,
              SEQ_INFO={s.name: s.n_frames for s in seqs}, PRINT_CONFIG=False,
              SKIP_SPLIT_FOL=False, CLASSES_TO_EVAL=["pedestrian"])
    with contextlib.redirect_stdout(io.StringIO()):
        ev = trackeval.Evaluator(ec)
        ds = [trackeval.datasets.MotChallenge2DBox(dc)]
        ms = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
        res, _ = ev.evaluate(ds, ms)
    rows = []
    for t in trackers:
        for s, r in res["MotChallenge2DBox"][t].items():
            r = r["pedestrian"]
            rows.append(dict(tracker=t, seq=s.replace("COMBINED_SEQ", "ALL"),
                             MOTA=100 * r["CLEAR"]["MOTA"], IDF1=100 * r["Identity"]["IDF1"],
                             HOTA=100 * float(np.mean(r["HOTA"]["HOTA"])),
                             DetA=100 * float(np.mean(r["HOTA"]["DetA"])),
                             AssA=100 * float(np.mean(r["HOTA"]["AssA"])),
                             IDSW=int(r["CLEAR"]["IDSW"]), FP=int(r["CLEAR"]["CLR_FP"]),
                             FN=int(r["CLEAR"]["CLR_FN"]), GT=int(r["CLEAR"]["CLR_TP"] + r["CLEAR"]["CLR_FN"])))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 8. Statistics
# ----------------------------------------------------------------------------
def survival(e):
    """S = kept / events, over events where the object had an identity at entry."""
    e = e[e.outcome != "untracked"]
    return float((e.outcome == "kept").mean()) if len(e) else float("nan")


def cluster_boot(df, stat, n=10000, seed=0, key=("seq",)):
    """95% interval for stat(df), resampling whole videos (events are not independent).

    v2: the default cluster is the video; pass key=("seq", "gt_id") for v1's per-track resampling.
    """
    if len(df) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    groups = [g for _, g in df.groupby(list(key))]
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        vals.append(stat(pd.concat([groups[i] for i in pick])))
    return tuple(np.nanpercentile(vals, [2.5, 97.5]))


def fast_cluster_boot(kept, cluster, n=10000, seed=0, kept_b=None):
    """Same idea, vectorised: resample clusters, return CI of S (or of S_a - S_b)."""
    kept = np.asarray(kept, float)
    if len(kept) == 0:
        return (float("nan"), float("nan"))
    _, inv = np.unique(cluster, return_inverse=True)
    m = inv.max() + 1
    cnt = np.bincount(inv, minlength=m).astype(float)
    sa = np.bincount(inv, weights=kept, minlength=m)
    sb = np.bincount(inv, weights=np.asarray(kept_b, float), minlength=m) if kept_b is not None else None
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, m, (n, m))
    tot = cnt[pick].sum(1)
    v = sa[pick].sum(1) / tot
    if sb is not None:
        v = v - sb[pick].sum(1) / tot
    return tuple(np.percentile(v, [2.5, 97.5]))


def mcnemar(a_kept, b_kept):
    """Paired test on event outcomes. Descriptive only: it assumes independent pairs."""
    from scipy.stats import chi2, binomtest
    a = np.asarray(a_kept, bool); b = np.asarray(b_kept, bool)
    n10 = int((a & ~b).sum()); n01 = int((~a & b).sum())
    if n10 + n01 == 0:
        return dict(only_a=0, only_b=0, p=1.0, test="none discordant")
    if n10 + n01 < 25:
        return dict(only_a=n10, only_b=n01, p=float(binomtest(n10, n10 + n01, 0.5).pvalue), test="exact binomial")
    x2 = (abs(n10 - n01) - 1) ** 2 / (n10 + n01)
    return dict(only_a=n10, only_b=n01, p=float(chi2.sf(x2, 1)), test="McNemar chi2")


def k50(ks, S):
    """Eq. 3: gap length at which S crosses 0.5 (linear interpolation; gaps with no data skipped)."""
    pts = [(k, s) for k, s in zip(ks, S) if s == s]
    if not pts:
        return "n/a"
    for (ka, sa), (kb, sb) in zip(pts, pts[1:]):
        if sa >= 0.5 > sb:
            return round(ka + (sa - 0.5) / (sa - sb) * (kb - ka), 1)
    if pts[0][1] < 0.5:
        return f"<{pts[0][0]}"
    return f">{pts[-1][0]}"


# ----------------------------------------------------------------------------
# 9. Controlled gap sweep
# ----------------------------------------------------------------------------
def pick_gap_targets(seq, ks, n_total=50, per_class=10, pre=10, post=10, seed=0, clear=0.1):
    """One start frame per GT track, stratified by class.

    Needs `pre` clearly visible frames before the gap. Visibility after the gap is
    checked per k, because the gap's boxes are deleted anyway.
    """
    rng = np.random.default_rng(seed)
    kmax = max(ks)
    cand = []
    for gid, tr in seq.gt.groupby("id"):
        tr = tr.sort_values("frame")
        fr = tr.frame.values; ok = dict(zip(fr, tr.occ.values < clear))
        starts = [s for s in fr if all(ok.get(f, False) for f in range(s - pre, s))
                  and (s + kmax + post - 1) in ok]
        if not starts:
            continue
        s = int(rng.choice(starts))
        valid = {k: all(ok.get(f, False) for f in range(s + k, s + k + post)) for k in ks}
        if valid.get(0, True) and any(valid.values()):    # every target also runs the zero-gap control
            cand.append(dict(seq=seq.name, gt_id=int(gid), cls=int(tr.cls.iloc[0]), start=s, valid=valid))
    c = pd.DataFrame(cand)
    if len(c) == 0:
        return c
    classes = sorted(c.cls.unique())
    quota = per_class if len(classes) > 1 else n_total
    out = [g.sample(min(quota, len(g)), random_state=seed) for _, g in c.groupby("cls")]
    return pd.concat(out).head(n_total).reset_index(drop=True)


def gap_sweep(seq, dets, arms, targets, ks, w=5, warm=60, tail=15, progress=None):
    """For every target, gap length and arm: delete the target's boxes and re-track.

    Each run covers a window around the gap (warm-up frames before it), which is
    enough because only the identity just before and just after matters.
    """
    rows = []
    gt = seq.gt
    for ti, t in enumerate(targets.itertuples()):
        for k in ks:
            if not t.valid[k]:
                continue
            a = max(1, t.start - warm); b = min(seq.n_frames, t.start + k + w + tail)
            d = {f: dets[f] for f in range(a, b + 1) if f in dets}
            if k > 0:
                d = drop_target(d, gt, t.gt_id, range(t.start, t.start + k))
            sub = gt[(gt.frame >= a) & (gt.frame <= b)]
            for name, fn in arms.items():
                m = match_frames(sub, fn(d, a, b))
                rows.append(dict(seq=seq.name, gt_id=t.gt_id, cls=t.cls, k=k, arm=name,
                                 outcome=outcome(m, t.gt_id, t.start, t.start + k - 1, w)))
        if progress:
            progress(ti + 1, len(targets))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 10. Identity switches and the case study
# ----------------------------------------------------------------------------
def find_switches(seq, match, dets, events, w=5):
    """Every change of tracker id on a GT object, with a rule-based cause.

    Causes (automatic, to be confirmed by eye):
      occlusion      the object was hidden (occ >= 0.5) between the two identities
      detector miss  it was visible but had no detection (IoU >= 0.5) in some frame
      association    it was visible and detected in every frame, yet the id changed
    """
    rows = []
    ev = {g: d for g, d in events.groupby("gt_id")} if len(events) else {}
    for gid, tr in seq.gt.groupby("id"):
        tr = tr.sort_values("frame")
        last_id, last_f = None, None
        for r in tr.itertuples():
            t = match.get(r.frame, {}).get(gid)
            if t is None:
                continue
            if last_id is not None and t != last_id:
                span = tr[(tr.frame > last_f) & (tr.frame <= r.frame)]
                hidden = bool((span.occ >= 0.5).any()) or (r.frame - last_f > len(span))
                missed = False
                for s in span[span.occ < 0.5].itertuples():
                    d = dets.get(s.frame)
                    if d is None or len(d) == 0 or \
                            iou_matrix(to_xyxy([[s.x, s.y, s.w, s.h]]), d[:, :4]).max() < 0.5:
                        missed = True
                        break
                e = ev.get(gid)
                # inside an event = some occlusion event overlaps the two identities
                inside = bool(((e.start <= r.frame) & (e.end >= last_f)).any()) if e is not None else False
                rows.append(dict(seq=seq.name, gt_id=int(gid), cls=int(r.cls), from_frame=int(last_f),
                                 frame=int(r.frame), old_id=int(last_id), new_id=int(t),
                                 gap=int(r.frame - last_f - 1), in_event=inside,
                                 cause="occlusion" if hidden else ("detector miss" if missed else "association")))
            last_id, last_f = t, r.frame
    return pd.DataFrame(rows)


def pick_case_study(sw, n=10, seed=0):
    """Stratified, seeded draw: every cause with >= 2 switches is represented."""
    if len(sw) <= n:
        return sw.copy()
    rng = np.random.default_rng(seed)
    sw = sw.sample(frac=1.0, random_state=seed)
    picked = []
    causes = [c for c, g in sw.groupby("cause") if len(g) >= 2]
    while len(picked) < n:
        added = False
        for c in causes or list(sw.cause.unique()):
            pool = sw[(sw.cause == c) & (~sw.index.isin(picked))]
            if len(pool) and len(picked) < n:
                picked.append(pool.index[0]); added = True
        if not added:
            rest = sw[~sw.index.isin(picked)]
            picked += list(rest.index[: n - len(picked)])
    return sw.loc[picked].sort_values(["cause", "seq", "frame"])


PROPOSED_FIX = {
    "occlusion": "Keep the lost track alive longer and re-match on a prediction anchored "
                 "to the last observation (longer lifetime; observation-centric re-update).",
    "detector miss": "Fix the detector, not the tracker: lower the score threshold for existing "
                     "tracks or use a detector trained on this domain.",
    "association": "The boxes were there: tighten matching (add appearance or motion-direction "
                   "cost) so a neighbour cannot take the identity.",
}


def _pixelate(img, block=10):
    """Coarse pixelation: road users stay recognisable as vehicles, faces and plates do not."""
    import cv2
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, w // block), max(1, h // block)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def draw_strip(seq, sw_row, trk, out_png, pad=2, anonymise=False):
    """Frames around one switch: GT box in white, old identity blue, new identity orange."""
    import cv2
    frames = sorted(set([sw_row.from_frame, (sw_row.from_frame + sw_row.frame) // 2, sw_row.frame,
                         min(seq.n_frames, sw_row.frame + pad)]))
    g = seq.gt[seq.gt["id"] == sw_row.gt_id].set_index("frame")
    box = g.loc[[f for f in frames if f in g.index], ["x", "y", "w", "h"]].values
    if len(box) == 0:
        return None
    x1 = max(0, int(box[:, 0].min() - 160)); y1 = max(0, int(box[:, 1].min() - 120))
    x2 = min(seq.width, int((box[:, 0] + box[:, 2]).max() + 160))
    y2 = min(seq.height, int((box[:, 1] + box[:, 3]).max() + 120))
    tiles = []
    for f in frames:
        img = cv2.imread(seq.frame_path(f)) if seq.img_dir else None
        if img is None:
            img = np.full((seq.height, seq.width, 3), 40, np.uint8)
        if anonymise:
            img = _pixelate(img)
        for r in trk[trk[:, 0] == f]:
            hit = int(r[1]) in (sw_row.old_id, sw_row.new_id)
            # OpenCV colours are BGR: old identity blue, new identity orange
            col = (214, 120, 42) if int(r[1]) == sw_row.old_id else (52, 104, 235) if hit else (150, 150, 150)
            p = (int(r[2]), int(r[3])); q = (int(r[2] + r[4]), int(r[3] + r[5]))
            cv2.rectangle(img, p, q, col, 3 if hit else 1)
            if hit:
                cv2.putText(img, f"id {int(r[1])}", (p[0], max(18, p[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
        if f in g.index:
            r = g.loc[f]
            cv2.rectangle(img, (int(r.x), int(r.y)), (int(r.x + r.w), int(r.y + r.h)), (255, 255, 255), 1)
        t = img[y1:y2, x1:x2].copy()
        cv2.putText(t, f"frame {f}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        tiles.append(t)
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    cv2.imwrite(out_png, np.hstack(tiles))
    return out_png


# ----------------------------------------------------------------------------
# 11. Negative controls
# ----------------------------------------------------------------------------
def gt_as_tracker(seq):
    g = seq.gt
    return np.c_[g[["frame", "id", "x", "y", "w", "h"]].values.astype(float), np.ones(len(g))]


def swapped_tracker(seq):
    """Copy of the GT in which two long-lived objects exchange ids half-way through."""
    g = seq.gt
    life = g.groupby("id").frame.agg(["min", "max"])
    mid = (g.frame.min() + g.frame.max()) // 2
    both = life[(life["min"] < mid - 5) & (life["max"] > mid + 5)].index[:2]
    if len(both) < 2:
        return None
    t = gt_as_tracker(seq)
    a, b = both
    late = t[:, 0] >= mid
    ia = late & (t[:, 1] == a); ib = late & (t[:, 1] == b)
    t[ia, 1] = b; t[ib, 1] = a
    return t


