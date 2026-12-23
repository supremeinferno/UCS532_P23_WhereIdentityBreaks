"""
tools/waiting_public.py - run five newer public trackers on the same boxes as ours, for tools/waiting_test.py.

    python tools/waiting_public.py BOXMOT_PYTHON [--work FOLDER] [--jobs 4]        # about an hour on an Apple M4

Deep OC-SORT, StrongSORT, Hybrid-SORT and BoostTrack++ come from BoxMOT, each with a memory of 1 and of 3 seconds and
otherwise as shipped, with the ReID model of docs/v2_boxmot_pin.md. FastTracker, by the authors of the 12 videos, comes
from its own project at a pinned commit, with the shipped settings except: no road areas (those shipped belong to
another camera), and the score limit and memory of the OC-SORT rows next to the shipped ones.
Writes runs/v2/waiting/public/<video>.csv.gz.
"""
import argparse
import contextlib
import glob
import hashlib
import importlib.util
import io
import os
import sys
import types
import urllib.request
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "tools"), os.path.join(ROOT, "data/ext")):
    if p not in sys.path:
        sys.path.insert(0, p)
import boxmot_job as BJ                                      # noqa: E402
from p23 import core as C, data as D                         # noqa: E402
from waiting_test import detections                          # noqa: E402

TRACKERS, SECONDS = ("Deep OC-SORT", "StrongSORT", "Hybrid-SORT", "BoostTrack++"), (1, 3)
REID = os.path.join(ROOT, "data/weights_reid/osnet_x0_25_msmt17.pt")


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


FAST_URL = "https://raw.githubusercontent.com/Hamidreza-Hashempoor/FastTracker/d35eeda120981c7138b70d13f87bcb4f9fbcbe52/yolox/tracker/fasttracker.py"
FAST_SHA = "a03dfbf27481fdd6ffc440950de75647b60dabe787dba72bd21e0c7e136ec7ca"
FAST = dict(track_thresh=0.7, track_buffer=30, match_thresh=0.85, reset_velocity_offset_occ=5, reset_pos_offset_occ=3,
            enlarge_bbox_occ=1.1, dampen_motion_occ=0.89, active_occ_to_lost_thresh=10, init_iou_suppress=0.8)      # its shipped settings "004"


def fasttracker():
    """The published file. Its helpers are ByteTrack's, so it uses the copies that p23/core.py has made importable."""
    path = os.path.join(ROOT, "data/ext/fasttracker.py")
    if not os.path.exists(path):
        with urllib.request.urlopen(FAST_URL) as r, open(path + ".part", "wb") as f:
            f.write(r.read())
        os.replace(path + ".part", path)
    if sha(path) != FAST_SHA:
        sys.exit(f"{path} is not the pinned file")
    with open(path, encoding="utf-8") as f:
        t = f.read()
    for old, new in (("import torch\nimport torch.nn.functional as F\n", ""), ("from .kalman_filter", "from pubcode.byte.kalman_filter"),
                     ("from yolox.tracker import matching", "from pubcode.byte import matching"), ("from .basetrack", "from pubcode.byte.basetrack")):
        t = C._patch(t, old, new, f"fasttracker: {old[:20]}")
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader("fasttracker", loader=None))
    exec(compile(t, path, "exec"), m.__dict__)
    return m


def run_fasttracker(m, boxes, s, thresh, life):
    from pubcode.byte.basetrack import BaseTrack
    BaseTrack._count = 0
    with contextlib.redirect_stdout(io.StringIO()):
        t = m.Fasttracker(types.SimpleNamespace(mot20=False), {**FAST, "track_thresh": thresh, "track_buffer": life}, s.fps)
        rows = []
        for f in range(1, s.n_frames + 1):
            size = (s.height, s.width)
            rows += [(f, x.track_id, *x.tlwh, x.score) for x in t.update(boxes.get(f, np.empty((0, 5))).copy(), size, size)]
    return np.array(rows, float).reshape(-1, 7)


def one_video(a):
    name, python, work, out = a
    s = D.load_traffic_sequence(f"{ROOT}/data/fasttracker/{name}")
    frames = [os.path.abspath(s.frame_path(f)) for f in range(1, s.n_frames + 1)]
    h = hashlib.sha256()
    for x in frames:
        h.update(sha(x).encode())
    runs = [dict(name=f"{k} {L}s", input="v8", tracker=BJ.TRACKERS[k]["tracker"], life=int(round(L * s.fps)),
                 options=BJ.TRACKERS[k]["options"]) for k in TRACKERS for L in SECONDS]
    boxes = {f: d[:, :5] for f, d in detections(name).items()}
    job = BJ.write_job(work, name, {"v8": boxes}, runs, s.n_frames, s.width, s.height,
                       frames=dict(zip=None, names=frames, sha256=h.hexdigest()), reid=dict(path=REID, sha256=sha(REID)))
    BJ.run(python, job)
    got, _ = BJ.read(job)
    m = fasttracker()
    for t in (0.7, 0.5, 0.3):
        for L in (30, 90):
            got[f"FastTracker t{t} L{L}"] = run_fasttracker(m, boxes, s, t, L)
    T = pd.concat([pd.DataFrame(np.round(t, 2), columns=["frame", "id", "x", "y", "w", "h", "score"]).assign(tracker=k)
                   for k, t in got.items()])
    T.astype({"frame": int, "id": int}).to_csv(f"{out}/{name}.csv.gz", index=False)
    print(name, len(T), "rows", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("python", metavar="BOXMOT_PYTHON")
    ap.add_argument("--work", default=os.path.join(ROOT, "runs/v2/waiting/jobs"))
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    out = os.path.join(ROOT, "runs/v2/waiting/public")
    os.makedirs(out, exist_ok=True)
    C.setup_public_code(os.path.join(ROOT, "data/ext"))
    fasttracker()
    names = sorted(os.path.basename(os.path.dirname(p.rstrip("/"))) for p in glob.glob(f"{ROOT}/data/fasttracker/*/gt/"))
    with Pool(a.jobs) as pool:
        pool.map(one_video, [(n, a.python, a.work, out) for n in names], chunksize=1)


if __name__ == "__main__":
    main()
