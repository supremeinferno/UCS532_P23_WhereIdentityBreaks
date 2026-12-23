"""
tools/test_detstudy_mostly_hidden.py - tests of tools/detstudy_mostly_hidden.py: the trigger and the sample on
made-up boxes, then the pictures on real FastTracker frames and ground truth with made-up detections (no real
detection is read). The picture test is skipped if the FastTracker frames are not on this computer.

    python tools/test_detstudy_mostly_hidden.py
"""
import os, sys, json, tempfile
import numpy as np
import pandas as pd

sys.modules["huggingface_hub"] = None
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import detstudy_mostly_hidden as M             # noqa: E402
from p23 import core as C, data as D, detstudy as DS   # noqa: E402
from p23.util import load_config               # noqa: E402

S = load_config(os.path.join(ROOT, "configs/default.yaml"))["detection_study"]
TMP = tempfile.mkdtemp(prefix="p23_mostly_hidden_test_")
results = []


def test(fn):
    try:
        fn(); results.append((fn.__name__, "PASS"))
    except BaseException as e:
        results.append((fn.__name__, f"FAIL {e!r}"[:400]))
    return fn


def made_up(n):
    rng = np.random.default_rng(1)
    B = pd.DataFrame({"video": rng.choice(["v1", "v2"], n), "frame": rng.integers(1, 500, n), "id": np.arange(n),
                      "vis": rng.choice(["visible", "partly", "mostly"], n), "ev": rng.random(n) < 0.9,
                      "hit_UVH-26": np.where(rng.random(n) < 0.4, 0.6, np.nan),
                      "hit_COCO": np.where(rng.random(n) < 0.3, rng.choice([0.1, 0.7], n), np.nan)})
    return B


@test
def trigger_is_above_0_3_for_either_detector():
    rec = lambda a, b: {"check_mostly_hidden": [{"recall_COCO": a, "recall_UVH-26": b}]}
    assert not M.tripped(rec(0.3, 0.3)) and M.tripped(rec(0.31, 0.0)) and M.tripped(rec(0.0, 0.5))
    assert not M.tripped({"check_mostly_hidden": []})


@test
def sample_is_seeded_and_only_matched_mostly_hidden_boxes():
    B = made_up(2000)
    s = M.sample(B, 0.25)
    assert len(s) == M.N_SAMPLE and s.equals(M.sample(B, 0.25))
    assert (s.vis == "mostly").all() and s.ev.all()
    assert ((s["hit_UVH-26"] >= 0.25) | (s["hit_COCO"] >= 0.25)).all()
    assert s[["video", "frame", "id"]].apply(tuple, axis=1).is_monotonic_increasing
    small = M.sample(B.head(40), 0.25)          # fewer than N_SAMPLE: all of them
    m = B.head(40)
    assert len(small) == int(((m.vis == "mostly") & m.ev & ((m["hit_UVH-26"] >= 0.25) | (m["hit_COCO"] >= 0.25))).sum())


@test
def pictures_on_real_frames_with_made_up_detections():
    root = os.path.join(ROOT, "data/fasttracker")
    video = "task_day_occlusion"
    if not os.path.isdir(os.path.join(root, video, "img1")):
        print("FastTracker frames not found: picture test skipped")
        return
    q = D.load_traffic_sequence(os.path.join(root, video))
    C.add_occlusion(q)
    g = q.gt_all
    tw = DS.ids_for(q.class_names, S["datasets"]["fasttracker"]["tw"])
    hid = g[g.cls.isin(tw) & (g.occ >= 0.9)].sort_values(["frame", "id"]).head(3)
    assert len(hid) == 3
    out = os.path.join(TMP, "out")
    os.makedirs(out)
    json.dump({"check_mostly_hidden": [{"recall_COCO": 0.5, "recall_UVH-26": 0.2}]}, open(os.path.join(out, "results.json"), "w"))
    B = pd.DataFrame({"video": video, "frame": hid.frame.values, "id": hid.id.values, "vis": "mostly", "ev": True,
                      "hit_UVH-26": [0.6, np.nan, 0.6], "hit_COCO": [np.nan, 0.7, 0.7]})
    B.to_csv(os.path.join(out, f"boxes_{S['imgsz']}.csv.gz"), index=False)
    for n, cls in (("COCO", "motorcycle"), ("UVH-26", "Two-wheeler")):    # made up: one box on each hidden bike
        p = os.path.join(out, "dets", f"{n}_{S['imgsz']}", f"{video}.csv.gz")
        os.makedirs(os.path.dirname(p))
        pd.DataFrame({"frame": hid.frame.values, "x": hid.x.values + 3, "y": hid.y.values, "w": hid.w.values,
                      "h": hid.h.values, "conf": 0.8, "cls": cls}).to_csv(p, index=False)
    M.main(root, out)
    s = pd.read_csv(os.path.join(out, "mostly_hidden", "sample.csv"))
    assert len(s) == 3 and (s.hidden_share >= 0.9).all() and s.category.isna().all()
    assert set(s.cls) <= {"bike", "motorbike"} and (s.occluder_id >= 0).all()
    assert os.path.exists(os.path.join(out, "mostly_hidden", "sheet_1.png"))


if __name__ == "__main__":
    w = max(len(n) for n, _ in results)
    for n, r in results:
        print(f"{n:<{w}}  {r}")
    bad = [n for n, r in results if r != "PASS"]
    print("ALL PASS" if not bad else f"{len(bad)} FAILED")
    sys.exit(1 if bad else 0)
