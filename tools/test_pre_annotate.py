"""
tools/test_pre_annotate.py - tests of the labelling kit (tools/pre_annotate.py), of the files it gives to CVAT
(p23/cvat.py) and of the label list to paste (docs/cvat_labels.json). The video and the detector are made up.

    python tools/test_pre_annotate.py
"""
import os, re, sys, json, shutil, tempfile, zipfile
import cv2
import numpy as np

sys.modules["huggingface_hub"] = None
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import pre_annotate as PA                       # noqa: E402
from p23 import core as C, cvat as CV           # noqa: E402

TMP = tempfile.mkdtemp(prefix="p23_kit_test_")
EXT = os.path.join(ROOT, "data", "ext")
W, H, SECONDS = 640, 360, 4
results = []


def test(fn):
    try:
        fn(); results.append((fn.__name__, "PASS"))
    except BaseException as e:
        results.append((fn.__name__, f"FAIL {e!r}"[:600]))
    return fn


def video():
    p = os.path.join(TMP, "clip.mp4")
    w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    for f in range(30 * SECONDS):
        w.write(np.full((H, W, 3), (f * 2) % 255, np.uint8))
    w.release()
    return p


def scene(f):
    """Boxes (xyxy, score, COCO class) on kit frame f (from 1): a car, a motorcycle with its rider that is lost on
    frames 16-22, a car that leaves at the right edge, and a car too small to label."""
    out = [(100, 60, 200, 120, 0.9, 2), (300, 20, 316, 34, 0.9, 2)]
    if not 16 <= f <= 22:
        x = 60 + 5 * f
        out += [(x, 200, x + 40, 240, 0.8, 3), (x + 5, 170, x + 35, 225, 0.8, 0)]
    if f <= 14:
        out.append((460 + 12 * f, 250, 560 + 12 * f, 310, 0.9, 2))
    return np.array(out, float)


def fake_detect(paths, weights, conf):
    for p in paths:
        r = scene(int(os.path.basename(p)[:6]))
        yield p, r[:, :4], r[:, 4], r[:, 5].astype(int)


VIDEO = video()
PA.detect, REAL_DETECT = fake_detect, PA.detect


def kit(tag, *more):
    out = os.path.join(TMP, tag)
    return out, PA.main([VIDEO, "--clip", "C01", "--duration", str(SECONDS), "--out", out, "--ext", EXT, *more])


def as_cvat(path, n):
    """What CVAT makes of an uploaded "CVAT 1.1" file (load_anno and TrackManager in v2.87.0): it stores the keyframes
    only, fills the frames between two of them along a straight line, draws nothing from an Outside keyframe to the
    next one, and carries a last box that is not Outside on to the end. -> {track: (label, {our frame: box})}"""
    b, _ = CV.read_cvat_video(path)
    out = {}
    for t, g in b[b.keyframe].groupby("track"):
        g = g.sort_values("frame")
        fr, box, gone = list(g.frame + 1), g[["x", "y", "w", "h"]].values, list(g.outside)
        got = {}
        for k in range(len(fr)):
            if gone[k]:
                continue
            got[fr[k]] = tuple(box[k])
            for f in range(fr[k] + 1, fr[k + 1] if k + 1 < len(fr) else n + 1):
                got[f] = PA.between({0: box[k], 1: box[k + 1]}, 0, 1, (f - fr[k]) / (fr[k + 1] - fr[k])) if k + 1 < len(fr) else tuple(box[k])
        out[int(t)] = (g.label.iloc[0], got)
    return out


@test
def a_clip_becomes_frames_boxes_and_a_record():
    out, meta = kit("run")
    n = 10 * SECONDS
    names = zipfile.ZipFile(os.path.join(out, "frames.zip")).namelist()
    assert names == [f"{i:06d}.jpg" for i in range(1, n + 1)], names[:3]
    c = json.load(open(os.path.join(out, "clip.json")))
    assert (c["n_frames"], c["fps"], c["width"], c["height"], c["prelabels"], c["name"]) == (n, 10.0, W, H, True, "C01"), c
    assert len(c["video_sha256"]) == 64 and c == meta
    tr = as_cvat(os.path.join(out, "prelabels_cvat.zip"), n)
    assert sorted(lab for lab, _ in tr.values()) == ["car", "car", "two-wheeler"], tr      # the tiny car is left out


@test
def a_lost_object_keeps_its_box_and_one_that_left_does_not():
    out, _ = kit("gap")
    tr = as_cvat(os.path.join(out, "prelabels_cvat.zip"), 40)
    tw = next(b for lab, b in tr.values() if lab == "two-wheeler")
    assert set(range(3, 41)) <= set(tw), sorted(set(range(1, 41)) - set(tw))            # also on frames 16-22, where it was lost
    x, y, w, h = tw[19]
    assert abs(x - (60 + 5 * 19)) < 8 and abs(y - 170) < 4 and abs(y + h - 240) < 4, tw[19]   # rider inside the box
    left = next(b for lab, b in tr.values() if lab == "car" and b[min(b)][0] > 400)
    assert max(left) <= 16 and max(x + w for x, y, w, h in left.values()) <= W, left     # cut at the edge, then ended
    b, _ = CV.read_cvat_video(os.path.join(out, "prelabels_cvat.zip"))
    assert b.outside.sum() == 1 and b.scene_hidden.isna().all(), b[b.outside]            # Outside only after it left


@test
def few_keyframes_still_follow_every_box():
    rng = np.random.default_rng(0)
    path = {f: (100 + 6 * f + (0 if f < 60 else 0.12 * (f - 60) ** 2), 300 + 40 * np.sin(f / 15) + rng.normal(0, 0.4), 60, 90)
            for f in range(1, 121) if not 80 <= f <= 95}
    keep = PA.keyframes(path)
    assert keep[0] == 1 and keep[-1] == 120 and {79, 96} <= set(keep), keep              # both sides of the gap
    assert len(keep) < len(path) / 4 and max(np.diff([k for k in keep if k <= 79])) <= PA.MAX_STEP, keep
    p = CV.write_cvat_video(os.path.join(TMP, "one.zip"), [("bus", {f: path[f] for f in keep})], 200)
    got = as_cvat(p, 200)[0][1]
    assert sorted(got) == list(range(1, 121))                                            # closed after its last box
    f = sorted(path)
    iou = np.diag(C.iou_matrix(C.to_xyxy([got[k] for k in f]), C.to_xyxy([path[k] for k in f])))
    assert iou.min() >= PA.MIN_IOU - 0.01, iou.min()


@test
def the_whole_clip_track_is_not_closed():
    p = CV.write_cvat_video(os.path.join(TMP, "full.zip"), [("car", {1: (0, 0, 10, 10), 5: (4, 0, 10, 10)})], 5)
    b, _ = CV.read_cvat_video(p)
    assert not b.outside.any() and list(b.frame) == [0, 4], b
    try:
        CV.write_cvat_video(p, [("cars", {1: (0, 0, 1, 1)})], 5)
    except ValueError:
        return
    raise AssertionError("a label that is not in the guide was accepted")


@test
def two_clips_never_mix():
    out, _ = kit("mix")
    before = sorted(os.listdir(os.path.join(out, "frames")))
    for args in (["--out", out], ["--out", os.path.join(TMP, "x"), "--clip", "C 01/.."]):
        try:
            PA.main([VIDEO, "--clip", "C02", "--ext", EXT, *args])
        except SystemExit as e:
            assert "not empty" in str(e) or "letters, digits" in str(e), e
        else:
            raise AssertionError(args)
    assert sorted(os.listdir(os.path.join(out, "frames"))) == before


@test
def without_prelabels_no_detector_runs():
    PA.detect = None
    try:
        out, meta = kit("bare", "--no-prelabels")
    finally:
        PA.detect = fake_detect
    assert sorted(os.listdir(out)) == ["clip.json", "frames", "frames.zip"] and meta["prelabels"] is False


@test
def wrong_weights_are_not_opened():
    bad = os.path.join(TMP, "rtdetr-l.pt")
    open(bad, "wb").write(b"not the pinned file")
    try:
        next(REAL_DETECT(["x.jpg"], bad, 0.35))
    except RuntimeError as e:
        assert "sha256" in str(e), e
        return
    except ImportError:                          # no Ultralytics in this environment: nothing was opened either
        return
    raise AssertionError("opened")


@test
def the_label_list_is_the_guides():
    text = open(os.path.join(ROOT, "docs", "cvat_labels.json"), encoding="utf-8").read()
    L = json.loads(text)
    assert L == CV.label_list(), "docs/cvat_labels.json differs from p23.cvat.label_list()"
    assert [x["name"] for x in L] == CV.LABELS
    for x in L:                                  # the checks CVAT's own editor makes (labels-editor/common.ts, v2.87.0)
        assert x["type"] == "rectangle" and isinstance(x["attributes"], list)
        for a in x["attributes"]:
            assert a["input_type"] == "checkbox" and a["mutable"] is True and a["default_value"] in ("true", "false")
            assert a["values"] and all(isinstance(v, str) for v in a["values"])
    guide = open(os.path.join(ROOT, "docs", "v2_annotation_guide.md"), encoding="utf-8").read()
    table = re.findall(r"^\| `([a-z-]+)` \|", guide[guide.index("## Step 3"):guide.index("## Step 4")], re.M)
    assert table == [l for l in CV.LABELS if l != "ignore_region"], table


if __name__ == "__main__":
    for n, s in results:
        print(f"{s[:4]}  {n}" + ("" if s == "PASS" else f"\n      {s}"))
    ok = all(s == "PASS" for _, s in results)
    shutil.rmtree(TMP, ignore_errors=True)
    print("ALL PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)
