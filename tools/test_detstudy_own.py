"""
tools/test_detstudy_own.py - tests of tools/detstudy_own.py on made-up clips: the shared made-up export
(tools/cvat_fixtures.py) with made-up frames, a fake detector and made-up detections. No real detector
runs and nothing is downloaded.

    python tools/test_detstudy_own.py
"""
import os, sys, json, copy, types, zipfile, tempfile, platform
import numpy as np
import pandas as pd
from PIL import Image

sys.modules["huggingface_hub"] = None            # nothing may be downloaded
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import detstudy_own as O                         # noqa: E402
from cvat_fixtures import N, scenario, write_xml  # noqa: E402
from p23.util import load_config                 # noqa: E402

CFG = load_config(os.path.join(ROOT, "configs/default.yaml"))
S = CFG["detection_study"]
TMP = tempfile.mkdtemp(prefix="p23_detstudy_own_test_")
results = []


def test(fn):
    try:
        fn(); results.append((fn.__name__, "PASS"))
    except BaseException as e:                   # SystemExit too: a stage that stops is a failure here
        results.append((fn.__name__, f"FAIL {e!r}"[:400]))
    return fn


def raises(kind, fn, *a):
    try:
        fn(*a)
    except kind:
        return True
    raise AssertionError(f"{fn.__name__} did not raise {kind.__name__}")


def make_clip(clips, name, bus_x1=600, n_images=N, size=(1920, 1080), filt="", xml_size=N, tick=(),
              info=None, label=None):
    """A clip folder: export, frames.zip (image k has grey level 3k, so its number can be read back) and clip.json.
    tick: CVAT frames on which the two-wheeler (track 0, our ID 1) has scene_hidden ticked."""
    d = os.path.join(clips, name)
    os.makedirs(d, exist_ok=True)
    T = scenario(bus_x1)
    T[0] = (label or T[0][0], [(f, x1, y1, x2, y2, out, f in tick) for f, x1, y1, x2, y2, out, sh in T[0][1]])
    write_xml(T, os.path.join(d, f"{name}_cvat.zip"), filt=filt, size=xml_size)
    with zipfile.ZipFile(os.path.join(d, "frames.zip"), "w", zipfile.ZIP_STORED) as z:
        for k in range(1, n_images + 1):
            p = os.path.join(TMP, "frame.jpg")
            Image.new("RGB", size, (3 * k, 3 * k, 3 * k)).save(p, quality=95)
            z.write(p, f"{k:06d}.jpg")
    rec = dict(name=name, fps=10.0, n_frames=n_images, width=size[0], height=size[1], video_sha256="0" * 64,
               prelabels=False)
    rec.update(info or {})
    json.dump({k: v for k, v in rec.items() if v is not None}, open(os.path.join(d, "clip.json"), "w"))
    return d


CLIPS, OUT = os.path.join(TMP, "clips"), os.path.join(TMP, "out")
make_clip(CLIPS, "clip_a", tick=(10, 11))
make_clip(CLIPS, "clip_b", bus_x1=650, info=dict(prelabels=True))


@test
def manifest_passes_good_clips():
    O.manifest(OUT, CLIPS)
    F = json.load(open(os.path.join(OUT, "frames.json")))
    assert sorted(F) == ["clip_a", "clip_b"] and all(F[c]["verdict"] == "pass" and not F[c]["problems"] for c in F), F
    assert F["clip_a"]["n_frames"] == N and F["clip_b"]["prelabels"] is True and F["clip_a"]["prelabels"] is False
    for c in F:
        assert all(len(F[c][k]) == 64 for k in ("export_sha256", "frames_zip_sha256", "frames_unpacked_sha256"))
        assert len(os.listdir(os.path.join(CLIPS, c, O.UNPACKED))) == N
    O.manifest(OUT, CLIPS)                       # unpacked frames that match are kept, not rewritten
    assert json.load(open(os.path.join(OUT, "frames.json"))) == F


@test
def manifest_records_problems():
    clips, out = os.path.join(TMP, "bad_clips"), os.path.join(TMP, "bad_out")
    make_clip(clips, "step", filt="step=3")
    make_clip(clips, "count", n_images=N - 1)
    make_clip(clips, "size", info=dict(width=1280))
    make_clip(clips, "flag", info=dict(prelabels=None))
    make_clip(clips, "label", label="Two-wheeler")
    os.makedirs(os.path.join(clips, "missing"))
    open(os.path.join(make_clip(clips, "json"), "clip.json"), "w").write("{not json")
    open(os.path.join(make_clip(clips, "list"), "clip.json"), "w").write("[1, 2]")
    open(os.path.join(make_clip(clips, "nozip"), "frames.zip"), "w").write("not a zip")
    open(os.path.join(make_clip(clips, "export"), "export_cvat.zip"), "w").write("<annotations>")
    O.manifest(out, clips)
    F = json.load(open(os.path.join(out, "frames.json")))
    want = {"step": "frame filter 'step=3'", "count": "frame counts differ", "size": "image sizes differ",
            "flag": '"prelabels"', "label": "labels not in the guide's list", "missing": "missing",
            "json": "not valid JSON", "list": "one JSON object", "nozip": "not a zip",
            "export": "cannot read export_cvat.zip"}
    for c, w in want.items():
        assert F[c]["verdict"] == "fail" and any(w in p for p in F[c]["problems"]), (c, F[c]["problems"])
        assert not os.path.exists(os.path.join(clips, c, O.UNPACKED)), c


@test
def manifest_refused_after_detection():
    out = os.path.join(TMP, "started")
    os.makedirs(os.path.join(out, "dets"))
    raises(SystemExit, O.manifest, out, CLIPS)


@test
def loader_maps_frame_f_to_image_f():
    q = O.load_clip(OUT, CLIPS, "clip_a")
    assert q.n_frames == N and q.class_names[3] == "two-wheeler" and len(q.ignore) == N
    g = q.gt_all[q.gt_all.id == 1].set_index("frame")
    for f in (1, 13, N):
        p = q.frame_path(f)
        assert p.endswith(os.path.join(O.UNPACKED, f"{f:06d}.jpg")) and os.path.exists(p)
        assert abs(np.asarray(Image.open(p).convert("L")).mean() - 3 * f) < 2        # the image numbered f
        assert g.loc[f, "x"] == 100 + 40 * (f - 1)                                  # CVAT frame f - 1
    assert g[g.scene_hidden].index.tolist() == [11, 12]                              # CVAT frames 10-11


@test
def loader_refuses_changed_files():
    clips, out = os.path.join(TMP, "change_clips"), os.path.join(TMP, "change_out")
    d = make_clip(clips, "c")
    O.manifest(out, clips)
    p = os.path.join(d, O.UNPACKED, "000005.jpg")
    keep = open(p, "rb").read()
    open(p, "ab").write(b"x")
    raises(RuntimeError, O.load_clip, out, clips, "c")
    open(p, "wb").write(keep)
    O.load_clip(out, clips, "c")
    write_xml(scenario(700), os.path.join(d, "c_cvat.zip"))
    raises(RuntimeError, O.load_clip, out, clips, "c")


@test
def own_section_changes_only_videos_and_classes():
    before = copy.deepcopy(S)
    So = O.own_section(S, OUT)
    assert S == before, "the original section must not change"
    assert So["videos"] == ["clip_a", "clip_b"] and So["datasets"]["fasttracker"] == S["datasets"]["own"]
    a, b = copy.deepcopy(So), copy.deepcopy(S)
    for x in (a, b):
        x.pop("videos"); x["datasets"].pop("fasttracker")
    assert a == b


@test
def hooks_point_the_stamped_runner_at_our_clips():
    keep = O.R.load_video
    with O.hooked(OUT, CLIPS):
        q = O.R.load_video(None, "clip_b", None)
        assert q.name == "clip_b" and q.n_frames == N
    assert O.R.load_video is keep
    assert O.R.usable_videos(O.own_section(S, OUT), OUT) == (["clip_a", "clip_b"], [])


class _T:
    def __init__(self, a):
        self.a = np.asarray(a, float)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class FakeYOLO:
    """Stands in for ultralytics.YOLO: one box per image, and a record of what it was asked."""
    calls = []

    def __init__(self, path):
        self.names = {0: "Two-wheeler", 1: "bicycle"}

    def predict(self, paths, **kw):
        FakeYOLO.calls.append((list(paths), kw))
        box = types.SimpleNamespace(xyxy=_T([[10, 10, 50, 70]]), conf=_T([0.9]), cls=_T([0]))
        return [types.SimpleNamespace(boxes=box) for _ in paths]


@test
def stamped_detect_runs_on_our_clips():
    out = os.path.join(TMP, "detect_out")
    os.makedirs(out)
    json.dump(json.load(open(os.path.join(OUT, "frames.json"))), open(os.path.join(out, "frames.json"), "w"))
    json.dump(dict(device="cpu", k=1, clips=["clip_a"]), open(os.path.join(out, "timing.json"), "w"))
    raises(SystemExit, O.detect, S, CFG, out, CLIPS, 640)    # the timing stage counted other clips
    json.dump(dict(device="cpu", k=1, clips=["clip_a", "clip_b"]), open(os.path.join(out, "timing.json"), "w"))
    keep_w, keep_u = O.R.weights, sys.modules.get("ultralytics")
    O.R.weights = lambda det: "fake.pt"
    sys.modules["ultralytics"] = types.SimpleNamespace(YOLO=FakeYOLO)
    try:
        FakeYOLO.calls.clear()
        O.detect(S, CFG, out, CLIPS, 640)
    finally:
        O.R.weights = keep_w
        if keep_u is None:
            sys.modules.pop("ultralytics", None)
        else:
            sys.modules["ultralytics"] = keep_u
    seen = [p for paths, kw in FakeYOLO.calls for p in paths]
    want = [os.path.join(CLIPS, c, O.UNPACKED, f"{f:06d}.jpg") for _ in S["detectors"] for c in ("clip_a", "clip_b")
            for f in range(1, N + 1)]
    assert seen == want, (seen[:3], want[:3])
    assert all(kw["device"] == "cpu" and kw["imgsz"] == 640 and kw["conf"] == S["min_conf"] for _, kw in FakeYOLO.calls)
    for name in S["detectors"]:
        for c in ("clip_a", "clip_b"):
            d = pd.read_csv(os.path.join(out, "dets", f"{name}_640", f"{c}.csv.gz"))
            assert d.frame.tolist() == list(range(1, N + 1)) and set(d.cls) == {"Two-wheeler"}


def made_up_detections(out):
    """UVH-26 finds the two-wheeler in every frame; COCO only in odd frames; one UVH-26 false alarm."""
    for c in ("clip_a", "clip_b"):
        g = O.load_clip(OUT, CLIPS, c).gt_all
        tw = g[g.id == 1]
        rows = {"UVH-26": [(f, x, y, w, h, 0.9, "Two-wheeler") for f, x, y, w, h in tw[["frame", "x", "y", "w", "h"]].values]
                + [(1, 1500, 900, 40, 60, 0.3, "Two-wheeler")],
                "COCO": [(f, x, y, w, h, 0.8, "motorcycle") for f, x, y, w, h in tw[["frame", "x", "y", "w", "h"]].values
                         if int(f) % 2 == 1]}
        for name, r in rows.items():
            p = os.path.join(out, "dets", f"{name}_640", f"{c}.csv.gz")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            pd.DataFrame(r, columns=["frame", "x", "y", "w", "h", "conf", "cls"]).to_csv(p, index=False)


@test
def stamped_analysis_and_exploratory_checks_end_to_end():
    out = os.path.join(TMP, "analyse_out")
    os.makedirs(out)
    json.dump(json.load(open(os.path.join(OUT, "frames.json"))), open(os.path.join(out, "frames.json"), "w"))
    json.dump(dict(device="cpu", k=1), open(os.path.join(out, "timing.json"), "w"))
    made_up_detections(out)
    P = copy.deepcopy(S)
    P.update(min_boxes_per_video=3, min_cell_boxes=3, min_cell_videos=1, n_boot=200)   # tiny clips
    O.analyse(P, CFG, out, CLIPS)
    res = json.load(open(os.path.join(out, "results.json")))
    B = pd.read_csv(os.path.join(out, "boxes_640.csv.gz"), dtype={"video": str})
    m = B[(B.near == "near") & B.vis.isin(["visible", "partly"])]
    el = [v for v, n in m.groupby("video").size().items() if n >= 3]
    m = m[m.video.isin(el)]
    p = res["primary"]
    assert set(B.video) == {"clip_a", "clip_b"} and set(B.cls) == {"two-wheeler"} and len(el) >= 1
    assert p["videos"] == len(el) and p["boxes"] == len(m) and p["recall_a"] == 1.0, p
    assert abs(p["recall_b"] - (m.frame % 2 == 1).mean()) < 1e-9, p
    assert res["precision"]["COCO"] == 1.0 and res["precision"]["UVH-26"] < 1.0
    E = json.load(open(os.path.join(out, "results_exploratory.json")))
    t = B.merge(O.load_clip(OUT, CLIPS, "clip_a").gt_all[["frame", "id", "scene_hidden"]].assign(video="clip_a"),
                on=["video", "frame", "id"], how="left").scene_hidden.fillna(False).astype(bool)
    assert E["ticked_boxes"]["all"] == int(t.sum()) == 2, E["ticked_boxes"]
    nt = int((t & (B.near == "near") & B.vis.isin(["visible", "partly"]) & B.video.isin(el)).sum())
    assert E["primary_without_ticked"]["boxes"] == p["boxes"] - nt, (E["primary_without_ticked"], nt)
    near = B.near == "near"
    assert int((t & near & (B.vis == "visible")).sum()) == 2      # both ticked boxes move from visible to partly
    vis1 = B.vis.where(~(t & (B.vis == "visible")), "partly")
    for band in ("visible", "partly"):                            # per clip; a clip needs 3 boxes in the band
        n = {v: int(((B.video == v) & near & (vis1 == band)).sum()) for v in ("clip_a", "clip_b")}
        got = E["ticked_counted_as_partly"][f"near_{band}"]["per_video"]
        assert {v: r["n_all_frames"] for v, r in got.items()} == {v: k for v, k in n.items() if k >= 3}, (band, got, n)
    assert E["primary_prelabels_true"]["clips"] == ["clip_b"] and E["primary_prelabels_false"]["clips"] == ["clip_a"]


@test
def timing_uses_the_stamped_rule():
    import torch, ultralytics
    ft, out = os.path.join(TMP, "ft"), os.path.join(TMP, "timing_out")
    os.makedirs(ft); os.makedirs(out)
    json.dump(json.load(open(os.path.join(OUT, "frames.json"))), open(os.path.join(out, "frames.json"), "w"))
    now = dict(torch=torch.__version__, ultralytics=ultralytics.__version__, python=platform.python_version(),
               machine=platform.platform())

    def ft_timing(sec, **over):
        json.dump(dict(device="mps", mps_matches_cpu={"COCO": True}, seconds_per_frame=sec, **{**now, **over}),
                  open(os.path.join(ft, "timing.json"), "w"))

    ft_timing({"COCO@640": 0.1, "UVH-26@640": 0.2})
    O.timing(S, CFG, out, None, ft_out=ft)
    T = json.load(open(os.path.join(out, "timing.json")))
    assert T["k"] == 1 and T["study_frames"] == 2 * N and T["device"] == "mps" and T["clips"] == ["clip_a", "clip_b"]
    ft_timing({"a": 1000.0, "b": 1000.0})       # 60 frames x 2000 s = 33.3 h: k = ceil(33.3 / 12) = 3
    O.timing(S, CFG, out, None, ft_out=ft)
    assert json.load(open(os.path.join(out, "timing.json")))["k"] == 3
    ft_timing({"a": 0.1}, torch="0.0")          # other software: the stamped timing stage runs again
    keep, called = O.R.timing, []

    def fake_timing(S_, cfg, root, dst):
        called.append(dst)
        os.makedirs(dst, exist_ok=True)
        json.dump(dict(device="cpu", mps_matches_cpu={}, seconds_per_frame={"x": 0.5}), open(os.path.join(dst, "timing.json"), "w"))
    O.R.timing = fake_timing
    try:
        O.timing(S, CFG, out, "ft_root", ft_out=ft)
    finally:
        O.R.timing = keep
    T = json.load(open(os.path.join(out, "timing.json")))
    assert called == [os.path.join(out, "device_check")] and T["device"] == "cpu" and "fresh" in T["timing_from"]


@test
def stamp_keeps_every_fasttracker_entry():
    h = O.own_hashes(S)
    ft = O._read_stamp(os.path.join(O.FT_OUT, "prereg_hashes.txt"))
    assert len(ft) == 18 and all(h[p] == v for p, v in ft.items())
    assert set(h) - set(ft) == set(O.OWN_STAMPED) | {f"p23/cvat.py#{f.__name__}" for f in O.OWN_FUNCS} | {
        "p23/cvat.py#LABELS", "p23/cvat.py#ATTRIBUTE", "p23/core.py#GT_COLS"}
    out = os.path.join(TMP, "stamp_out")
    O.stamp(S, out)
    O.check_stamps(S, out)
    raises(SystemExit, O.stamp, S, out)          # written once
    p = os.path.join(out, "prereg_hashes.txt")
    lines = open(p).read().splitlines()
    open(p, "w").write("\n".join(["0" * 64 + lines[-1][64:]] + lines[:-1]) + "\n")
    raises(SystemExit, O.check_stamps, S, out)


if __name__ == "__main__":
    w = max(len(n) for n, _ in results)
    for n, r in results:
        print(f"{n:<{w}}  {r}")
    bad = [n for n, r in results if r != "PASS"]
    print("ALL PASS" if not bad else f"{len(bad)} FAILED")
    sys.exit(1 if bad else 0)
