"""
tools/test_picstudy.py - tests of the picture test (p23/picstudy.py, tools/picstudy_run.py), on made-up boxes.
No picture, no detector and no internet connection is used.

    python tools/test_picstudy.py
"""
import os, sys, json, shutil, hashlib, pathlib, tempfile, urllib.error, urllib.request
import numpy as np
import pandas as pd
import yaml

sys.modules["huggingface_hub"] = None
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import picstudy_run as RUN                                   # noqa: E402
from p23 import core as C, detstudy as DS, picstudy as PS    # noqa: E402
from p23.util import load_config                             # noqa: E402

S = {**load_config(os.path.join(ROOT, "configs", "default.yaml"))["detection_study"], "n_boot": 1000}
with open(os.path.join(ROOT, "configs", "pictures.yaml"), encoding="utf-8") as f_:
    P = yaml.safe_load(f_)
CL = P["classes"]
DET = {"A": dict(tw=["bicycle", "motorcycle"], person=["person"]), "B": dict(tw=["Two-wheeler"], person=[])}
TMP = tempfile.mkdtemp(prefix="p23_pictures_test_")
results = []


def test(fn):
    try:
        fn(); results.append((fn.__name__, "PASS"))
    except BaseException as e:
        results.append((fn.__name__, f"FAIL {e!r}"[:600]))
    return fn


def fails(fn, *a, kind=(ValueError, SystemExit)):
    try:
        fn(*a)
    except kind as e:
        return str(e)
    raise AssertionError("no error was raised")


def dets(rows):
    return pd.DataFrame(rows, columns=["frame", "x", "y", "w", "h", "conf", "cls"])


def scene(rng, n=60):
    """Pictures with one bus, a car, an auto-rickshaw and two-wheelers of about one size, placed without overlap."""
    out = {}
    for k in range(n):
        b = [("Bus", 100, 300, 300, 400), ("Sedan", 900, 550, 150, 120), ("Three-wheeler", 1300, 560, 100, 110)]
        b += [("Two-wheeler", x, 640 + 10 * rng.random(), 50 + 5 * rng.random(), 90 + 9 * rng.random()) for x in (420, 1060, 1600, 1750)]
        out[f"{k + 1}.png"] = b
    return out


def as_dets(boxes, cls="Two-wheeler", keep=lambda f, i: True):
    return dets([(f, *b[1:], 0.9, cls) for f, n in enumerate(boxes, 1) for i, b in enumerate(boxes[n]) if b[0] in CL["tw"] and keep(f, i)])


@test
def settings_cover_every_class_once_and_the_list_is_clean():
    every = CL["tw"] + CL["big"] + CL["other"]
    assert len(set(every)) == len(every) == 13 and set(P["fit"]["classes"]) <= set(CL["big"] + CL["other"])
    x = pd.read_csv(os.path.join(ROOT, P["pictures"]))
    number = x.picture.str.extract(r"^BMD-45-Val/images_\d{3}/(\d+)\.png$")[0].astype(int)
    assert list(x.frame) == list(range(1, len(x) + 1)) and number.is_unique and x.sha256.is_unique and x.sha256.str.len().eq(64).all()
    assert not set(number) & set(P["looked_at"]) and len(P["looked_at"]) == 12
    assert set(x.group) == set(range(1, x.group.max() + 1))
    for d in P["more_detectors"].values():
        assert set(d) == {"weights", "url", "sha256", "tw", "person"} and len(d["sha256"]) == 64


@test
def beside_is_the_locked_rule_and_front_means_no_bus_can_cover_it():
    rng = np.random.default_rng(1)
    kinds = CL["tw"] + CL["big"] + CL["other"]
    boxes = {f"{k}.png": [(kinds[rng.integers(13)], *rng.uniform(0, 900, 2), *rng.uniform(20, 300, 2)) for _ in range(12)] for k in range(1, 40)}
    q = PS.to_sequence(list(boxes), boxes)
    B, _ = PS.table(q, {"A": dets([])}, {"A": DET["A"]}, S, P)
    assert len(B) and ((B.side == "big") == (B.near == "near")).all() and not B[B.side != "big"].front.any()
    one = lambda *b: list(PS.beside(PS.to_sequence(["1.png"], {"1.png": list(b)}), CL["tw"], CL["big"], 1.0).values())[0]
    tw = ("Two-wheeler", 100, 100, 50, 100)
    assert one(tw, ("Bus", 160, 0, 200, 190)) == (True, True) and one(tw, ("Bus", 160, 0, 200, 210)) == (True, False)
    assert one(tw, ("Bus", 160, 0, 200, 190), ("Truck", 0, 0, 60, 230)) == (True, False)          # one of two could cover it
    assert one(tw, ("Bus", 160, 0, 200, 190), ("Truck", 600, 0, 60, 230)) == (True, True)         # the other one is out of reach
    assert one(tw, ("Bus", 251, 0, 200, 200)) == (False, False) and one(tw, ("Bus", 250, 0, 200, 200)) == (True, True)
    assert one(tw, ("Sedan", 160, 0, 200, 190)) == (False, False)


@test
def the_same_scene_is_found_as_by_trying_every_picture():
    rng = np.random.default_rng(2)
    boxes = {f"{k}.png": [("Sedan", *rng.uniform(0, 400, 2), *rng.uniform(40, 160, 2)) for _ in range(6)] for k in range(200)}
    for k in range(40):                                                         # near copies of some pictures
        boxes[f"{200 + k}.png"] = [(c, x + rng.uniform(-9, 9), y + rng.uniform(-9, 9), w, h) for c, x, y, w, h in boxes[f"{k}.png"][:rng.integers(2, 7)]]
    own, L, some = PS.Layouts(boxes), P["layout"], 0
    for n, b in boxes.items():
        want = sorted(m for m, o in boxes.items() if len(b) >= L["least"] and np.sum(
            C.iou_matrix(PS._xyxy(b), PS._xyxy(o)).max(1) >= L["iou"]) >= L["share"] * len(b))
        assert own.like(b, **L) == want, n
        some += len(want) > 1
    assert some >= 20 and own.like([], **L) == []


@test
def only_new_pictures_with_a_two_wheeler_beside_a_bus_or_truck_are_chosen():
    rng = np.random.default_rng(3)
    far = lambda: [("Sedan", *rng.uniform(0, 1500, 2), 90, 80) for _ in range(5)]
    hit = [("Two-wheeler", 100, 100, 50, 100), ("Bus", 160, 0, 200, 190)]
    hidden = [("Two-wheeler", 100, 100, 50, 100), ("Bus", 90, 90, 200, 190)]
    same = far()
    val = {"9.png": far() + hit, "10.png": far() + hit, "2.png": far() + hit, "3.png": far(), "4.png": far() + hidden, "5.png": same + hit,
           "6.png": far() + hit, "11.png": None, f"{P['looked_at'][0]}.png": far() + hit}
    val["11.png"] = [(c, x + 1, y, w, h) for c, x, y, w, h in val["9.png"]]
    seen = {"2.png": far(), "77.png": [(c, x + 1, y, w, h) for c, x, y, w, h in same]}
    names, groups, n = PS.choose(val, seen, S, P)
    assert names == ["6.png", "9.png", "10.png", "11.png"] and groups == [1, 2, 3, 2], (names, groups)
    assert list(n.values()) == [9, 8, 6, 5, 4, 3], n


@test
def partners_have_the_same_size_in_the_same_picture():
    r = lambda f, side, h, w, occ=0.0, front=False: dict(frame=f, id=0, side=side, h=h, w=w, occ=occ, front=front)
    B = pd.DataFrame([r(1, "big", 100, 50, front=True), r(1, "clear", 135, 50), r(1, "clear", 136, 50), r(1, "other", 100, 50 / 1.35),
                      r(1, "other", 100, 50 / 1.36), r(1, "clear", 100, 50, occ=0.25), r(1, "big", 100, 50), r(2, "clear", 100, 50), r(3, "big", 100, 50, occ=0.3)])
    got = lambda *a: [(i, list(j)) for i, j in PS.partners(B, *a)]
    assert got("big", ["other", "clear"], 1.35, 0.25) == [(0, [1, 3]), (6, [1, 3])]
    assert got("big", ["other"], 1.35, 0.25, True) == [(0, [3])] and got("big", ["other"], 1.35, 0.25, False) == [(6, [3])]
    assert got("other", ["clear"], 2.0, 0.9) == [(3, [1, 2, 5]), (4, [1, 2, 5])] and got("other", ["clear"], 1.0, 0.9) == []


@test
def a_perfect_detector_has_no_gap_and_a_blind_one_beside_the_bus_has_all_of_it():
    boxes = scene(np.random.default_rng(4))
    q, g = PS.to_sequence(list(boxes), boxes), np.arange(1, len(boxes) + 1)
    d = {"A": as_dets(boxes, "motorcycle"), "B": as_dets(boxes, keep=lambda f, i: i != 3)}
    B, D = PS.table(q, d, DET, S, P)
    pairs = PS.partners(B, "big", ["other", "clear"], P["size_ratio"], 0.25)
    assert len(pairs) == 60 and all(len(j) == 3 for _, j in pairs) and set(B.side) == {"big", "other", "clear"}
    r = PS.compare(B, pairs, g, ["A", "B"], S["conf"], S, P, P["level"])
    assert (r["A"]["gap"], r["A"]["share"], r["A"]["verdict"]) == (0, 1, "no large difference")
    assert (r["B"]["gap"], r["B"]["found"], r["B"]["verdict"]) == (1, 0, "missed more often")
    assert r["difference"]["gap"] == -1 and r["difference"]["share"] == 1 and r["difference"]["verdict"] == "smaller gap"
    assert PS.compare(B, pairs, g, ["B", "A"], S["conf"], S, P)["difference"]["verdict"] == "larger gap"
    f = PS.found(B, (B.side == "big").to_numpy(), g, ["A", "B"], S["conf"], S, P)
    assert (f["A"], f["B"], f["difference"]["value"], f["difference"]["verdict"]) == (1, 0, 1, "more")
    assert DS.precision(D["A"], 0.25) == 1 and PS.compare(B, [], g, ["A", "B"], 0.25, S, P)["A"]["verdict"] == "not clear"


@test
def planted_rates_come_back_and_the_order_of_the_pictures_does_not_matter():
    rng = np.random.default_rng(5)
    boxes = scene(rng, 1500)
    miss = {(f, i): rng.random() < (0.5 if i == 3 else 0.2) for f in range(1, 1501) for i in range(3, 7)}
    out = []
    for order in (np.arange(1500), rng.permutation(1500)):
        names = [list(boxes)[k] for k in order]
        d = {"A": as_dets({n: boxes[n] for n in names}, "motorcycle", keep=lambda f, i: not miss[int(names[f - 1][:-4]), i])}
        B, _ = PS.table(PS.to_sequence(names, boxes), d, {"A": DET["A"]}, S, P)
        pairs = PS.partners(B, "big", ["other", "clear"], P["size_ratio"], 0.25)
        out.append(PS.compare(B, pairs, order // 3 + 1, ["A"], 0.25, S, P)["A"])
    a, b = out
    assert abs(a["found"] - 0.5) < 0.04 and abs(a["partners_found"] - 0.8) < 0.03 and a["verdict"] == "missed more often", a
    assert abs(a["gap"] - b["gap"]) < 1e-12 and np.abs(np.subtract(a["gap_interval"], b["gap_interval"])).max() < 0.006
    assert a["gap_interval"][0] < a["gap"] < a["gap_interval"][1] and 0.02 < np.ptp(a["gap_interval"]) < 0.08


@test
def intervals_are_those_of_the_locked_resampling():
    rng = np.random.default_rng(6)
    v, w, cl = rng.random(400), rng.random(400), rng.integers(0, 90, 400)
    x, ci = PS.resample(np.column_stack([v, w, np.ones(400)]), cl, lambda a, b, k: (a - b) / k, S)
    assert np.allclose(ci, C.fast_cluster_boot(v, cl, S["n_boot"], S["seed"], kept_b=w)) and abs(x - (v - w).mean()) < 1e-12
    assert np.isnan(PS.resample(np.zeros((0, 2)), [], lambda a, b: a / b, S)[0])


@test
def every_verdict_can_come_out():
    v = lambda g, lo, hi: PS.verdict(g, [lo, hi], P)
    assert P["guard"] == 1.5 and P["large_gap"] == 0.1
    assert v(0.12, 0.05, 0.19) == "missed more often" and v(0.06, 0.03, 0.09) == "missed slightly more often"
    assert v(-0.06, -0.09, -0.03) == "missed less often" and v(0.01, -0.03, 0.05) == "no large difference"
    assert v(0.12, 0.03, 0.21) == "not clear" and v(0.06, 0.01, 0.11) == "not clear" and v(float("nan"), *[float("nan")] * 2) == "not clear"
    c = lambda g, s: PS.change(g, [g - 0.02, g + 0.02], s, [s - 0.02, s + 0.02], P)
    assert c(-0.1, 0.1) == "smaller gap" and c(0.1, -0.1) == "larger gap" and c(-0.1, -0.1) == c(-0.1, 0.0) == c(0.0, 0.1) == "not clear"


@test
def lenient_matching_accepts_the_vehicle_without_its_rider_and_nothing_else():
    boxes = {"1.png": [("Two-wheeler", 100, 100, 60, 120)]}                     # with rider
    q = PS.to_sequence(["1.png"], boxes)
    hit = lambda *b: PS.table(q, {"A": dets([(1, *b, 0.9, "motorcycle")])}, {"A": DET["A"]}, S, P)[0].hit_A.notna().iloc[0]
    bare, low, beside, big = (105, 170, 50, 50), (105, 190, 50, 30), (140, 160, 50, 60), (80, 80, 200, 200)
    assert not any(hit(*b) for b in (bare, low, beside, big))
    with PS.lenient(P, S["match_iou"]):
        assert [hit(*b) for b in (bare, low, beside, big)] == [True, False, False, False]
        assert PS.table(q, {"A": dets([])}, {"A": DET["A"]}, S, P)[0].hit_A.isna().all()
    assert not hit(*bare)
    strict = DS.pair_score
    fails(lambda: PS.lenient(P, 0.5).__enter__() or 1 / 0, kind=ZeroDivisionError)
    DS.pair_score = strict
    try:
        with PS.lenient(P, 0.5):
            raise KeyError
    except KeyError:
        pass
    assert DS.pair_score is strict


@test
def labels_of_other_pictures_do_not_fit():
    boxes = scene(np.random.default_rng(7))
    q = PS.to_sequence(list(boxes), boxes)
    d = dets([(f, *b[1:], 0.9, {"Bus": "bus", "Sedan": "car"}[b[0]]) for f, n in enumerate(boxes, 1) for b in boxes[n] if b[0] in ("Bus", "Sedan")])
    assert PS.labels_fit(q, d, S, P) == dict(boxes=120, found=1.0)
    assert PS.labels_fit(q, d.assign(x=d.x + 400), S, P)["found"] == 0 and PS.labels_fit(q, d.assign(conf=0.2), S, P)["found"] == 0


@test
def a_wrong_file_is_never_kept():
    src, dst = os.path.join(TMP, "src.bin"), os.path.join(TMP, "a", "dst.bin")
    with open(src, "wb") as f:
        f.write(b"picture")
    url, sha = pathlib.Path(src).as_uri(), hashlib.sha256(b"picture").hexdigest()
    assert "not the file" in fails(RUN.get, url, dst, "0" * 64) and os.listdir(os.path.dirname(dst)) == []
    assert RUN.get(url, dst, sha) is True and RUN.get("file:///nowhere", dst, sha) is False
    with open(dst, "wb") as f:
        f.write(b"half")
    assert RUN.get(url, dst, sha) is True and open(dst, "rb").read() == b"picture"


@test
def a_lost_connection_is_tried_again_but_a_missing_page_is_not():
    class Answer:
        def __init__(self, data, want):
            self.data, self.headers = [data, b""], {"Content-Length": str(want)}
        __enter__ = lambda self: self
        __exit__ = lambda self, *a: None
        read = lambda self, n=None: self.data.pop(0)
    todo, naps, dst = [urllib.error.URLError("no name"), Answer(b"pic", 7), Answer(b"picture", 7)], [], os.path.join(TMP, "again.bin")

    def fake(request, timeout):
        x = todo.pop(0)
        if isinstance(x, Exception):
            raise x
        return x
    keep = urllib.request.urlopen, RUN.time.sleep
    urllib.request.urlopen, RUN.time.sleep = fake, naps.append
    try:
        assert RUN.get("https://example.invalid/x", dst, hashlib.sha256(b"picture").hexdigest()) is True and naps == [5, 20]
        todo[:] = [urllib.error.HTTPError("u", 404, "gone", None, None)]
        fails(RUN.ask, "https://example.invalid/x", kind=urllib.error.HTTPError)
        todo[:] = [Answer(b"pic", 7) for _ in range(4)]
        assert "only 3 of 7 bytes" in fails(lambda: RUN.ask("https://example.invalid/x", to=dst + "2"), kind=ConnectionError) and len(naps) == 5
    finally:
        urllib.request.urlopen, RUN.time.sleep = keep


@test
def the_whole_analysis_runs_once_and_reports_every_comparison():
    boxes = scene(np.random.default_rng(8), 80)
    out, path = os.path.join(TMP, "out"), os.path.join(TMP, "labels.json")
    cls = sorted({b[0] for v in boxes.values() for b in v})
    with open(path, "w") as f:
        json.dump(dict(categories=[dict(id=i, name=c) for i, c in enumerate(cls)], images=[dict(id=k, file_name=f"images_000/{n}") for k, n in enumerate(boxes)],
                       annotations=[dict(image_id=k, category_id=cls.index(b[0]), bbox=list(b[1:])) for k, n in enumerate(boxes) for b in boxes[n]]), f)
    lst = pd.DataFrame(dict(frame=range(1, 81), picture=[f"BMD-45-Val/images_000/{n}" for n in boxes], group=range(1, 81)))
    os.makedirs(os.path.join(out, "dets"))
    big = dets([(f, *b[1:], 0.9, {"Bus": "bus", "Sedan": "car"}[b[0]]) for f, n in enumerate(boxes, 1) for b in boxes[n] if b[0] in ("Bus", "Sedan")])
    for name, det, sizes in RUN.detectors(S, P):
        for size in sizes:
            miss = (lambda f, i: i != 3 or f % 2) if name != "UVH-26" else (lambda f, i: True)
            pd.concat([big, as_dets(boxes, det["tw"][-1] if name != "UVH-26" else "Two-wheeler", miss)]).to_csv(RUN.cache(out, name, size), index=False)
    keep, RUN.labels = RUN.labels, lambda spec: PS.read_labels(path)
    try:
        RUN.analyse(S, P, lst, out, show=False)
        assert "run once" in fails(RUN.analyse, S, P, lst, out, False)
    finally:
        RUN.labels = keep
    with open(os.path.join(out, "results.json")) as f:
        R = json.load(f)
    for size in ("640", "1280"):
        c = R["sizes"][size]["compare"]
        assert len(c) == 9 and c["main"]["COCO"]["gap"] == 0.5 and c["main"]["COCO"]["level"] == 97.5 and c["main"]["UVH-26"]["gap"] == 0
        assert c["main"]["difference"]["verdict"] == "smaller gap" and c["main"]["difference"]["of"] == "UVH-26 minus COCO"
        assert R["sizes"][size]["found"]["beside a bus or truck"]["difference"]["value"] == 0.5
    assert {n: r[n]["gap"] for n, r in R["other_detectors"].items()} == {"YOLO26-X": 0.5, "RT-DETR-X": 0.5}
    text = RUN.report(R)
    assert text.count("missed more often") >= 10 and "nan" not in text.split("main")[1].split("\n")[0]


@test
def the_stamp_covers_the_rules_the_list_the_code_and_the_first_study():
    now = RUN.current_hashes(load_config(os.path.join(ROOT, "configs", "default.yaml"))["detection_study"])
    for p in (*RUN.STAMPED, "p23/detstudy.py", "tools/detstudy_run.py", "p23/core.py#add_occlusion", "configs/default.yaml#detection_study"):
        assert len(now[p]) == 64, p
    assert P["pictures"] in RUN.STAMPED and "no stamp" in fails(RUN.check_stamp, S, TMP)
    keep, RUN.current_hashes = RUN.current_hashes, lambda S: {"a file": "1" * 64}
    try:
        RUN.stamp(S, TMP); RUN.check_stamp(S, TMP)
        assert "never replaced" in fails(RUN.stamp, S, TMP)
        RUN.current_hashes = lambda S: {"a file": "2" * 64}
        assert "a file" in fails(RUN.check_stamp, S, TMP)
    finally:
        RUN.current_hashes = keep


@test
def a_rehearsal_cannot_use_a_picture_of_the_test():
    p = os.path.join(TMP, "list.csv")
    pd.read_csv(os.path.join(ROOT, P["pictures"])).head(1).to_csv(p, index=False)
    argv, sys.argv = sys.argv, ["picstudy_run.py", "detect", "--list", p, "--out", TMP]
    try:
        assert "must not use pictures of the test" in fails(RUN.main)
    finally:
        sys.argv = argv


if __name__ == "__main__":
    for n, s in results:
        print(f"{s[:4]}  {n}" + ("" if s == "PASS" else f"\n      {s}"))
    ok = all(s == "PASS" for _, s in results)
    shutil.rmtree(TMP, ignore_errors=True)
    print("ALL PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)
