"""
tools/test_boxmot.py - tests of tools/boxmot_run.py and tools/boxmot_job.py on made-up boxes and pictures.

    python tools/test_boxmot.py BOXMOT_PYTHON [test names]

BOXMOT_PYTHON is the Python of BoxMOT's own environment (docs/v2_boxmot_pin.md, Section 1). The tests run in our
environment and start the real runner, so they cover the whole hand-over. They need the pinned ReID weights. They
do not depend on each other, and four run at a time.
"""
import os, sys, json, time, shutil, zipfile, tempfile, subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2

sys.modules["huggingface_hub"] = None
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import boxmot_job as BJ                         # noqa: E402
import track_own as T                           # noqa: E402
import test_track_own as TT                     # noqa: E402  (its made-up clip; importing it also runs its tests)

TMP = tempfile.mkdtemp(prefix="p23_boxmot_test_")
W, H = 640, 360
PY = None
results = []


def test(fn):
    results.append((fn.__name__, fn))
    return fn


def refuses(fn):
    try:
        fn()
    except (BJ.HandoverError, SystemExit) as e:
        return str(e)
    raise AssertionError("did not refuse")


# ----------------------------------------------------------------------------
# made-up pictures and boxes
# ----------------------------------------------------------------------------
def picture(rng, boxes, shift=0):
    """A fixed background, moved to the right by `shift` pixels, with a differently coloured and freshly textured patch
    in every box: a parked box looks new each frame. (With a background that changed too, Deep OC-SORT's camera-motion
    step saw the camera jump and lost its tracks.)"""
    img = np.roll(cv2.resize(np.random.default_rng(99).integers(60, 160, (H // 8, W // 8, 3), np.uint8), (W, H)), shift, axis=1)
    for k, (x1, y1, x2, y2) in enumerate(boxes):
        x1, y1, x2, y2 = (int(round(v)) for v in (max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)))
        if x2 > x1 and y2 > y1:
            tone = np.array([(40 * k + 30) % 255, (90 * k + 60) % 255, (150 * k + 90) % 255])
            img[y1:y2, x1:x2] = np.clip(rng.integers(-60, 60, (y2 - y1, x2 - x1, 3)) + tone, 0, 255)
    return img


def make_zip(path, pictures):
    with zipfile.ZipFile(path, "w") as z:
        for f, img in enumerate(pictures, 1):
            z.writestr(f"{f:06d}.jpg", cv2.imencode(".jpg", img)[1].tobytes())
    return path


def street(n=40):
    """A car, a parked van, a walker that is hidden on frames 15-20, and a bus that is wide for its height. Everything
    stands still from frame 24 on, while the pictures keep changing: features kept from an earlier frame would show."""
    d = {}
    for f in range(1, n + 1):
        g = min(f, 24)
        b = [[20 + 9 * g, 200, 110 + 9 * g, 250, 0.9], [450, 60, 540, 130, 0.8], [30, 20 + g, 190, 80 + g, 0.95]]
        if not 15 <= f <= 20:
            b.append([300 - 3 * g, 150, 330 - 3 * g, 230, 0.85])
        d[f] = np.array(b, float)
    return d


def street_job(tag, runs, dets=None, reid=BJ.REID, **kw):
    dets = dets or street()
    n = kw.pop("n", max(dets))
    rng = np.random.default_rng(0)
    z = make_zip(os.path.join(TMP, f"{tag}.zip"), [picture(rng, dets.get(f, np.empty((0, 5)))[:, :4]) for f in range(1, n + 1)])
    return BJ.write_job(os.path.join(TMP, tag), "street", {"boxes": dets}, runs, n, W, H, BJ.zip_frames(z, n), reid, **kw)


def rows_of(table, life=10, inp="boxes"):
    return [dict(name=k, input=inp, tracker=v["tracker"], life=life, options=v["options"]) for k, v in table.items()]


# ----------------------------------------------------------------------------
# the hand-over, without BoxMOT
# ----------------------------------------------------------------------------
@test
def a_job_folder_follows_its_contents():
    d, runs = {1: np.array([[1, 2, 30, 40, 0.5]])}, rows_of({"a": BJ.TRACKERS["OC-SORT (BoxMOT)"]})
    root = os.path.join(TMP, "names")
    one = BJ.write_job(root, "c", {"i": d}, runs, 3, W, H)
    assert BJ.write_job(root, "c", {"i": {1: d[1].copy()}}, runs, 3, W, H) == one
    assert BJ.write_job(root, "c", {"i": {1: d[1] + [0, 0, 0, 1e-9, 0]}}, runs, 3, W, H) != one
    assert BJ.write_job(root, "c", {"i": d}, [runs[0] | {"life": 11}], 3, W, H) != one
    fr = {"zip": "/a/frames.zip", "names": [], "sha256": "x"}
    moved = BJ.write_job(root, "c", {"i": d}, runs, 3, W, H, fr)
    assert moved == BJ.write_job(root, "c", {"i": d}, runs, 3, W, H, fr | {"zip": "/b/frames.zip"}) != one
    a = np.load(os.path.join(one, "inputs", "i.npy"))
    assert a.tolist() == [[1, 1, 2, 30, 40, 0.5]], a


@test
def tracks_are_read_back_only_if_every_hash_fits():
    folder = BJ.write_job(os.path.join(TMP, "read"), "c", {"i": {1: np.array([[1, 2, 30, 40, 0.5]])}}, rows_of({"a": BJ.TRACKERS["StrongSORT"]}), 3, W, H)
    assert "not finished" in refuses(lambda: BJ.read(folder))
    os.makedirs(os.path.join(folder, "tracks")); p = os.path.join(folder, "tracks", "a.txt")
    open(p, "w").write("1,1,1,2,29,38,0.5\n")
    job = BJ._sha(open(os.path.join(folder, "job.json"), "rb").read())
    done = lambda **k: json.dump(dict(job_sha256=job, runs={"a": {"sha256": BJ._sha(open(p, "rb").read())}}) | k, open(os.path.join(folder, "done.json"), "w"))
    done()
    assert BJ.read(folder)[0]["a"].tolist() == [[1, 1, 1, 2, 29, 38, 0.5]]
    open(p, "a").write("2,1,1,2,29,38,0.5\n")
    assert "changed after the run" in refuses(lambda: BJ.read(folder))
    done(job_sha256="other")
    assert "another job" in refuses(lambda: BJ.read(folder))


# ----------------------------------------------------------------------------
# the runner
# ----------------------------------------------------------------------------
@test
def a_lifetime_means_what_the_note_says():
    """docs/v2_boxmot_pin.md, Section 4. One box is hidden once (or twice), with a fresh tracker for every case: the ID
    survives a gap of L frames and no more, and no box is drawn meanwhile. BoxMOT's ByteTrack keeps the official one's
    extra frame. ReID is on where the tracker ships with it."""
    table = BJ.TRACKERS | {"ByteTrack (BoxMOT)": dict(tracker="bytetrack", options={})}
    box, other, lead = [100, 60, 160, 180, 0.9], [400, 200, 450, 300, 0.85], 12

    def one_lifetime(L):
        cases, n = {}, 0
        for gaps in ([1], [L - 1], [L], [L + 1], [L + 2], [L, 1], [L + 1, 1]):
            hidden, spells, f = set(), [], 1
            for g in gaps:
                spells.append((f + lead, f + lead + g)); hidden |= set(range(f + lead, f + lead + g)); f += lead + g
            cases[f"L{L} {gaps}"] = (L, gaps, hidden, spells); n = max(n, f + 8)
        inputs = {k: {f: np.array(([] if f in c[2] else [box]) + [other], float) for f in range(1, n + 1)} for k, c in cases.items()}
        runs = [dict(name=f"{t} {k}", input=k, tracker=v["tracker"], life=L, options=v["options"]) for k in cases for t, v in table.items()]
        z = make_zip(os.path.join(TMP, f"gaps{L}.zip"), [picture(np.random.default_rng(L), [box[:4], other[:4]])] * n)
        folder = BJ.write_job(os.path.join(TMP, "gaps"), f"gaps{L}", inputs, runs, n, W, H, BJ.zip_frames(z, n), BJ.REID)
        BJ.run(PY, folder)
        return cases, BJ.read(folder)[0], n

    with ThreadPoolExecutor(2) as pool:
        done = list(pool.map(one_lifetime, (3, 10)))
    for k, (L, gaps, hidden, spells), got, n in [(k, c, got, n) for cases, got, n in done for k, c in cases.items()]:
        for t in table:
            shown = {int(r[0]): int(r[1]) for r in got[f"{t} {k}"] if r[2] < 300}
            assert not hidden & set(shown), (t, k, "a box was drawn while its object was hidden")
            assert all(a - 1 in shown for a, _ in spells), (t, k, "not drawn just before it was hidden", sorted(shown))
            ends = [a for a, _ in spells[1:]] + [n + 1]
            same = [shown[a - 1] == next(shown[i] for i in range(b, e) if i in shown) for (a, b), e in zip(spells, ends)]
            extra = 1 if t.startswith("ByteTrack") else 0
            assert same[0] == (gaps[0] <= L + extra), (t, k, same)
            if len(gaps) == 2 and gaps[0] == L:
                assert same[1], (t, k, "breaks after a gap of L frames")
            if len(gaps) == 2 and extra and gaps[0] == L + 1:
                assert not same[1], (t, k, "ByteTrack no longer breaks after its extra frame: update the note")


@test
def trackers_run_together_as_they_do_alone():
    """All trackers share the frames and one ReID model. Each must give what it gives on its own, fed by a loop that
    shares no code with the runner and lets BoxMOT build the ReID model itself inside the tracker."""
    table = BJ.TRACKERS | {f"{k} 5": BJ.TRACKERS[k] for k in ("StrongSORT", "BoostTrack++")}
    runs = [r | {"life": 5 if r["name"].endswith(" 5") else 10} for r in rows_of(table)]
    folder = street_job("together", runs)
    own = """
import sys, io, json, zipfile
import numpy as np, cv2
from boxmot.trackers import create_tracker
from boxmot.reid.specs import ReIDConfig
a = json.load(open(sys.argv[1])); z = zipfile.ZipFile(a["zip"]); out = {}
img = {f: cv2.imdecode(np.frombuffer(z.read("%06d.jpg" % f), np.uint8), 1) for f in range(1, a["n"] + 1)}
for r in a["runs"]:
    kw = {} if r["tracker"] == "ocsort" else {"reid": ReIDConfig(model=a["reid"], device="cpu")}
    t = create_tracker(r["tracker"], max_age=r["life"], **r["options"], **kw)
    out[r["name"]] = [[f, int(i) + 1, x1, y1, x2 - x1, y2 - y1, s] for f in range(1, a["n"] + 1) for x1, y1, x2, y2, i, s, _, _ in
                      t.update(np.array([b + [0] for b in a["boxes"][str(f)]], np.float32), img[f])]
json.dump(out, open(sys.argv[2], "w"))
"""
    p, given = os.path.join(TMP, "own.json"), os.path.join(TMP, "given.json")
    json.dump(dict(zip=os.path.join(TMP, "together.zip"), n=40, runs=runs, reid=BJ.REID["path"],
                   boxes={f: b.tolist() for f, b in street().items()}), open(given, "w"))
    with ThreadPoolExecutor(1) as pool:                                      # the runner at the same time as the plain loop
        ours = pool.submit(BJ.run, PY, folder)
        q = subprocess.run([PY, "-I", "-c", own, given, p], capture_output=True, text=True)
        ours.result()
    assert q.returncode == 0, q.stderr[-800:]
    got, info = BJ.read(folder)
    assert info["reid_batches"] == 40, info["reid_batches"]                  # once per frame, not once per tracker
    alone = json.load(open(p))
    for r in runs:
        a, b = got[r["name"]], np.array(alone[r["name"]], float).reshape(-1, 7)
        assert len(a) and a.shape == b.shape and np.abs(a - b).max() < 2e-6, (r["name"], a.shape, b.shape)
        assert a[:, 1].min() >= 1 and set(a[:, 0]) <= set(range(1, 41)), r["name"]


@test
def the_shape_rule_only_filters_the_output():
    shipped = {"on": dict(tracker="boosttrack", options={}), "off": BJ.TRACKERS["BoostTrack++"]}
    folder = street_job("shape", rows_of(shipped)); BJ.run(PY, folder); got, info = BJ.read(folder)
    assert info["runs"]["on"]["settings"]["aspect_ratio_thresh"] == BJ.WIDE
    assert np.array_equal(BJ.as_shipped(got["off"]), got["on"])
    wide = got["off"][got["off"][:, 4] > BJ.WIDE * got["off"][:, 5]]
    assert len(wide) >= 60 and not (got["on"][:, 4] > BJ.WIDE * got["on"][:, 5]).any(), len(wide)     # the car and the bus vanish


@test
def odd_frames_and_boxes_do_not_stop_a_run():
    """No boxes on the first frames, in the middle and at the end; boxes over the edge and outside the picture; a box of
    one pixel; a zero-size box, which BoxMOT refuses, so the runner leaves it out and says so."""
    d = street()
    for f in (1, 2, 18, 19, 40):
        d[f] = np.empty((0, 5))
    d[7] = np.r_[d[7], [[-20, -10, 40, 60, 0.9], [600, 300, 700, 420, 0.9], [900, 500, 950, 560, 0.9]]]
    d[8] = np.r_[d[8], [[200, 100, 201, 101, 0.9], [210, 100, 210, 140, 0.9]]]
    folder = street_job("odd", rows_of(BJ.TRACKERS), dets=d, n=42); BJ.run(PY, folder); got, info = BJ.read(folder)
    assert info["zero_size_boxes_left_out"] == {"boxes": 1}, info["zero_size_boxes_left_out"]
    for k, t in got.items():
        assert len(t) > 40 and np.isfinite(t).all() and (t[:, 4:6] > 0).all(), (k, len(t))
        assert not {1, 2, 18, 19, 40, 41, 42} & set(t[:, 0]), k               # nothing is drawn on a frame without boxes
    nothing = BJ.write_job(os.path.join(TMP, "empty"), "c", {"boxes": {}}, rows_of({"a": BJ.TRACKERS["OC-SORT (BoxMOT)"]}), 5, W, H)
    BJ.run(PY, nothing)
    assert BJ.read(nothing)[0]["a"].shape == (0, 7)


@test
def false_camera_motion_is_written_down():
    """On a fixed camera the trackers' camera-motion step should report next to nothing; a picture that moves 4 pixels
    per frame must show up. OC-SORT has no such step."""
    d, runs = street(24), rows_of({k: BJ.TRACKERS[k] for k in ("OC-SORT (BoxMOT)", "Deep OC-SORT", "StrongSORT", "BoostTrack++")})
    got = {}
    for tag, step in (("still", 0), ("moving", 4)):
        rng = np.random.default_rng(3)
        z = make_zip(os.path.join(TMP, f"{tag}.zip"), [picture(rng, d[f][:, :4], step * f) for f in range(1, 25)])
        folder = BJ.write_job(os.path.join(TMP, tag), "c", {"boxes": d}, runs, 24, W, H, BJ.zip_frames(z, 24), BJ.REID)
        BJ.run(PY, folder); got[tag] = {k: v["camera_shift_px"] for k, v in BJ.read(folder)[1]["runs"].items()}
    assert got["still"].pop("OC-SORT (BoxMOT)") is None and got["moving"].pop("OC-SORT (BoxMOT)") is None
    assert all(v["median"] < 0.5 for v in got["still"].values()), got["still"]
    assert all(3 < v["median"] < 5 for v in got["moving"].values()), got["moving"]


@test
def the_runner_changes_only_the_settings_the_job_names():
    folder = street_job("settings", rows_of(BJ.TRACKERS, life=7)); BJ.run(PY, folder); _, info = BJ.read(folder)
    for k, v in BJ.TRACKERS.items():
        ch = info["runs"][k]["changed"]
        assert ch == v["options"] | {"max_age": 7}, (k, ch)
    assert info["versions"]["boxmot"] == "26.0.0" and info["reid_sha256"] == BJ.REID["sha256"]


@test
def the_runner_refuses_wrong_files():
    runs = rows_of({"a": BJ.TRACKERS["StrongSORT"]})
    fake = os.path.join(TMP, "fake", "osnet_x0_25_msmt17.pt"); os.makedirs(os.path.dirname(fake))
    open(fake, "wb").write(b"not the pinned weights")
    folder = street_job("reid", runs, reid={"path": fake, "sha256": BJ.REID["sha256"]})
    assert "not opened" in refuses(lambda: BJ.run(PY, folder))
    folder = street_job("noreid", runs, reid=None)
    assert "needs a ReID model" in refuses(lambda: BJ.run(PY, folder))
    folder = street_job("frames", runs); make_zip(os.path.join(TMP, "frames.zip"), [np.zeros((H, W, 3), np.uint8)] * 40)
    assert "not the ones the job describes" in refuses(lambda: BJ.run(PY, folder))
    folder = street_job("input", runs); np.save(os.path.join(folder, "inputs", "boxes.npy"), np.ones((1, 6)))
    assert "not the file the job describes" in refuses(lambda: BJ.run(PY, folder))
    folder = BJ.write_job(os.path.join(TMP, "blind"), "c", {"boxes": street()}, runs, 40, W, H, None, BJ.REID)
    assert "needs the video frames" in refuses(lambda: BJ.run(PY, folder))


@test
def the_runner_blocks_the_network():
    code = ("import sys, runpy, socket, urllib.request\nrunpy.run_path(sys.argv[1], run_name='runner')\n"
            "for go in (lambda: socket.create_connection(('127.0.0.1', 9), 1), lambda: socket.socket().connect(('127.0.0.1', 9)),\n"
            "           lambda: urllib.request.urlopen('http://127.0.0.1:9/', timeout=1)):\n"
            "    try: go()\n    except RuntimeError as e: assert 'blocked' in str(e); continue\n    raise SystemExit('not blocked')\n"
            "print('blocked')")
    q = subprocess.run([PY, "-I", "-c", code, BJ.RUNNER], capture_output=True, text=True)
    assert q.stdout.strip().endswith("blocked") and q.returncode == 0, (q.stdout, q.stderr[-600:])


@test
def a_clip_is_scored_with_every_tracker():
    """tools/track_own.py --boxmot on the shared made-up clip: the BoxMOT rows stand next to the official ones."""
    clips = TT.clip_dir("boxmot"); cdir, out = os.path.join(clips, "T"), os.path.join(TMP, "scored")
    assert "frames.zip" in refuses(lambda: T.evaluate(clips, None, out, wanted=["oracle"], lifetimes=[1.0], boxmot=PY))
    seq, _, _ = T.load(clips, "T")
    rng = np.random.default_rng(2)
    make_zip(os.path.join(cdir, "frames.zip"), [cv2.resize(picture(rng, []), (seq.width, seq.height)) for _ in range(seq.n_frames)])
    te, E, S, info = T.evaluate(clips, None, out, wanted=["oracle"], lifetimes=[0.5, 1.0], boxmot=PY)
    always = {"SORT", "ByteTrack", "ByteTrack (exact)", "OC-SORT"} | {k for k, v in BJ.TRACKERS.items() if "only" not in v}
    for life, want in ((0.5, always), (1.0, always | set(BJ.TRACKERS) | {BJ.AS_SHIPPED})):
        assert set(E[E.lifetime_s == life].tracker) == want == set(S[S.lifetime_s == life].tracker), life
        assert set(te[te.lifetime == f"{life:g}s"].tracker_name) == want, life
    ran = json.load(open(os.path.join(out, "checks.json")))["boxmot"]["T"]
    assert ran["versions"]["boxmot"] == "26.0.0" and ran["zero_size_boxes_left_out"] == {"oracle": 0}, ran
    assert {k.split("__")[1] for k in ran["camera_shift_px"]} == {"Deep OC-SORT", "StrongSORT", "Hybrid-SORT", "BoostTrack++"}, ran
    again = T.evaluate(clips, None, out, wanted=["oracle"], lifetimes=[0.5, 1.0], boxmot="/no/such/python")[0]
    assert again.equals(te)                                                  # the finished job is reused, not run again


def one(item):
    name, fn = item
    t0 = time.time()
    try:
        fn(); r = "PASS"
    except BaseException as e:
        r = f"FAIL {e!r}"[:900]
    return name, r, time.time() - t0


if __name__ == "__main__":
    if len(sys.argv) < 2 or not os.path.exists(BJ.REID["path"]):
        sys.exit("usage: python tools/test_boxmot.py BOXMOT_PYTHON [test names] (needs the pinned ReID weights too): nothing was tested")
    PY, wanted = sys.argv[1], sys.argv[2:]
    if set(wanted) - {n for n, _ in results}:
        sys.exit(f"no such test: {sorted(set(wanted) - {n for n, _ in results})}")
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(one, [x for x in results if not wanted or x[0] in wanted]))
    shutil.rmtree(TMP, ignore_errors=True)
    w = max(len(n) for n, _, _ in results)
    for n, r, s in results:
        print(f"{n:<{w}}  {r}  ({s:.0f} s)")
    bad = [n for n, r, _ in results if r != "PASS"]
    print(("ALL PASS" if not wanted else "THE CHOSEN TESTS PASS") if not bad else f"{len(bad)} FAILED")
    sys.exit(1 if bad else 0)
