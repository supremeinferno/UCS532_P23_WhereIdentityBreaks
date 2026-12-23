"""
tools/test_track_own.py - tests of tools/track_own.py and tools/own_events.py on the shared made-up clip
(tools/cvat_fixtures.py): 30 frames at 10 fps. Our IDs are CVAT tracks + 1:
  1 two-wheeler, behind bus 2 on our frames 13-20;   3 car, scene_hidden on our frames 6-8;
  4 car leaving at the right edge and coming back;    5 pedestrian behind truck 6, inside ignore region.

    python tools/test_track_own.py
"""
import os, sys, csv, json, tempfile
import numpy as np
import pandas as pd

sys.modules["huggingface_hub"] = None
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import track_own as T                           # noqa: E402
import track_own_pairs as PAIRS                 # noqa: E402
import occluder_sheet as OS                     # noqa: E402
import own_events as OE                         # noqa: E402
from p23 import core as C                       # noqa: E402
from cvat_fixtures import scenario, write_xml   # noqa: E402

TMP = tempfile.mkdtemp(prefix="p23_track_own_test_")
results = []


def test(fn):
    try:
        fn(); results.append((fn.__name__, "PASS"))
    except BaseException as e:
        results.append((fn.__name__, f"FAIL {e!r}"[:400]))
    return fn


def clip_dir(tag, answers=None, extra=(), sheet=True, change=None, tracks=None):
    """data/own-style folder with clip T: export, clip.json and (unless sheet=False) a filled-in sheet.
    answers: (verdict, occluder_id) per code event, in the sheet's order (E001 car 3, E002 two-wheeler 1).
    As in the real sheet, every row with an event number carries the export's code."""
    clips = os.path.join(TMP, tag); cdir = os.path.join(clips, "T"); os.makedirs(cdir)
    exp = write_xml(tracks or scenario(), os.path.join(cdir, "T_cvat.zip"))
    json.dump({"fps": 10.0}, open(os.path.join(cdir, "clip.json"), "w"))
    if sheet:
        seq, meta = OS.load_clip(exp, "T")
        rows = []
        for k, e in enumerate(OS.find_events(seq)):
            v, o = (answers or [("occlusion", "scene"), ("occlusion", "2")])[k]
            rows.append({c: "" for c in OS.COLUMNS} | dict(event=f"E{k + 1:03d}", track=e["track"], label=e["label"],
                                                           first_frame=e["first_frame"], last_frame=e["last_frame"],
                                                           verdict=v, occluder_id=o))
        rows += [{c: "" for c in OS.COLUMNS} | r for r in extra]
        rows = [r | dict(export=meta["export"] if r["event"] else "") for r in rows]
        rows = change(rows) if change else rows
        with open(os.path.join(cdir, "T_events.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=OS.COLUMNS); w.writeheader(); w.writerows(rows)
    return clips


def refuses(fn):
    try:
        fn()
    except SystemExit as e:
        return str(e)
    raise AssertionError("did not refuse")


@test
def events_join_the_sheet_and_targets_follow_it():
    clips = clip_dir("join", extra=[dict(track="5", first_frame="11", last_frame="16", verdict="occlusion", occluder_id="6")])
    seq, ev, n = T.load(clips, "T")
    assert len(ev) == 2 and ev.from_code.all(), ev                      # both sheet rows are the code's events
    tw = ev[ev.track == 1].iloc[0]
    assert (tw["first"], tw["last"], tw.occluder_label, bool(tw.target)) == (13, 20, "bus", True), tw
    assert not ev[ev.track == 3].target.any()                           # hidden by the scene: an event, not a target
    assert 5 not in set(ev.track) and n["in_ignore_region"] == 1, n      # the added pedestrian row is in the ignore region


@test
def the_checks_pass_and_ignore_regions_are_not_scored():
    seq, _, _ = T.load(clip_dir("checks"), "T")
    C.setup_public_code(os.path.join(ROOT, "data/ext"))
    c = T.checks(seq)
    assert c["perfect_pass"] and c["perfect"]["IDSW"] == 0, c
    assert c["swap_IDSW"] == 2 and c["swap_pass"], c
    assert c["perfect"]["GT"] == 30 + 30 + 30 + 25, c                  # pedestrian 5 and truck 6 sit in the ignore region


@test
def the_oracle_leaves_out_ticked_and_hidden_boxes():
    seq, _, _ = T.load(clip_dir("oracle"), "T")
    o, plain = T.oracle(seq), C.oracle_detections(seq)
    assert len(o[7]) == len(plain[7]) - 1 == 3, (len(o[7]), len(plain[7]))   # car 3 is ticked on frame 7
    two_wheeler = C.to_xyxy(seq.gt[(seq.gt.id == 1) & (seq.gt.frame == 16)][["x", "y", "w", "h"]].values)
    assert not any(np.allclose(b[:4], two_wheeler[0]) for b in o[16])         # behind the bus on frame 16


@test
def the_detector_inputs_share_their_pedestrians():
    coco = pd.DataFrame([(1, 100, 500, 40, 40, 0.9, "motorcycle"), (1, 105, 470, 30, 50, 0.8, "person"),
                         (1, 800, 400, 30, 80, 0.7, "person"), (1, 300, 300, 100, 60, 0.6, "car"),
                         (1, 900, 400, 30, 80, 0.05, "person"), (1, 600, 600, 50, 50, 0.9, "dog"),
                         (1, 1505, 470, 30, 50, 0.8, "person")], columns=["frame", "x", "y", "w", "h", "conf", "cls"])
    uvh = pd.DataFrame([(1, 98, 468, 44, 74, 0.9, "Two-wheeler"), (1, 1000, 200, 300, 300, 0.8, "Bus"),
                        (1, 1500, 500, 40, 40, 0.7, "Two-wheeler")], columns=coco.columns)
    d = T.detector_inputs(coco, uvh)
    c, u = d["COCO"][1], d["UVH-26"][1]
    rows = lambda a: {tuple(np.round(r, 2)) for r in a}
    assert rows(c) == {(100, 470, 140, 540, 0.9), (300, 300, 400, 360, 0.6), (800, 400, 830, 480, 0.7)}, c
    assert rows(u) == {(98, 468, 142, 542, 0.9), (1000, 200, 1300, 500, 0.8), (1500, 500, 1540, 540, 0.7),
                       (800, 400, 830, 480, 0.7)}, u


@test
def the_whole_run_on_the_oracle():
    clips = clip_dir("run"); out = os.path.join(TMP, "run_out")
    te, E, S, info = T.evaluate(clips, None, out, wanted=["oracle"], lifetimes=[1.0])
    assert info["T"]["perfect_pass"] and info["T"]["swap_pass"] and info["T"]["targets"] == 1, info
    assert len(E) == 4 * 2 and E.outcome.isin(["kept", "switched", "lost", "untracked"]).all(), E
    assert set(E[E.target].track) == {1} and E.target.sum() == 4
    assert set(te[te.seq == "ALL"].tracker) == {f"oracle__{t}__1s" for t in ("SORT", "ByteTrack", "ByteTrack (exact)", "OC-SORT")}, te
    assert len(S) == 4 * 2 and set(S.events) == {"all", "target"}
    for f in ("trackeval.csv", "events.csv", "survival.csv", "checks.json"):
        assert os.path.exists(os.path.join(out, f)), f
    assert json.load(open(os.path.join(out, "checks.json")))["events_from"].startswith("people")
    p = PAIRS.main(["--run", out])                              # the paired comparisons read this very file
    assert len(p) == 5 * 2 and set(p.kind) == {"tracker"} and (p.occlusions == p.events.map({"all": 2, "target": 1})).all(), p
    kept = {t: (g.outcome == "kept").to_numpy() for t, g in E.groupby("tracker")}
    for r in p[(p.events == "all") & (p.untracked_a + p.untracked_b == 0)].itertuples():
        assert np.isclose(r.diff, kept[r.a].mean() - kept[r.b].mean()), r


@test
def it_refuses_an_unfinished_sheet():
    assert "without a verdict" in refuses(lambda: T.load(clip_dir("pending", [("", ""), ("occlusion", "2")]), "T"))
    assert "box error" in refuses(lambda: T.load(clip_dir("boxerr", [("occlusion", "scene"), ("box error", "")]), "T"))
    assert "name no occluder" in refuses(lambda: T.load(clip_dir("noocc", [("occlusion", "scene"), ("occlusion", "")]), "T"))
    assert "not in the export" in refuses(lambda: T.load(clip_dir("badid", [("occlusion", "scene"), ("occlusion", "99")]), "T"))
    assert "no filled-in occluder sheet" in refuses(lambda: T.load(clip_dir("nosheet", sheet=False), "T"))
    seq, ev, _ = T.load(clip_dir("codeonly", sheet=False), "T", code_only=True)
    assert len(ev) == 2 and ev[ev.track == 1].target.all()            # Eq. 1 names the bus


@test
def it_refuses_an_incomplete_or_stale_sheet():
    tw = dict(track="1", label="two-wheeler", verdict="occlusion", occluder_id="2")
    assert "no row on the sheet" in refuses(lambda: T.load(clip_dir("deleted", change=lambda r: r[:1]), "T"))
    assert "duplicated" in refuses(lambda: T.load(clip_dir("dup", change=lambda r: r + [dict(r[1])]), "T"))
    assert "earlier export" in refuses(lambda: T.load(clip_dir("stale", extra=[tw | dict(event="E009", first_frame="2",
                                                                                        last_frame="3")]), "T"))
    assert "overlap" in refuses(lambda: T.load(clip_dir("overlap", extra=[tw | dict(first_frame="15", last_frame="22")]), "T"))


@test
def it_refuses_a_sheet_from_another_export():
    """The silent case: a car between the two-wheeler (1) and the bus was deleted in CVAT. The event keeps its number,
    but its occluder 3 was the bus and is a car now."""
    tw, bus, car, *rest = scenario().values()
    car = (car[0], [b[:6] + (False,) for b in car[1]])                  # not ticked: the two-wheeler's event is the only one
    gone = ("car", [(f, 1000, 100, 1100, 160, False, False) for f in range(30)])
    clips = clip_dir("other", [("occlusion", "3")], tracks=dict(enumerate([tw, gone, bus, car, *rest])))
    assert list(T.load(clips, "T")[1].occluder_label) == ["bus"]
    exp = write_xml(dict(enumerate([tw, bus, car, *rest])), os.path.join(clips, "T", "T_cvat.zip"))
    assert "not made from this export" in refuses(lambda: T.load(clips, "T"))
    ev, n = OE.occlusions(OS.load_clip(exp, "T")[0], os.path.join(clips, "T", "T_events.csv"))
    assert not OE.problems(n) and list(ev.occluder_label) == ["car"], (ev, n)   # without the code nothing looks wrong
    lost = clip_dir("lost", change=lambda rows: [r | dict(export="") for r in rows])
    assert "not made from this export" in refuses(lambda: T.load(lost, "T"))    # a row that no longer says it


@test
def detector_inputs_need_their_caches_on_every_frame():
    seq, _, _ = T.load(clip_dir("nocache"), "T")
    dets = os.path.join(TMP, "detrun", "dets"); os.makedirs(dets)
    assert "cannot tell which frames" in refuses(lambda: T.inputs_for(seq, "T", dets, ["COCO"]))
    json.dump({"k": 2}, open(os.path.join(TMP, "detrun", "timing.json"), "w"))
    assert "every frame" in refuses(lambda: T.inputs_for(seq, "T", dets, ["COCO"]))
    json.dump({"k": 1}, open(os.path.join(TMP, "detrun", "timing.json"), "w"))
    assert "no detection caches" in refuses(lambda: T.inputs_for(seq, "T", dets, ["COCO"]))


@test
def a_lifetime_means_the_same_up_to_its_last_frame():
    """docs/v2_boxmot_pin.md, Section 4: at L frames every tracker keeps a track through L missing frames and no more,
    except the published ByteTrack, which also keeps it through L + 1 but then loses it at the next missed frame.
    A fresh tracker runs for every case."""
    C.setup_public_code(os.path.join(ROOT, "data/ext"))

    def ids_around(fn, gaps):
        """One box hidden for each of `gaps` frames, 12 visible frames before each; the ID shown before and after each."""
        hidden, spells, f = set(), [], 1
        for g in gaps:
            spells.append((f + 12, f + 12 + g)); hidden |= set(range(f + 12, f + 12 + g)); f += 12 + g
        n = f + 8
        dets = {i: np.array(([] if i in hidden else [[100, 100, 160, 220, 0.9]]) + [[400, 300, 450, 400, 0.85]], float)
                for i in range(1, n + 1)}
        shown = {int(r[0]): int(r[1]) for r in fn(dets, 1, n) if r[2] < 300}
        assert not hidden & set(shown), "a box was output while its object was hidden"
        ends = [a for a, _ in spells[1:]] + [n + 1]
        return [(shown[a - 1], next(shown[i] for i in range(b, e) if i in shown)) for (a, b), e in zip(spells, ends)]

    for L in (5, 10, 20):
        for name, fn in T.trackers(10.0, L).items():
            extra = 1 if name == "ByteTrack" else 0
            for gap in (1, L - 1, L, L + 1, L + 2):
                (before, after), = ids_around(fn, [gap])
                assert (before == after) == (gap <= L + extra), (name, L, gap)
            (_, _), (before, after) = ids_around(fn, [L, 1])
            assert before == after, (name, L, "breaks after a gap of L frames")
        (_, _), (before, after) = ids_around(T.trackers(10.0, L)["ByteTrack"], [L + 1, 1])
        assert before != after, (L, "ByteTrack no longer breaks after its extra frame: update the note")


@test
def setting_up_again_locks_and_rewrites_nothing():
    """Tests run side by side and share data/ext, so a second set-up must not need git's lock or touch a file."""
    repo = os.path.join(TMP, "repo"); os.makedirs(repo)
    for c in ("one", "two"):
        C._sh(f"git -C {repo} init -q && git -C {repo} -c core.hooksPath=/dev/null -c commit.gpgsign=false -c user.name=t -c user.email=t commit -q --allow-empty -m {c}")
    now, before = (C._sh(f"git -C {repo} rev-parse {r}").strip() for r in ("HEAD", "HEAD~1"))
    lock = os.path.join(repo, ".git", "index.lock")
    open(lock, "w").close()                     # as if another program were in the middle of a checkout
    C._clone("not used", now, repo)
    os.remove(lock)
    C._clone("not used", before, repo)
    assert C._sh(f"git -C {repo} rev-parse HEAD").strip() == before
    path = os.path.join(TMP, "put.py")
    C._put(path, "x = 1\n"); os.utime(path, (1, 1))
    C._put(path, b"x = 1\n")
    assert os.stat(path).st_mtime == 1
    C._put(path, "x = 2\n")
    with open(path) as f:
        assert f.read() == "x = 2\n"


if __name__ == "__main__":
    w = max(len(n) for n, _ in results)
    for n, r in results:
        print(f"{n:<{w}}  {r}")
    bad = [n for n, r in results if r != "PASS"]
    print("ALL PASS" if not bad else f"{len(bad)} FAILED")
    sys.exit(1 if bad else 0)
