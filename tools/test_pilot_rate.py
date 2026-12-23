"""
tools/test_pilot_rate.py - tests of tools/pilot_rate.py on the shared made-up clip (tools/cvat_fixtures.py):
30 frames at 10 fps (0.05 min), one two-wheeler behind a bus, one car hidden by the scene, and a pedestrian
hidden inside an ignore region (not counted).

    python tools/test_pilot_rate.py
"""
import os, sys, csv, json, tempfile

sys.modules["huggingface_hub"] = None
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import pilot_rate as PR                         # noqa: E402
import occluder_sheet as OS                     # noqa: E402
from p23 import cvat as CV, core as C           # noqa: E402
from p23.util import load_config                # noqa: E402
from cvat_fixtures import N, scenario, write_xml   # noqa: E402

TMP = tempfile.mkdtemp(prefix="p23_pilot_rate_test_")
EXPORT = write_xml(scenario(), os.path.join(TMP, "clip_cvat.zip"))
MIN = N / 10 / 60
results = []


def test(fn):
    try:
        fn(); results.append((fn.__name__, "PASS"))
    except BaseException as e:
        results.append((fn.__name__, f"FAIL {e!r}"[:400]))
    return fn


def sheet(answers, extra=()):
    """A filled-in sheet: the code's events with the given (verdict, occluder_id) per event, plus extra rows."""
    seq, meta = OS.load_clip(EXPORT, "T")
    rows = []
    for k, e in enumerate(OS.find_events(seq)):
        v, o = answers[k]
        rows.append({c: "" for c in OS.COLUMNS} | dict(event=f"E{k + 1:03d}", track=e["track"], label=e["label"],
                                                       first_frame=e["first_frame"], last_frame=e["last_frame"],
                                                       verdict=v, occluder_id=o, export=meta["export"]))
    rows += [{c: "" for c in OS.COLUMNS} | r for r in extra]
    p = os.path.join(TMP, f"sheet_{len(os.listdir(TMP))}.csv")
    with open(p, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=OS.COLUMNS); w.writeheader(); w.writerows(rows)
    return p


@test
def code_only_counts_the_two_wheeler_behind_the_bus():
    r = PR.report(EXPORT, "T")
    assert r["occlusions"] == 2 and r["target_occlusions"] == 1 and r["targets_by_occluder"] == {"bus": 1}, r
    assert abs(r["R_per_minute"] - 1 / MIN) < 0.01 and r["minutes_for_150"] == round(150 * MIN, 1), r
    lo, hi = PR.poisson_ci(1)
    assert r["R_95"] == [round(lo / MIN, 2), round(hi / MIN, 2)], r
    assert r["source"].startswith("code only")


@test
def near_boxes_follow_the_stamped_rules():
    r = PR.report(EXPORT, "T")
    assert r["near_boxes"] == 5, r                         # CVAT frames 10-12 and 20-21: near, under 0.9 hidden
    assert r["near_boxes_per_minute"] == round(5 / MIN, 1) and r["minutes_per_clip_for_50_near"] == round(50 / (5 / MIN), 2)


@test
def the_sheet_overrides_the_code():
    # E001 is the car hidden by the scene, E002 the two-wheeler behind the bus (our ID 2)
    r = PR.report(EXPORT, "T", sheet=sheet([("not hidden", ""), ("occlusion", "2")]))
    assert r["target_occlusions"] == 1 and r["source"].startswith("occluder sheet"), r
    r = PR.report(EXPORT, "T", sheet=sheet([("occlusion", "scene"), ("occlusion", "Scene ")]))
    assert r["occlusions"] == 2 and r["target_occlusions"] == 0 and r["minutes_for_150"] is None, r
    r = PR.report(EXPORT, "T", sheet=sheet([("", ""), ("occlusion", "2.0")],
                                          extra=[dict(verdict="occlusion", occluder_id="2"),
                                                 dict(track="1", first_frame="1", last_frame="2", verdict="occlusion", occluder_id="6")]))
    assert r["sheet_rows_without_verdict"] == 1 and r["sheet_rows_unreadable"] == 1, r
    assert r["target_occlusions"] == 2 and r["targets_by_occluder"] == {"bus": 1, "truck": 1}, r   # ID 6 is the truck
    # a duplicated row counts once, and the report says so
    p = sheet([("not hidden", ""), ("occlusion", "2")])
    with open(p, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    with open(p, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=OS.COLUMNS); w.writeheader(); w.writerows(rows + [rows[1]])
    r = PR.report(EXPORT, "T", sheet=p)
    assert r["target_occlusions"] == 1 and any("duplicated" in x for x in r["sheet_problems"]), r


@test
def an_empty_occluder_is_reported_and_another_exports_sheet_stops_it():
    p = sheet([("not hidden", ""), ("occlusion", "")])
    r = PR.report(EXPORT, "T", sheet=p)
    assert r["occlusions"] == 0 and any("name no occluder" in x for x in r["sheet_problems"]), r     # not as 'unknown'
    try:
        PR.report(write_xml(scenario(bus_x1=590), os.path.join(TMP, "moved_cvat.zip")), "T", sheet=p)
    except SystemExit as e:
        assert "2 rows not made from this export" in str(e), e
    else:
        raise AssertionError("did not stop")


@test
def the_scene_hidden_tick_does_not_change_near_boxes():
    # The pilot tool loads clips with the tick folded in (occluder_sheet.load_clip); the detection study's
    # own-clip stage does not (tools/detstudy_own.py). Near boxes must come out the same either way.
    T = scenario()
    lab, bs = T[0]
    T[0] = (lab, [(f, x1, y1, x2, y2, out, True) for f, x1, y1, x2, y2, out, _ in bs])    # two-wheeler ticked throughout
    p = write_xml(T, os.path.join(TMP, "ticked_cvat.zip"))
    S = load_config(os.path.join(ROOT, "configs", "default.yaml"))["detection_study"]
    pilot, _ = OS.load_clip(p, "T")
    boxes, meta = CV.read_cvat_video(p)
    own = CV.to_sequence(boxes, meta, "T", 10.0)
    C.add_occlusion(own)
    tw = lambda q: q.gt_all[q.gt_all.id == 1].sort_values("frame")
    assert (tw(pilot).vis == 0).all() and not (tw(own).vis == 0).all(), "the tick did not land"
    a, b = PR.near_boxes(pilot, S), PR.near_boxes(own, S)
    cols = ["frame", "id", "near", "vis"]
    assert a[cols].reset_index(drop=True).equals(b[cols].reset_index(drop=True)), (a[cols], b[cols])
    assert PR.report(p, "T")["near_boxes"] == 5


@test
def hours_and_the_command_line():
    out = os.path.join(TMP, "r.json")
    r = PR.main([EXPORT, "--clip", "T", "--hours", "2", "--json", out])
    assert r["person_hours_per_minute"] == round(2 / MIN, 1) and r["person_hours_for_150"] == round(2 / MIN * 150 * MIN, 0)
    assert json.load(open(out))["target_occlusions"] == 1
    assert "R = " in PR.show(r) and "person-hours" in PR.show(r)


if __name__ == "__main__":
    w = max(len(n) for n, _ in results)
    for n, r in results:
        print(f"{n:<{w}}  {r}")
    bad = [n for n, r in results if r != "PASS"]
    print("ALL PASS" if not bad else f"{len(bad)} FAILED")
    sys.exit(1 if bad else 0)
