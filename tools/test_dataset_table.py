"""
tools/test_dataset_table.py - tests of tools/dataset_table.py on two copies of the shared made-up clip
(tools/cvat_fixtures.py): 30 frames at 10 fps each.

    python tools/test_dataset_table.py
"""
import os, sys, csv, json, tempfile

sys.modules["huggingface_hub"] = None
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import dataset_table as DT                      # noqa: E402
import occluder_sheet as OS                     # noqa: E402
from cvat_fixtures import scenario, write_xml   # noqa: E402

TMP = tempfile.mkdtemp(prefix="p23_dataset_table_test_")
results = []


def test(fn):
    try:
        fn(); results.append((fn.__name__, "PASS"))
    except BaseException as e:
        results.append((fn.__name__, f"FAIL {e!r}"[:400]))
    return fn


def clips_dir(tag, answers=(("occlusion", "scene"), ("occlusion", "2")), names=("A", "B")):
    clips = os.path.join(TMP, tag)
    for name in names:
        cdir = os.path.join(clips, name); os.makedirs(cdir)
        exp = write_xml(scenario(), os.path.join(cdir, f"{name}_cvat.zip"))
        json.dump({"fps": 10.0}, open(os.path.join(cdir, "clip.json"), "w"))
        seq, meta = OS.load_clip(exp, name)
        rows = [{c: "" for c in OS.COLUMNS} | dict(event=f"E{k + 1:03d}", track=e["track"], label=e["label"],
                                                   first_frame=e["first_frame"], last_frame=e["last_frame"],
                                                   verdict=answers[k][0], occluder_id=answers[k][1],
                                                   export=meta["export"])
                for k, e in enumerate(OS.find_events(seq))]
        with open(os.path.join(cdir, f"{name}_events.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=OS.COLUMNS); w.writeheader(); w.writerows(rows)
    return clips


@test
def one_clip_counts_what_the_evaluation_scores():
    out = os.path.join(TMP, "out1")
    rows, tot = DT.main(["--clips", clips_dir("one"), "--out", out])
    a = rows[0]
    assert (a["frames"], a["minutes"], a["tracks"], a["boxes"]) == (30, 0.05, 6, 30 + 30 + 30 + 25 + 30 + 6), a
    assert (a["scene_hidden_boxes"], a["ignore_boxes"], a["occlusions"], a["targets"]) == (3, 30, 2, 1), a
    assert a["R_per_minute"] == 20.0 and a["near_two_wheeler_boxes"] == 5, a
    assert (a["boxes_car"], a["tracks_car"], a["boxes_truck"], a["tracks_two-wheeler"]) == (55, 2, 6, 1), a
    assert a["targets_by_hidden"] == {"two-wheeler": 1} and a["targets_by_occluder"] == {"bus": 1}, a


@test
def the_total_adds_the_clips():
    out = os.path.join(TMP, "out2")
    rows, tot = DT.main(["--clips", clips_dir("two"), "--out", out])
    assert tot["frames"] == 60 and tot["minutes"] == 0.1 and tot["targets"] == 2 and tot["R_per_minute"] == 20.0, tot
    assert tot["targets_by_occluder"] == {"bus": 2} and tot["clips_with_50_near"] == 0, tot
    assert tot["boxes_pedestrian"] == 60 and tot["fps"] == [10.0], tot
    for f in ("dataset.csv", "dataset.md", "dataset.json"):
        assert os.path.exists(os.path.join(out, f)), f
    assert "the filled-in occluder sheets" in open(os.path.join(out, "dataset.md")).read()


@test
def an_unfinished_sheet_stops_it():
    try:
        DT.main(["--clips", clips_dir("open", answers=(("", ""), ("occlusion", "2"))), "--out", os.path.join(TMP, "out3")])
    except SystemExit as e:
        assert "without a verdict" in str(e), e
    else:
        raise AssertionError("did not refuse")
    rows, tot = DT.main(["--clips", clips_dir("code", answers=(("", ""), ("", ""))), "--out", os.path.join(TMP, "out4"),
                         "--code-only"])
    assert tot["targets"] == 2 and "code only" in open(os.path.join(TMP, "out4", "dataset.md")).read()


if __name__ == "__main__":
    w = max(len(n) for n, _ in results)
    for n, r in results:
        print(f"{n:<{w}}  {r}")
    bad = [n for n, r in results if r != "PASS"]
    print("ALL PASS" if not bad else f"{len(bad)} FAILED")
    sys.exit(1 if bad else 0)
