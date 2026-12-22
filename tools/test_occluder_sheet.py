"""
tools/test_occluder_sheet.py - tests of tools/occluder_sheet.py on a made-up "CVAT for video 1.1" export
and made-up frames. The pilot clip's real export replaces them.

    python tools/test_occluder_sheet.py
"""
import os, sys, csv, zipfile, tempfile, shutil
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import occluder_sheet as OS                     # noqa: E402
from p23 import cvat as CV                     # noqa: E402

TMP = tempfile.mkdtemp(prefix="p23_occ_sheet_test_")
results = []
N = 30                                          # CVAT frames 0..29


def test(fn):
    try:
        fn(); results.append((fn.__name__, "PASS"))
    except Exception as e:
        results.append((fn.__name__, f"FAIL {e!r}"[:400]))
    return fn


def scenario(bus_x1=600):
    """CVAT track -> (label, boxes (frame, x1, y1, x2, y2, outside, scene_hidden)). Our IDs are track + 1.
    0 two-wheeler passes behind the bus (1): at least half hidden on CVAT frames 12-19.
    2 car: scene_hidden ticked on CVAT frames 5-7, nothing boxed in front of it.
    3 car leaves the picture at the right edge (Outside on frames 4-8) and comes back: not an occlusion.
    4 pedestrian hidden by truck 5 on frames 10-15, but inside ignore region 6: not counted."""
    T = {k: (lab, []) for k, lab in enumerate(["two-wheeler", "bus", "car", "car", "pedestrian", "truck",
                                               "ignore_region"])}
    for f in range(N):
        T[0][1].append((f, 100 + 40 * f, 500, 140 + 40 * f, 560, False, False))
        T[1][1].append((f, bus_x1, 380, bus_x1 + 300, 620, False, False))
        T[2][1].append((f, 1300, 800, 1500, 900, False, 5 <= f <= 7))
        if f <= 3:
            T[3][1].append((f, 1700 + 40 * f, 700, 1800 + 40 * f, 760, False, False))
        elif f <= 8:
            T[3][1].append((f, 1820, 700, 1920, 760, True, False))
        else:
            T[3][1].append((f, 1820 - 30 * (f - 9), 700, 1920 - 30 * (f - 9), 760, False, False))
        T[4][1].append((f, 50, 100, 90, 200, False, False))
        if 10 <= f <= 15:
            T[5][1].append((f, 0, 50, 300, 260, False, False))
        elif f == 16:
            T[5][1].append((f, 0, 50, 300, 260, True, False))
        T[6][1].append((f, 0, 0, 400, 300, False, None))
    return T


def write_xml(T, path, frames=range(N), filt="", size=N):
    labs = "".join(
        f"<label><name>{l}</name><type>rectangle</type><attributes>"
        + ("<attribute><name>scene_hidden</name><mutable>True</mutable><input_type>checkbox</input_type>"
           "<default_value>false</default_value><values>false\ntrue</values></attribute>" if l != "ignore_region" else "")
        + "</attributes></label>" for l in CV.LABELS)
    meta = (f"<meta><task><id>1</id><name>test</name><size>{size}</size><mode>interpolation</mode>"
            f"<start_frame>0</start_frame><stop_frame>{N - 1}</stop_frame><frame_filter>{filt}</frame_filter>"
            f"<labels>{labs}</labels><original_size><width>1920</width><height>1080</height></original_size></task></meta>")
    keep = set(frames)
    trs = ""
    for tid, (lab, bs) in T.items():
        trs += f'<track id="{tid}" label="{lab}" source="manual">'
        for f, x1, y1, x2, y2, out, sh in bs:
            if f not in keep:
                continue
            a = "" if sh is None else f'<attribute name="scene_hidden">{"true" if sh else "false"}</attribute>'
            trs += (f'<box frame="{f}" keyframe="1" outside="{int(out)}" occluded="0" '
                    f'xtl="{x1:.2f}" ytl="{y1:.2f}" xbr="{x2:.2f}" ybr="{y2:.2f}" z_order="0">{a}</box>')
        trs += "</track>"
    xml = f'<?xml version="1.0" encoding="utf-8"?>\n<annotations><version>1.1</version>{meta}{trs}</annotations>'
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("annotations.xml", xml)
    return path


def make_frames(folder):
    os.makedirs(folder, exist_ok=True)
    for i in range(1, N + 1):
        Image.new("RGB", (1920, 1080), (90 + 5 * i, 90, 90)).save(os.path.join(folder, f"{i:06d}.jpg"))
    return folder


FRAMES = make_frames(os.path.join(TMP, "frames"))
EXPORT = write_xml(scenario(), os.path.join(TMP, "clip_cvat.zip"))


def rows_of(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


@test
def test_events_from_boxes_and_scene():
    seq, meta = OS.load_clip(EXPORT, "T")
    ev = OS.find_events(seq)
    got = [(e["track"], e["label"], e["first_frame"], e["last_frame"]) for e in ev]
    assert got == [(3, "car", 6, 8), (1, "two-wheeler", 13, 20)], got
    assert ev[0]["peak"] == 7, ev[0]                         # scene only: the middle frame
    assert 13 <= ev[1]["peak"] <= 20, ev[1]


@test
def test_edge_exit_and_ignore_region_are_not_events():
    seq, meta = OS.load_clip(EXPORT, "T")
    tracks = {e["track"] for e in OS.find_events(seq)}
    assert 4 not in tracks and 5 not in tracks, tracks
    g = seq.gt_all
    assert (g[g.id == 5].occ >= 0.5).sum() == 6              # the pedestrian really is hidden 6 frames


@test
def test_sheet_columns_and_strips():
    out = os.path.join(TMP, "out1")
    r = OS.make_sheet(EXPORT, FRAMES, "T", out)
    rows = rows_of(r["path"])
    assert list(rows[0].keys()) == OS.COLUMNS, list(rows[0].keys())
    assert not any(k in OS.COLUMNS for k in ("occluder", "max_occ", "source", "scene_hidden"))
    assert [x["event"] for x in rows] == ["E001", "E002"]
    assert all(x[c] == "" for x in rows for c in OS.ANSWERS)
    assert (rows[1]["cvat_first"], rows[1]["cvat_last"]) == ("12", "19"), rows[1]
    for x in rows:
        im = Image.open(os.path.join(out, x["strip"]))
        assert im.width > 1000 and im.height >= 150, im.size


@test
def test_frames_from_zip():
    zp = os.path.join(TMP, "frames.zip")
    with zipfile.ZipFile(zp, "w") as z:
        for i in range(1, N + 1):
            z.write(os.path.join(FRAMES, f"{i:06d}.jpg"), f"{i:06d}.jpg")
    out = os.path.join(TMP, "out_zip")
    r = OS.make_sheet(EXPORT, zp, "T", out)
    assert r["events"] == 2 and len(os.listdir(os.path.join(out, "T_strips"))) == 2


@test
def test_answers_carry_over_and_hand_rows_stay():
    out = os.path.join(TMP, "out2")
    r = OS.make_sheet(EXPORT, FRAMES, "T", out)
    rows = rows_of(r["path"])
    rows[1].update(verdict="occlusion", occluder_id="2", notes="behind the bus")
    rows.append({c: "" for c in OS.COLUMNS} | dict(track="9", first_frame="1", last_frame="2",
                                                    verdict="occlusion", occluder_id="scene"))
    with open(r["path"], "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=OS.COLUMNS); w.writeheader(); w.writerows(rows)
    r2 = OS.make_sheet(EXPORT, FRAMES, "T", out)
    new = rows_of(r2["path"])
    assert r2["carried"] == 1 and len(r2["kept"]) == 1, r2
    assert (new[1]["verdict"], new[1]["occluder_id"], new[1]["notes"]) == ("occlusion", "2", "behind the bus")
    assert new[2]["track"] == "9" and new[2]["occluder_id"] == "scene"
    assert os.path.exists(os.path.join(out, "T_events.prev.csv"))


@test
def test_box_fix_that_moves_an_event_keeps_the_old_answer_for_review():
    out = os.path.join(TMP, "out3")
    r = OS.make_sheet(EXPORT, FRAMES, "T", out)
    rows = rows_of(r["path"])
    rows[1].update(verdict="occlusion", occluder_id="2")
    with open(r["path"], "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=OS.COLUMNS); w.writeheader(); w.writerows(rows)
    fixed = write_xml(scenario(bus_x1=640), os.path.join(TMP, "clip_fixed.zip"))    # the bus box was off
    r2 = OS.make_sheet(fixed, FRAMES, "T", out)
    new = rows_of(r2["path"])
    tw = [x for x in new if x["track"] == "1"]
    assert len(tw) == 2, tw                                    # the new event, plus the old answered row
    assert tw[0]["event"].startswith("E") and tw[0]["verdict"] == "" and tw[0]["first_frame"] != "13"
    assert tw[1]["verdict"] == "occlusion" and len(r2["kept"]) == 1


@test
def test_frame_step_maps_to_the_right_pictures():
    ex = write_xml(scenario(), os.path.join(TMP, "clip_step3.zip"), frames=range(0, N, 3), filt="step=3", size=10)
    seq, meta = OS.load_clip(ex, "S")
    ev = OS.find_events(seq)
    got = [(e["track"], e["first_frame"], e["last_frame"]) for e in ev]
    assert got == [(3, 3, 3), (1, 5, 7)], got
    asked = []
    reader = OS.FrameReader(FRAMES)

    def spy(cf):
        asked.append(cf); return reader(cf)
    for i, e in enumerate(ev, 1):
        e["event"] = f"E{i:03d}"
        OS.draw_strip(seq, e, meta, spy, os.path.join(TMP, f"step_{i}.jpg"))
    assert asked and all(cf % 3 == 0 for cf in asked), asked
    assert OS.cvat_frame(5, meta) == 12 and OS.cvat_frame(7, meta) == 18


if __name__ == "__main__":
    for n, s in results:
        print(f"{s[:4]}  {n}" + ("" if s == "PASS" else f"\n      {s}"))
    print(f"{sum(s == 'PASS' for _, s in results)}/{len(results)} passed")
    shutil.rmtree(TMP, ignore_errors=True)
    sys.exit(0 if all(s == "PASS" for _, s in results) else 1)
