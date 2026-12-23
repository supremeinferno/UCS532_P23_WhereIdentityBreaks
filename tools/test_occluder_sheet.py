"""
tools/test_occluder_sheet.py - tests of tools/occluder_sheet.py on a made-up "CVAT for video 1.1" export
and made-up frames. The pilot clip's real export replaces them.

    python tools/test_occluder_sheet.py
"""
import os, re, sys, csv, io, json, zipfile, tempfile, shutil, contextlib
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import occluder_sheet as OS                     # noqa: E402
from cvat_fixtures import N, scenario, write_xml   # noqa: E402

TMP = tempfile.mkdtemp(prefix="p23_occ_sheet_test_")
results = []


def test(fn):
    try:
        fn(); results.append((fn.__name__, "PASS"))
    except (Exception, SystemExit) as e:
        results.append((fn.__name__, f"FAIL {e!r}"[:400]))
    return fn


def make_frames(folder, size=(1920, 1080)):
    os.makedirs(folder, exist_ok=True)
    for i in range(1, N + 1):
        Image.new("RGB", size, (90 + 5 * i, 90, 90)).save(os.path.join(folder, f"{i:06d}.jpg"))
    return folder


def zip_frames(path):
    with zipfile.ZipFile(path, "w") as z:
        for i in range(1, N + 1):
            z.write(os.path.join(FRAMES, f"{i:06d}.jpg"), f"{i:06d}.jpg")
    return path


FRAMES = make_frames(os.path.join(TMP, "frames"))
EXPORT = write_xml(scenario(), os.path.join(TMP, "clip_cvat.zip"))


def rows_of(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def refuses(fn):
    try:
        fn()
    except SystemExit as e:
        return str(e)
    raise AssertionError("did not refuse")


def files(folder):
    """Every file under the folder, with its content's code."""
    return {os.path.join(d, f): OS.export_code(os.path.join(d, f)) for d, _, fs in os.walk(folder) for f in fs}


CAR = ("car", [(f, 1000, 100, 1100, 160, False, False) for f in range(N)])     # hides nothing and is never hidden


def export(name, tracks):
    """An export of these tracks. CVAT numbers them by their place in the task, so a deleted track moves the rest down."""
    return write_xml(dict(enumerate(tracks)), os.path.join(TMP, name))


def with_car(name, place):
    """The clip with one more car at this place of CVAT's list: the state before somebody deleted that car."""
    t = list(scenario().values())
    return export(name, t[:place] + [CAR] + t[place:])


def fill(cvat, out, answers, added=(), frames=FRAMES):
    """Make the sheet and fill it in: a (verdict, occluder_id) per event, plus rows people add."""
    p = OS.make_sheet(cvat, frames, "T", out)["path"]
    rows = rows_of(p)
    assert len(rows) == len(answers), rows
    for r, (v, o) in zip(rows, answers):
        r.update(verdict=v, occluder_id=o)
    rows += [{c: "" for c in OS.COLUMNS} | a for a in added]
    with open(p, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=OS.COLUMNS); w.writeheader(); w.writerows(rows)
    return p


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
    zp = zip_frames(os.path.join(TMP, "frames.zip"))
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
def test_one_whole_frame_can_be_shown_with_its_numbers():
    out = os.path.join(TMP, "out_show")
    said = io.StringIO()
    with contextlib.redirect_stdout(said):
        OS.main([EXPORT, "--clip", "T", "--frames", FRAMES, "--out", out, "--show", "12"])
    p = os.path.join(out, "T_strips", "frame_12.jpg")
    assert "CVAT frame 12 is frame 13 on the sheet" in said.getvalue(), said.getvalue()
    assert os.listdir(out) == ["T_strips"] and Image.open(p).size == Image.open(os.path.join(FRAMES, "000013.jpg")).size
    seq, _ = OS.load_clip(EXPORT, "T")
    r = next(seq.gt_all[(seq.gt_all.frame == 13) & (seq.gt_all.id == 2)].itertuples())          # the bus, in its colour
    px = Image.open(p).getpixel((int(r.x + r.w / 2), int(r.y)))
    assert max(abs(a - b) for a, b in zip(px, OS.PALETTE[2])) < 60, (px, OS.PALETTE[2])
    OS.make_sheet(EXPORT, FRAMES, "T", out)
    assert not os.path.exists(p)                                    # a new sheet may carry other numbers
    try:
        OS.main([EXPORT, "--clip", "T", "--frames", FRAMES, "--out", out, "--show", "99"])
    except SystemExit as e:
        assert "does not exist" in str(e), e
        return
    raise AssertionError("frame 99 was accepted")


@test
def test_an_export_our_reader_would_misread_is_refused():
    whole = zipfile.ZipFile(EXPORT).read("annotations.xml").decode()
    for name, new, word in (("turned", whole.replace('<box frame="3" ', '<box rotation="4.00" frame="3" ', 1), "turned box"),
                            ("deleted", re.sub(r'<box frame="12" .*?</box>', "", whole), "frames 12,")):
        assert new != whole
        p = os.path.join(TMP, f"{name}.zip")
        with zipfile.ZipFile(p, "w") as z:
            z.writestr("annotations.xml", new)
        try:
            OS.load_clip(p, "T")
        except SystemExit as e:
            assert word in str(e) and "export again" in str(e), e
        else:
            raise AssertionError(name)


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


@test
def test_a_deleted_track_shifts_every_number_and_the_answers_follow():
    out = os.path.join(TMP, "out_deleted")                     # before: two-wheeler 2, bus 3, car 4, pedestrian 6, truck 7
    old = with_car("car_first.zip", 0)
    copied = dict(strip="T_strips/E002.jpg", export=OS.export_code(old))     # a row added by copying E002 and changing it
    fill(old, out, [("occlusion", "scene"), ("occlusion", "3.0")],
         added=[dict(track="6", first_frame="11", last_frame="16", verdict="occlusion", occluder_id="7"),
                copied | dict(track="2", first_frame="2", last_frame="3", verdict="occlusion", occluder_id="3")])
    r = OS.make_sheet(EXPORT, FRAMES, "T", out)
    new = rows_of(r["path"])
    assert [(x["event"], x["track"], x["occluder_id"]) for x in new] == [("E001", "3", "scene"), ("E002", "1", "2"),
                                                                       ("", "5", "6"), ("", "1", "2")], new
    assert (r["carried"], r["renumbered"], r["unnamed"]) == (2, 7, []), r
    code = OS.export_code(EXPORT)
    assert [x["export"] for x in new] == [code, code, "", code] and new[3]["strip"] == "", new
    assert files(out)[os.path.join(out, "T_events_export.zip")] == code
    moved = write_xml(scenario(bus_x1=590), os.path.join(TMP, "bus_moved_later.zip"))      # and it goes on working
    again = rows_of(OS.make_sheet(moved, FRAMES, "T", out)["path"])
    assert [(x["track"], x["occluder_id"]) for x in again] == [(x["track"], x["occluder_id"]) for x in new], again


@test
def test_an_occluder_is_renumbered_when_its_events_own_number_stays():
    out = os.path.join(TMP, "out_between")                     # 3 is the bus before, and the ticked car after
    fill(with_car("car_between.zip", 1), out, [("occlusion", "scene"), ("occlusion", "3")])
    x = rows_of(OS.make_sheet(EXPORT, FRAMES, "T", out)["path"])[1]
    assert (x["track"], x["verdict"], x["occluder_id"]) == ("1", "occlusion", "2"), x


@test
def test_two_tracks_merged_into_one_at_the_end_of_the_list():
    tw, bus, *rest = scenario().values()
    a, b = bus[1][:15], bus[1][15:]                            # one bus drawn as two tracks, 2 and 3
    old = export("bus_in_two.zip", [tw, ("bus", a + [b[0][:5] + (True, False)]), ("bus", b), *rest])
    new = export("bus_merged.zip", [tw, *rest, bus])           # merged: CVAT puts it at the end, as 7
    for part in ("2", "3"):
        out = os.path.join(TMP, "out_merged" + part)
        fill(old, out, [("occlusion", "scene"), ("occlusion", part)])
        got = [(x["track"], x["occluder_id"]) for x in rows_of(OS.make_sheet(new, FRAMES, "T", out)["path"])]
        assert got == [("2", "scene"), ("1", "7")], (part, got)


@test
def test_a_moved_box_is_still_the_same_object():
    moved = write_xml(scenario(bus_x1=590), os.path.join(TMP, "bus_moved.zip"))
    for tag, old, bus in (("only", EXPORT, "2"), ("and_deleted", with_car("car_between2.zip", 1), "3")):
        out = os.path.join(TMP, "out_moved_" + tag)
        fill(old, out, [("occlusion", "scene"), ("occlusion", bus)])
        r = OS.make_sheet(moved, FRAMES, "T", out)
        assert rows_of(r["path"])[1]["occluder_id"] == "2" and not r["unnamed"] and not r["kept"], (tag, r)


@test
def test_an_occluder_that_is_gone_is_asked_again():
    kit = os.path.join(TMP, "kit"); os.makedirs(kit)           # as in the guide: everything in the kit's folder
    zip_frames(os.path.join(kit, "frames.zip"))
    ex = os.path.join(kit, "T_cvat.zip")
    front = ("car", [(f, 650, 480, 850, 600, False, False) for f in range(N)])      # 8, in front of the bus
    write_xml(dict(enumerate([*scenario().values(), front])), ex)
    fill(ex, kit, [("occlusion", "unknown"), ("occlusion", "8")], frames=os.path.join(kit, "frames.zip"),
         added=[dict(track="4", first_frame="20", last_frame="21", verdict="occlusion", occluder_id="scene")])
    write_xml(scenario(), ex)                                  # car 8 deleted in CVAT, exported under the same name
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        OS.main([ex, "--clip", "T"])
    new = rows_of(os.path.join(kit, "T_events.csv"))
    assert [x["occluder_id"] for x in new] == ["unknown", "", "scene"], new
    assert (new[1]["verdict"], new[1]["notes"]) == ("occlusion", "occluder was 8 in the previous export"), new[1]
    assert "these rows say 'occlusion' but name no occluder" in text.getvalue(), text.getvalue()
    assert "E002: object 1, frames 13-20 (occluder was 8 in the previous export)" in text.getvalue(), text.getvalue()


@test
def test_only_a_clear_match_counts():
    tw, bus, *rest = scenario().values()
    left, right = (scenario(bus_x1=x)[1] for x in (590, 610))
    for tag, tracks, want in (("two_as_good", [tw, left, *rest, right], ""),      # either could be the old bus
                              ("one_is_exact", [tw, right, *rest, bus], "8")):    # a near twin beside the very same boxes
        out = os.path.join(TMP, "out_" + tag)
        fill(EXPORT, out, [("occlusion", "scene"), ("occlusion", "2")])
        r = OS.make_sheet(export(tag + ".zip", tracks), FRAMES, "T", out)
        assert rows_of(r["path"])[1]["occluder_id"] == want and len(r["unnamed"]) == (want == ""), (tag, r)


@test
def test_the_same_export_leaves_every_number_alone():
    out = os.path.join(TMP, "out_same")
    fill(EXPORT, out, [("occlusion", "scene"), ("occlusion", "99")])        # a typing mistake: the evaluation reports it
    r = OS.make_sheet(EXPORT, FRAMES, "T", out)
    assert [x["occluder_id"] for x in rows_of(r["path"])] == ["scene", "99"] and r["renumbered"] == 0, r


@test
def test_without_the_sheets_own_export_it_stops_and_changes_nothing():
    old = with_car("car_first2.zip", 0)
    hand = dict(track="6", first_frame="11", last_frame="16", verdict="occlusion", occluder_id="7")
    for tag, answers, added in (("answers", [("occlusion", "scene"), ("occlusion", "3")], []),
                                ("only_added", [("", ""), ("", "")], [hand])):
        out = os.path.join(TMP, "out_stop_" + tag)
        fill(old, out, answers, added)
        copy = os.path.join(out, "T_events_export.zip")
        os.remove(copy)
        before = files(out)
        said = refuses(lambda: OS.make_sheet(EXPORT, FRAMES, "T", out))
        assert "is missing" in said and "Nothing was changed" in said and files(out) == before, said
        shutil.copyfile(EXPORT, copy)                          # an export, but not the one the rows name
        before = files(out)
        said = refuses(lambda: OS.make_sheet(EXPORT, FRAMES, "T", out))
        assert "is another one" in said and files(out) == before, said
        shutil.copyfile(old, copy)
        r = OS.make_sheet(EXPORT, FRAMES, "T", out)
        assert not r["unnamed"] and r["renumbered"] == (3 if tag == "answers" else 2), r
    out = os.path.join(TMP, "out_blank")                       # no answers yet: nothing to carry over, nothing to lose
    p = fill(old, out, [("", ""), ("", "")])
    os.remove(os.path.join(out, "T_events_export.zip"))
    with open(p, "a", encoding="utf-8") as f:
        f.write("," * (len(OS.COLUMNS) - 1) + "\r\n")          # an empty row, as spreadsheet programs leave them
    assert OS.make_sheet(EXPORT, FRAMES, "T", out)["events"] == len(rows_of(p)) == 2


@test
def test_the_size_of_the_frames_decides_what_left_the_picture():
    t = scenario()                                             # a 1440x1080 clip: car 4 leaves at its right edge
    for k, dx in ((2, 300), (3, 480)):
        t[k] = (t[k][0], [(f, x1 - dx, y1, x2 - dx, y2, o, s) for f, x1, y1, x2, y2, o, s in t[k][1]])
    folder = os.path.join(TMP, "narrow"); os.makedirs(folder)
    ex = write_xml(t, os.path.join(folder, "T_cvat.zip"), picture_size=False)

    def found(size=None):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            seq, _ = OS.load_clip(ex, "T", size=size)
        return sorted(e["track"] for e in OS.find_events(seq)), err.getvalue()
    tracks, err = found()
    assert tracks == [1, 3, 4] and "taking 1920x1080" in err and err.count("\n") == 1, (tracks, err)
    assert found((1440, 1080)) == ([1, 3], ""), found((1440, 1080))
    r = OS.make_sheet(ex, make_frames(os.path.join(folder, "frames"), (1440, 1080)), "T", folder)
    assert r["events"] == 2, r
    with open(os.path.join(folder, "clip.json"), "w") as f:
        json.dump(dict(fps=10.0, width=1440, height=1080), f)
    assert found() == ([1, 3], ""), found()
    before = files(folder)
    said = refuses(lambda: OS.make_sheet(EXPORT, os.path.join(folder, "frames"), "T", folder))
    assert "1920x1080" in said and "1440x1080" in said and files(folder) == before, said


if __name__ == "__main__":
    for n, s in results:
        print(f"{s[:4]}  {n}" + ("" if s == "PASS" else f"\n      {s}"))
    print(f"{sum(s == 'PASS' for _, s in results)}/{len(results)} passed")
    shutil.rmtree(TMP, ignore_errors=True)
    sys.exit(0 if all(s == "PASS" for _, s in results) else 1)
