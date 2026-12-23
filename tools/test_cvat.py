"""
tools/test_cvat.py - tests of p23/cvat.py and tools/check_cvat_export.py on made-up exports written in
CVAT's documented formats ("CVAT for video 1.1" XML, "MOT 1.1"). The real Step 0 export replaces them.

    python tools/test_cvat.py
"""
import os, re, sys, zipfile, tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from p23 import cvat as CV
import check_cvat_export as CK

TMP = tempfile.mkdtemp(prefix="p23_cvat_test_")
results = []


def test(fn):
    try:
        fn(); results.append((fn.__name__, "PASS"))
    except Exception as e:
        results.append((fn.__name__, f"FAIL {e!r}"[:400]))
    return fn


def scenario():
    """20 frames. Track 0 two-wheeler passes behind track 1 bus (frames 8-11, Occluded) and has
    scene_hidden ticked on frames 14-15; track 2 car leaves the picture (Outside from frame 10);
    track 3 is an ignore region."""
    T = {0: ("two-wheeler", []), 1: ("bus", []), 2: ("car", []), 3: ("ignore_region", [])}
    for f in range(20):
        T[0][1].append((f, 100 + 20 * f, 500, 140 + 20 * f, 560, False, 8 <= f <= 11, f in (0, 8, 11, 19), f in (14, 15)))
        T[1][1].append((f, 600 - 10 * f, 400, 900 - 10 * f, 600, False, False, f in (0, 19), False))
        if f <= 10:
            T[2][1].append((f, 1500 + 30 * f, 700, 1600 + 30 * f, 760, f == 10, False, f in (0, 9, 10), False))
        T[3][1].append((f, 0, 0, 400, 200, False, False, f in (0, 19), None))
    return T


def write_xml(T, path, labels=CV.LABELS, attr=True, size=20, filt="", picture_size=True):
    labs = "".join(
        f"<label><name>{l}</name><type>rectangle</type><attributes>"
        + ("<attribute><name>scene_hidden</name><mutable>True</mutable><input_type>checkbox</input_type>"
           "<default_value>false</default_value><values>false\ntrue</values></attribute>" if attr and l != "ignore_region" else "")
        + "</attributes></label>" for l in labels)
    meta = (f"<meta><task><id>1</id><name>step0</name><size>{size}</size><mode>interpolation</mode><overlap>0</overlap>"
            f"<start_frame>0</start_frame><stop_frame>{size - 1}</stop_frame><frame_filter>{filt}</frame_filter>"
            f"<labels>{labs}</labels>"
            + ("<original_size><width>1920</width><height>1080</height></original_size>" if picture_size else "") + "</task></meta>")
    trs = ""
    for tid, (lab, bs) in T.items():
        trs += f'<track id="{tid}" label="{lab}" source="manual">'
        for f, x1, y1, x2, y2, out, occ, key, sh in bs:
            a = "" if sh is None else f'<attribute name="scene_hidden">{"true" if sh else "false"}</attribute>'
            trs += (f'<box frame="{f}" keyframe="{int(key)}" outside="{int(out)}" occluded="{int(occ)}" '
                    f'xtl="{x1:.2f}" ytl="{y1:.2f}" xbr="{x2:.2f}" ybr="{y2:.2f}" z_order="0">{a}</box>')
        trs += "</track>"
    xml = f'<?xml version="1.0" encoding="utf-8"?>\n<annotations><version>1.1</version>{meta}{trs}</annotations>'
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("annotations.xml", xml)
    return path


def write_mot(T, path, drop=lambda t, f: False, after_outside=False, flag_after=1):
    cls = {n: i + 1 for i, n in enumerate(CV.LABELS)}
    rows = []
    for tid, (lab, bs) in T.items():
        for f, x1, y1, x2, y2, out, occ, key, sh in bs:
            if out or drop(tid, f):
                continue
            rows.append(f"{f + 1},{tid + 1},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},1,{cls[lab]},{0.0 if occ else 1.0}")
        if after_outside and any(b[5] for b in bs):
            f, x1, y1, x2, y2 = bs[-1][:5]
            for g in range(f, 20):
                rows.append(f"{g + 1},{tid + 1},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{flag_after},{cls[lab]},1.0")
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("gt/gt.txt", "\n".join(rows) + "\n")
        z.writestr("gt/labels.txt", "\n".join(CV.LABELS) + "\n")
    return path


def quiet(*a, **k):
    pass


@test
def read_cvat_video_parses_everything():
    b, m = CV.read_cvat_video(write_xml(scenario(), f"{TMP}/a.zip"))
    assert len(b) == 20 + 20 + 11 + 20 and set(b.track) == {0, 1, 2, 3}, len(b)
    assert len(m["labels"]) == 13 and m["size"] == 20 and (m["width"], m["height"]) == (1920, 1080), m
    assert b[b.scene_hidden == True].frame.tolist() == [14, 15]           # noqa: E712
    assert b[b.track == 3].scene_hidden.isna().all() and b.outside.sum() == 1 and b.occluded.sum() == 4


@test
def to_sequence_rules():
    b, m = CV.read_cvat_video(write_xml(scenario(), f"{TMP}/b.zip"))
    q = CV.to_sequence(b, m, "clip", 10.0)
    g = q.gt_all
    assert g.frame.min() == 1 and g.frame.max() == 20 and set(g.id) == {1, 2, 3}, g
    assert (g.id == 3).sum() == 10                                   # the Outside box is dropped
    assert len(q.ignore) == 20 and 13 not in set(g.cls)               # ignore region kept apart
    assert g[g.scene_hidden].frame.tolist() == [15, 16]               # CVAT frames 14-15 -> ours 15-16
    assert q.class_names[3] == "two-wheeler" and q.n_frames == 20 and q.fps == 10.0
    try:
        CV.to_sequence(b.assign(label=b.label.replace("car", "Car")), m, "clip", 10.0)
    except ValueError:
        pass
    else:
        raise AssertionError("a misspelt label must stop the load")


@test
def scene_hidden_counts_as_hidden():
    b, m = CV.read_cvat_video(write_xml(scenario(), f"{TMP}/d.zip"))
    q = CV.scene_hidden_as_hidden(CV.to_sequence(b, m, "clip", 10.0))
    for g in (q.gt, q.gt_all):
        assert g[g.vis == 0].frame.tolist() == [15, 16] and set(g.vis) == {0.0, 1.0}, g


@test
def frame_filter_step():
    assert CV.frame_step({"frame_filter": "step=3"}) == 3 and CV.frame_step({"frame_filter": ""}) == 1
    b, m = CV.read_cvat_video(write_xml(scenario(), f"{TMP}/c.zip", filt="step=3"))
    b = b.assign(frame=b.frame * 3)                                   # frames reported on the original video
    q = CV.to_sequence(b, m, "clip", 10.0)
    assert q.gt_all.frame.min() == 1 and q.gt_all.frame.max() == 20


@test
def checker_passes_good_exports():
    T = scenario()
    R = CK.check(write_mot(T, f"{TMP}/ok_mot.zip"), write_xml(T, f"{TMP}/ok_cvat.zip"), say=quiet)
    assert R["pass"] and R["frame_shift"] == 1 and R["ticks"] == {0: [14, 15]}, R


@test
def an_export_of_a_picture_task_has_no_size():
    """CVAT names the picture size only for tasks made from a video. The size then comes from the frames."""
    T = scenario()
    xml = write_xml(T, f"{TMP}/p_cvat.zip", picture_size=False)
    R = CK.check(write_mot(T, f"{TMP}/p_mot.zip"), xml, say=quiet)
    assert R["pass"] and R["size"] is None, R
    assert CK.check(f"{TMP}/p_mot.zip", write_xml(T, f"{TMP}/p2_cvat.zip"), say=quiet)["size"] == (1920, 1080)
    b, m = CV.read_cvat_video(xml)
    assert (m["width"], m["height"]) == (0, 0), m
    q = CV.to_sequence(b, CV.fill_size(m, (1440, 1080)), "clip", 10.0)
    assert (q.width, q.height) == (1440, 1080), (q.width, q.height)
    _, m = CV.read_cvat_video(f"{TMP}/p2_cvat.zip")
    assert CV.fill_size(m, (1920, 1080)) == m == CV.fill_size(m)
    try:
        CV.fill_size(m, (1440, 1080))
    except ValueError:
        return
    raise AssertionError("an export and frames of different sizes were accepted")


@test
def turned_boxes_and_deleted_frames_are_found():
    """Both are read without a word by read_cvat_video, so the tools ask export_problems first."""
    T = scenario()
    T[2][1].append((15, 1500, 700, 1560, 760, False, False, True, False))           # the car comes back after Outside ...
    T[2][1].extend((f, 1500, 700, 1560, 760, False, False, False, False) for f in range(16, 20))  # ... and stays
    good = write_xml(T, f"{TMP}/e_cvat.zip")
    assert CV.export_problems(good) == [], CV.export_problems(good)
    xml = zipfile.ZipFile(good).read("annotations.xml").decode()

    def changed(name, new):
        with zipfile.ZipFile(f"{TMP}/{name}.zip", "w") as z:
            z.writestr("annotations.xml", new)
        return CV.export_problems(f"{TMP}/{name}.zip")

    first = '<box frame="0" keyframe="1" outside="0" occluded="0" xtl="100.00"'
    assert xml.count(first) == 1
    p = changed("turned", xml.replace(first, first.replace("<box", '<box rotation="20.00"')))
    assert len(p) == 1 and "two-wheeler" in p[0] and "x 120, y 530" in p[0] and "(1 frames)" in p[0], p
    assert changed("whole_turn", xml.replace(first, first.replace("<box", '<box rotation="360.00"'))) == []
    for frames in ((12,), (18, 19), (9, 10)):                    # in the middle, at the end, and where the car goes Outside
        x = xml
        for f in frames:
            x = re.sub(rf'<box frame="{f}" .*?</box>', "", x)
        p = changed("deleted", x)
        assert len(p) == 1 and f"on frames {', '.join(map(str, frames))}," in p[0], (frames, p)


@test
def checker_catches_missing_hidden_rows():
    T = scenario()
    R = CK.check(write_mot(T, f"{TMP}/h_mot.zip", drop=lambda t, f: t == 0 and 8 <= f <= 11),
                 write_xml(T, f"{TMP}/h_cvat.zip"), say=quiet)
    assert not R["hidden"] and not R["pass"], R


@test
def checker_rows_after_outside():
    T = scenario()
    R = CK.check(write_mot(T, f"{TMP}/o_mot.zip", after_outside=True), write_xml(T, f"{TMP}/o_cvat.zip"), say=quiet)
    assert not R["outside"] and not R["pass"], R
    R = CK.check(write_mot(T, f"{TMP}/o2_mot.zip", after_outside=True, flag_after=0), write_xml(T, f"{TMP}/o2_cvat.zip"),
                 say=quiet)
    assert R["outside"] and R["pass"], R                              # flagged rows are acceptable


@test
def checker_catches_label_problems():
    T = scenario()
    bad = [("two wheeler" if l == "two-wheeler" else l) for l in CV.LABELS]
    R = CK.check(write_mot(T, f"{TMP}/l_mot.zip"), write_xml(T, f"{TMP}/l_cvat.zip", labels=bad), say=quiet)
    assert not R["labels"] and not R["pass"], R
    R = CK.check(write_mot(T, f"{TMP}/l2_mot.zip"), write_xml(T, f"{TMP}/l2_cvat.zip", attr=False), say=quiet)
    assert not R["labels"], R


@test
def checker_catches_swapped_ids():
    T = scenario()
    T2 = {0: T[1], 1: T[0], 2: T[2], 3: T[3]}                        # MOT gives the two crossing tracks swapped IDs
    R = CK.check(write_mot(T2, f"{TMP}/s_mot.zip"), write_xml(T, f"{TMP}/s_cvat.zip"), say=quiet)
    assert R["tracks"] and R["pass"], R                               # matched by boxes, so still one-to-one
    T3 = {0: ("two-wheeler", T[0][1][:10]), 1: T[1], 2: T[2], 3: T[3], 4: ("two-wheeler", T[0][1][10:])}
    R = CK.check(write_mot(T3, f"{TMP}/s2_mot.zip"), write_xml(T, f"{TMP}/s2_cvat.zip"), say=quiet)
    assert not R["tracks"] and not R["pass"], R                       # one CVAT track split over two MOT IDs


if __name__ == "__main__":
    for n, r in results:
        print(f"{n:40s} {r}")
    ok = all(r == "PASS" for _, r in results)
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)
