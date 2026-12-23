"""
tools/test_agreement.py - tests of tools/agreement.py on the made-up clip in tools/cvat_fixtures.py.
The TrackEval tests need the pinned TrackEval in data/ext/TrackEval and are skipped without it.

    python tools/test_agreement.py
"""
import os, sys, csv, json, tempfile, shutil

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import agreement as AG                          # noqa: E402
import occluder_sheet as OS                     # noqa: E402
from cvat_fixtures import scenario, write_xml   # noqa: E402

TMP = tempfile.mkdtemp(prefix="p23_agreement_test_")
HAVE_TE = os.path.isdir(os.path.join(ROOT, "data", "ext", "TrackEval"))
results = []
nan = float("nan")


def test(fn=None, trackeval=False):
    def run(f):
        if trackeval and not HAVE_TE:
            results.append((f.__name__, "SKIP (no data/ext/TrackEval)")); return f
        try:
            f(); results.append((f.__name__, "PASS"))
        except (Exception, SystemExit) as e:
            results.append((f.__name__, f"FAIL {e!r}"[:400]))
        return f
    return run(fn) if fn else run


A = write_xml(scenario(), os.path.join(TMP, "A_cvat.zip"))


def export_of(T, name, **kw):
    return write_xml(T, os.path.join(TMP, name), **kw)


@test
def test_kappa_and_wilson_by_hand():
    k = AG.kappa(["o", "o", "o", "n", "b"], ["o", "o", "n", "n", "b"])
    assert abs(k - 0.6875) < 1e-12, k                  # po 0.8, pe 0.36
    assert AG.kappa(["o", "n"], ["o", "n"]) == 1.0
    assert AG.kappa(["x"] * 5, ["x"] * 5) != AG.kappa(["x"] * 5, ["x"] * 5)    # NaN: one label only
    lo, hi = AG.wilson(15, 30)
    assert abs(lo - 0.3315) < 1e-3 and abs(hi - 0.6685) < 1e-3, (lo, hi)
    assert AG.norm(" 2.0 ") == "2" and AG.norm(" Scene ") == "scene" and AG.norm("Not  hidden") == "not hidden"


@test(trackeval=True)
def test_identical_annotations_score_100():
    r = AG.box_agreement(A, A, "T")
    t = r["trackeval"]
    assert min(t["HOTA"], t["MOTA"], t["IDF1"]) > 99.999 and t["IDSW"] == 0, t
    assert r["frames"] == [1, 30] and r["objects"] == {"A": 4, "B": 4}, (r["frames"], r["objects"])  # 2 in the ignore region
    assert r["label_same_per_object"]["share"] == 1.0
    assert r["scene_hidden"]["kappa"] == 1.0 and r["scene_hidden"]["counts"]["both"] == 3


@test(trackeval=True)
def test_split_track_lowers_idf1_not_deta():
    T = scenario()
    lab, bs = T[0]
    T[0] = (lab, bs[:20] + [bs[20][:5] + (True, False)])      # Outside after the split, as CVAT writes it
    T[7] = (lab, [b for b in bs if b[0] >= 20])         # B did not merge the two-wheeler's two pieces
    t = AG.box_agreement(A, export_of(T, "B_split.zip"), "T")["trackeval"]
    assert t["IDSW"] == 1 and t["IDF1"] < 100 and t["MOTA"] < 100 and t["DetA"] > 99.999, t


@test(trackeval=True)
def test_label_disagreement_is_found():
    T = scenario()
    T[2] = ("lcv", T[2][1])
    r = AG.box_agreement(A, export_of(T, "B_label.zip"), "T")
    s = r["label_same_per_object"]
    assert (s["agree"], s["n"]) == (3, 4), s
    assert r["label_differences"] == [dict(A="car", B="lcv", objects=1)], r["label_differences"]


@test(trackeval=True)
def test_scene_hidden_disagreement():
    T = scenario()
    T[2] = (T[2][0], [b[:6] + (b[0] == 5,) for b in T[2][1]])    # B ticked only CVAT frame 5 of 5-7
    s = AG.box_agreement(A, export_of(T, "B_scene.zip"), "T")["scene_hidden"]
    c = s["counts"]
    assert (c["both"], c["A only"], c["B only"]) == (1, 2, 0), c
    n = sum(c.values()); po = (c["both"] + c["neither"]) / n
    pe = (3 * 1 + (n - 3) * (n - 1)) / n ** 2
    assert abs(s["kappa"] - (po - pe) / (1 - pe)) < 1e-12 and 0 < s["kappa"] < 1, s


@test(trackeval=True)
def test_frame_range_and_offset():
    T = {k: (lab, [(b[0] - 10,) + b[1:] for b in bs if 10 <= b[0] <= 19]) for k, (lab, bs) in scenario().items()}
    B = export_of(T, "B_part.zip", frames=range(10), size=10)      # B's task starts at our frame 11
    r = AG.box_agreement(A, B, "T", b_offset=10)
    assert r["frames"] == [11, 20], r["frames"]
    assert r["trackeval"]["HOTA"] > 99.999 and r["trackeval"]["IDSW"] == 0, r["trackeval"]


def sheet(path, rows, export=OS.export_code(A)):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=OS.COLUMNS); w.writeheader()
        for ev, tr, f0, f1, verdict, occ in rows:
            w.writerow({c: "" for c in OS.COLUMNS} | dict(event=ev, track=tr, first_frame=f0, last_frame=f1,
                                                         verdict=verdict, occluder_id=occ, export=export))
    return path


SA = sheet(os.path.join(TMP, "A_events.csv"), [
    ("E001", 3, 6, 8, "occlusion", "scene"), ("E002", 1, 13, 20, "occlusion", " 2.0 "),
    ("E003", 9, 1, 2, "occlusion", "4"), ("E004", 9, 5, 6, "not hidden", ""), ("E005", 9, 8, 9, "box error", "")])
SB = sheet(os.path.join(TMP, "B_events.csv"), [
    ("E001", 3, 6, 8, "Occlusion", "Scene"), ("E002", 1, 13, 20, "occlusion", "6"),
    ("E003", 9, 1, 2, "not hidden", ""), ("E004", 9, 5, 6, "not hidden", ""), ("E005", 9, 8, 9, "box error", "")])


@test
def test_occluder_agreement():
    r = AG.occluder_agreement(SA, SB, A, "T")
    assert r["rows"]["compared"] == 5 and not r["unexpected_verdicts"], r["rows"]
    v = r["verdict"]
    assert (v["same"]["agree"], v["same"]["n"]) == (4, 5) and abs(v["kappa"] - 0.6875) < 1e-12, v
    o = r["occluder_id"]
    assert (o["same"]["agree"], o["same"]["n"]) == (1, 2) and o["differences"] == [dict(event="E002", A="2", B="6")], o
    lab = r["occluder_label"]                           # scene/scene, bus/truck
    assert (lab["same"]["agree"], lab["same"]["n"]) == (1, 2) and abs(lab["kappa"] - 1 / 3) < 1e-12, lab
    a, b = r["versus_code"]["A"], r["versus_code"]["B"]  # the code says scene for E001, the bus (2) for E002
    assert (a["same"]["agree"], a["same"]["n"], a["not_in_export"]) == (2, 2, 1), a
    assert (b["same"]["agree"], b["same"]["n"]) == (1, 2) and b["same_label"]["agree"] == 1, b


@test
def test_a_sheet_from_another_export_stops_the_comparison():
    rows = [("E001", 3, 6, 8, "occlusion", "scene"), ("E002", 1, 13, 20, "occlusion", "3")]
    other = sheet(os.path.join(TMP, "C_events.csv"), rows, export="x0123456789ab")
    for pair in ((SA, other), (other, SB)):
        try:
            AG.occluder_agreement(*pair, A, "T")
        except SystemExit as e:
            assert "C_events.csv: 2 of 2 rows were not made from" in str(e), e
        else:
            raise AssertionError("did not stop")


@test
def test_two_empty_occluders_are_not_an_agreement():
    empty = sheet(os.path.join(TMP, "D_events.csv"), [("E001", 3, 6, 8, "occlusion", "scene"), ("E002", 1, 13, 20, "occlusion", " ")])
    for pair in ((empty, empty), (SA, empty)):
        try:
            AG.occluder_agreement(*pair, A, "T")
        except SystemExit as e:
            assert "D_events.csv: 1 'occlusion' rows name no occluder" in str(e), e
        else:
            raise AssertionError("did not stop")


@test
def test_command_line_writes_json():
    out = os.path.join(TMP, "occ.json")
    AG.main(["occluders", SA, SB, "--cvat", A, "--clip", "T", "--out", out])
    assert json.load(open(out))["verdict"]["same"]["n"] == 5
    if HAVE_TE:
        out = os.path.join(TMP, "boxes.json")
        AG.main(["boxes", A, A, "--clip", "T", "--out", out])
        assert json.load(open(out))["trackeval"]["IDSW"] == 0


if __name__ == "__main__":
    for n, s in results:
        print(f"{s[:4]}  {n}" + ("" if s in ("PASS",) or s.startswith("SKIP") else f"\n      {s}"))
    print(f"{sum(s == 'PASS' for _, s in results)}/{len(results)} passed")
    shutil.rmtree(TMP, ignore_errors=True)
    sys.exit(0 if all(s == "PASS" or s.startswith("SKIP") for _, s in results) else 1)
