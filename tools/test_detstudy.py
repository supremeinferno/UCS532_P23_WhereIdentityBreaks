"""
tools/test_detstudy.py - tests of p23/detstudy.py on synthetic boxes (no detector, no data, no network).

    python tools/test_detstudy.py
"""
import os, sys
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from p23 import core as C, detstudy as DS

P = dict(min_conf=0.05, conf=0.25, rider_conf=0.25, match_iou=0.5, near_mult=1.0, vis_edges=[0.25, 0.9],
         rider_min_overlap=0.5, rider_below=0.1, min_boxes_per_video=50, min_cell_boxes=200, min_cell_videos=3,
         alpha=0.05, precision_margin=0.05, n_boot=2000, seed=0)
GTG = dict(tw=["bike", "motorbike"], big=["bus_small"], person=["person"], skip=["pm"])
DETG = dict(tw=["bicycle", "motorcycle"], person=["person"])
results = []


def test(fn):
    try:
        fn(); results.append((fn.__name__, "PASS"))
    except Exception as e:
        results.append((fn.__name__, f"FAIL {e!r}"[:400]))
    return fn


def xywh(b):
    return [b[0], b[1], b[2] - b[0], b[3] - b[1]]


@test
def gap_matrix():
    g = DS.gap_matrix([[0, 0, 10, 10]], [[5, 5, 20, 20], [20, 0, 30, 10], [13, 14, 20, 20], [0, 0, 1, 1]])
    assert np.allclose(g, [[0, 10, 5, 0]]), g
    assert DS.gap_matrix([[0, 0, 1, 1]], np.zeros((0, 4))).shape == (1, 0)


@test
def join_riders_rules():
    bike = [[100, 200, 140, 240]]
    rider = [105, 170, 135, 225]          # above, overlapping, feet inside the bike box -> joined
    beside = [150, 170, 180, 240]         # no horizontal overlap
    behind = [105, 120, 135, 195]         # bottom edge above the bike's top
    below = [105, 210, 135, 260]          # top edge not above the bike's top
    j = DS.join_riders(bike, [rider, beside, behind, below])
    assert np.allclose(j, [[100, 170, 140, 240]]), j
    assert np.allclose(DS.join_riders(bike, np.zeros((0, 4))), bike)


@test
def join_riders_shared_and_pillion():
    bikes = [[100, 200, 140, 240], [130, 200, 170, 240]]
    p = [[125, 170, 155, 225]]            # fits both (15 px and 25 px overlap): rides bike 1, the larger
    j = DS.join_riders(bikes, p)
    assert np.allclose(j[0], bikes[0]) and np.allclose(j[1], [125, 170, 170, 240]), j
    two = DS.join_riders([[100, 200, 140, 240]], [[102, 170, 122, 225], [118, 160, 138, 230]])
    assert np.allclose(two, [[100, 160, 140, 240]]), two


@test
def pair_score_conventions():
    gt_bare = np.array([[100, 210, 140, 240.]]); gt_join = DS.join_riders(gt_bare, [[105, 150, 135, 225]])
    det_with_rider = np.array([[100, 150, 140, 240.]])
    assert C.iou_matrix(det_with_rider, gt_bare)[0, 0] < 0.5
    assert DS.pair_score(det_with_rider, det_with_rider, gt_bare, gt_join)[0, 0] == 1.0
    # the other way: GT includes the rider, the detector boxes the vehicle and the person apart
    det_bare = np.array([[100, 210, 140, 240.]]); det_join = DS.join_riders(det_bare, [[105, 150, 135, 225]])
    assert DS.pair_score(det_bare, det_join, det_with_rider, det_with_rider)[0, 0] == 1.0


@test
def ids_for_names():
    names = {7: "Two-wheeler", 11: "bicycle", 1: "person", 3: "two_wheeler_x"}
    assert DS.ids_for(names, ["two wheeler", "Bicycle"]) == {7, 11}


def make_seq():
    names = {1: "person", 2: "bus_small", 7: "bike", 8: "motorbike", 14: "pm"}
    rows = []
    for f in (1, 2):
        dx = 2 * (f - 1)
        rows += [[f, 1, *xywh([600 + dx, 300, 640 + dx, 340]), 1, 7, 1],     # bike, visible, far
                 [f, 2, *xywh([300 + dx, 300, 340 + dx, 340]), 1, 8, 1],     # motorbike, half hidden by the bus
                 [f, 3, *xywh([320, 250, 500, 360]), 1, 2, 1],               # bus in front (lower bottom edge)
                 [f, 4, *xywh([800, 300, 830, 340]), 1, 14, 1],              # pm: not scored either way
                 [f, 5, *xywh([1700, 300, 1740, 340]), 1, 7, 1]]             # bike inside the ignore region
    g = pd.DataFrame(rows, columns=C.GT_COLS)
    ign = pd.DataFrame([[f, 1600, 0, 320, 1080] for f in (1, 2)], columns=["frame", "x", "y", "w", "h"])
    q = C.Sequence("v", g.copy(), g.copy(), 2, 30.0, 1920, 1080, None, "", names, False, 0, ign)
    C.add_occlusion(q)
    return q


def dets(rows):
    return pd.DataFrame([[f, *xywh(b), c, k] for f, b, c, k in rows], columns=["frame", "x", "y", "w", "h", "conf", "cls"])


@test
def evaluate_labels_and_cells():
    q = make_seq()
    d = dets([(1, [600, 300, 640, 340], 0.9, "bicycle"),        # matches bike 1
              (1, [601, 300, 641, 340], 0.8, "motorcycle"),     # duplicate on bike 1 -> fp
              (1, [300, 300, 340, 340], 0.3, "motorcycle"),     # matches motorbike 2
              (1, [800, 300, 830, 340], 0.6, "bicycle"),        # on the pm -> ignored
              (1, [1700, 300, 1740, 340], 0.7, "bicycle"),      # in the ignore region -> ignored
              (1, [50, 50, 90, 90], 0.1, "bicycle"),            # nothing there -> fp
              (1, [600, 200, 640, 300], 0.95, "car"),           # not a two-wheeler class: not scored
              (2, [602, 300, 642, 340], 0.04, "bicycle")])      # below min_conf: dropped
    G, D = DS.evaluate(q, d, GTG, DETG, P)
    assert len(G) == 4 and set(G.id) == {1, 2} and G.ev.all(), G
    g1 = G[(G.frame == 1)].set_index("id")
    assert g1.loc[1, "hit"] == 0.9 and g1.loc[2, "hit"] == 0.3, g1
    assert G[G.frame == 2].hit.isna().all()
    assert sorted(D.label) == sorted(["tp", "fp", "tp", "ignored", "ignored", "fp"]), D
    G = DS.add_cells(G, P)
    r1, r2 = G[(G.frame == 1) & (G.id == 1)].iloc[0], G[(G.frame == 1) & (G.id == 2)].iloc[0]
    assert (r1.vis, r1.near) == ("visible", "far"), r1
    assert abs(r2.occ - 0.5) < 1e-9 and (r2.vis, r2.near) == ("partly", "near"), r2
    assert DS.precision(D, 0.25) == 2 / 3 and DS.precision(D, 0.05) == 2 / 4


@test
def evaluate_greedy_order_and_frames():
    q = make_seq()
    d = dets([(1, [600, 300, 640, 340], 0.5, "bicycle"),        # perfect box, lower score
              (1, [596, 296, 640, 344], 0.9, "bicycle")])       # rougher box, higher score: takes the bike
    G, D = DS.evaluate(q, d, GTG, DETG, P, frames=[1])
    assert set(G.frame) == {1, 2} and set(G[G.ev].frame) == {1} and G[~G.ev].hit.isna().all(), G
    assert G[G.frame == 1].set_index("id").loc[1, "hit"] == 0.9
    assert list(D.sort_values("conf").label) == ["fp", "tp"]


@test
def evaluate_detector_rider_join():
    # GT box includes the rider (our Indian labels); the detector boxes the vehicle and the person apart
    names = {1: "person", 2: "bus_small", 7: "bike"}
    g = pd.DataFrame([[1, 1, *xywh([600, 250, 640, 340]), 1, 7, 1]], columns=C.GT_COLS)
    q = C.Sequence("v2", g.copy(), g.copy(), 1, 30.0, 1920, 1080, None, "", names, False, 0, None)
    C.add_occlusion(q)
    veh = (1, [600, 318, 640, 340], 0.9, "motorcycle")          # IoU with the GT box alone: 880/3600 = 0.24
    G, D = DS.evaluate(q, dets([veh, (1, [605, 250, 635, 335], 0.9, "person")]), GTG, DETG, P)
    assert G.hit.iloc[0] == 0.9 and list(D.label) == ["tp"], (G, D)
    G, D = DS.evaluate(q, dets([veh, (1, [605, 250, 635, 335], 0.9, "person")]), GTG, dict(DETG, person=[]), P)
    assert np.isnan(G.hit.iloc[0]) and list(D.label) == ["fp"], (G, D)
    G, D = DS.evaluate(q, dets([veh, (1, [605, 250, 635, 335], 0.2, "person")]), GTG, DETG, P)   # below rider_conf
    assert np.isnan(G.hit.iloc[0]), G


@test
def evaluate_missing_classes_stops():
    q = make_seq()
    try:
        DS.evaluate(q, dets([]), dict(GTG, tw=["two-wheeler"]), DETG, P)
    except ValueError:
        return
    raise AssertionError("no error")


def boxes(spec):
    """spec: video -> (n, recall_a, recall_b); hits are 0.9 when found, NaN otherwise."""
    rows = []
    for v, (n, ra, rb) in spec.items():
        for i in range(n):
            rows.append(dict(video=v, id=i % 7, ev=True, hit_A=0.9 if i < round(ra * n) else np.nan,
                             hit_B=0.9 if i < round(rb * n) else np.nan))
    return pd.DataFrame(rows)


@test
def paired_and_decide():
    B = boxes({"a": (100, 0.8, 0.5), "b": (100, 0.6, 0.4), "c": (100, 0.9, 0.7), "d": (10, 0.0, 1.0)})
    r = DS.paired(B, "A", "B", np.ones(len(B), bool), 0.25, P)
    assert r["videos"] == 3 and r["boxes"] == 300 and r["videos_a_higher"] == 3, r
    assert abs(r["diff"] - (230 - 160) / 300) < 1e-9 and abs(r["sign_p"] - 0.25) < 1e-9, r
    assert r["testable"] and DS.decide(r, 0.8, 0.8, P) == "no clear difference"
    B7 = boxes({v: (100, 0.8, 0.5) for v in "abcdefg"})
    r7 = DS.paired(B7, "A", "B", np.ones(len(B7), bool), 0.25, P)
    assert r7["sign_p"] < 0.05 and r7["ci_videos"][0] > 0, r7
    assert DS.decide(r7, 0.80, 0.84, P) == "a higher"
    assert DS.decide(r7, 0.70, 0.80, P).startswith("a higher recall but clearly lower precision")
    small = DS.paired(B7, "A", "B", (B7.video.isin(["a", "b"])).to_numpy(), 0.25, P)
    assert not small["testable"] and DS.decide(small, 0.8, 0.8, P).startswith("too few")


@test
def equal_precision():
    DA = pd.DataFrame(dict(conf=[0.9, 0.8, 0.3, 0.27, 0.2], label=["tp", "tp", "fp", "tp", "fp"]))
    DB = pd.DataFrame(dict(conf=[0.9, 0.7, 0.6, 0.3], label=["tp", "tp", "tp", "tp"]))
    target, th = DS.equal_precision_thresholds({"A": DA, "B": DB}, P)
    assert target == 0.75 and abs(th["A"] - 0.21) < 1e-9 and th["B"] == 0.05, (target, th)
    DA2 = pd.DataFrame(dict(conf=[0.9, 0.3, 0.27, 0.26], label=["tp", "fp", "fp", "fp"]))
    target, th = DS.equal_precision_thresholds({"A": DA2, "B": DB}, P)
    assert target == 0.25 and th["A"] == 0.05 and th["B"] == 0.05, (target, th)


def gap_boxes(spec):
    """spec: video -> list of (near, n, recall_A, recall_B); boxes visible."""
    rows = []
    for v, parts in spec.items():
        for near, n, ra, rb in parts:
            for i in range(n):
                rows.append(dict(video=v, id=i % 5, vis="visible", near=near, ev=True,
                                 hit_A=0.9 if i < round(ra * n) else np.nan, hit_B=0.9 if i < round(rb * n) else np.nan))
    return pd.DataFrame(rows)


@test
def near_far_gap_and_interaction():
    spec = {v: [("near", 60, 0.5, 0.7), ("far", 100, 0.9, 0.8)] for v in "abc"}
    spec["d"] = [("near", 10, 0.0, 0.0), ("far", 100, 1.0, 1.0)]          # too few near boxes: left out
    r = DS.near_far_gap(gap_boxes(spec), ["A", "B"], ["visible"], 0.25, P)
    assert r["videos"] == 3 and r["boxes_near"] == 180 and r["boxes_far"] == 300, r
    assert abs(r["A"]["gap"] - 0.4) < 1e-9 and abs(r["B"]["gap"] - 0.1) < 1e-9, r
    assert abs(r["gap_difference"]["value"] - 0.3) < 1e-9 and r["gap_difference"]["videos_positive"] == 3
    assert r["A"]["ci_videos"] == [0.4, 0.4] or np.allclose(r["A"]["ci_videos"], [0.4, 0.4]), r["A"]
    assert not r["testable"] or r["boxes_near"] >= 200
    r2 = DS.near_far_gap(gap_boxes(spec), ["A", "B"], ["partly"], 0.25, P)
    assert r2["videos"] == 0 and not r2["testable"]


@test
def recall_by_table():
    B = gap_boxes({"a": [("near", 10, 0.5, 0.2), ("far", 10, 1.0, 0.6)]})
    T = DS.recall_by(B, ["A", "B"], ["near"], 0.25).set_index("near")
    assert T.loc["near", "recall_A"] == 0.5 and T.loc["far", "recall_B"] == 0.6 and T.loc["far", "boxes"] == 10, T


@test
def near_measured_on_joined_box():
    names = {1: "person", 2: "bus_small", 7: "bike"}
    g = pd.DataFrame([[1, 1, *xywh([600, 300, 640, 340]), 1, 7, 1],        # bare bike, height 40
                      [1, 2, *xywh([605, 250, 635, 335]), 1, 1, 1],        # its rider: joined box height 90
                      [1, 3, *xywh([700, 250, 900, 360]), 1, 2, 1]],       # bus 60 px to the right
                     columns=C.GT_COLS)
    q = C.Sequence("j", g.copy(), g.copy(), 1, 30.0, 1920, 1080, None, "", names, False, 0, None)
    C.add_occlusion(q)
    G = DS.add_cells(DS.evaluate(q, dets([]), GTG, DETG, P)[0], P)
    r = G.iloc[0]
    assert (r.h, r.gap, r.near) == (90.0, 60.0, "near"), r          # bare box: 60 > 40 would be far
    G2 = DS.add_cells(DS.evaluate(q, dets([]), dict(GTG, person=[]), DETG, P)[0], P)
    assert (G2.iloc[0].h, G2.iloc[0].near) == (40.0, "far"), G2


@test
def minimum_sizes_use_every_frame():
    B = boxes({v: (100, 0.8, 0.5) for v in "abc"})
    B["ev"] = B.index % 4 == 0                       # only every 4th box evaluated: 25 per video
    r = DS.paired(B, "A", "B", np.ones(len(B), bool), 0.25, P)
    assert r["videos"] == 3 and r["boxes_all_frames"] == 300 and r["boxes"] == 75 and r["testable"], r
    G = gap_boxes({v: [("near", 60, 0.5, 0.7), ("far", 100, 0.9, 0.8)] for v in "abcd"})
    G["ev"] = G.index % 3 == 0
    r = DS.near_far_gap(G, ["A", "B"], ["visible"], 0.25, P)
    assert r["videos"] == 4 and r["boxes_near_all_frames"] == 240 and r["boxes_near"] == 80 and r["testable"], r
    assert DS.recall_by(G, ["A"], ["video"], 0.25).boxes.sum() == G.ev.sum()


if __name__ == "__main__":
    for n, r in results:
        print(f"{n:38s} {r}")
    ok = all(r == "PASS" for _, r in results)
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)
