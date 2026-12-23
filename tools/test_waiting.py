"""
tools/test_waiting.py - tests of our tracker (p23/waiting.py) and of tools/waiting_test.py on made-up scenes.

    python tools/test_waiting.py
"""
import os, sys
import numpy as np
import pandas as pd

sys.modules["huggingface_hub"] = None
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from p23 import core as C, look as K, waiting as W           # noqa: E402
import waiting_test as T                                     # noqa: E402

C.setup_public_code(os.path.join(ROOT, "data/ext"))
SIZE, FPS = (1080, 1920), 30
# a hand-made rule: same road user if closer than about one box size
NEAR = dict(mean=[0] * 8, sd=[1] * 8, weights=[0, -10, 0, 0, 0, 0, 0, 0], bias=10, default=[0] * 8)
RULE = dict(small=NEAR, vehicle=NEAR)
results = []


def test(fn):
    try:
        fn(); results.append((fn.__name__, "PASS"))
    except BaseException as e:
        results.append((fn.__name__, f"FAIL {e!r}"[:400]))
    return fn


def scene(hidden=range(60, 120), n=200, others=0, seed=0):
    """A person walks right (3 px per frame) and is not detected while a bus hides them. Others stand around."""
    rng = np.random.default_rng(seed)
    d = {}
    for f in range(1, n + 1):
        r = [[700, 300, 1100, 640, 0.9, 5]]
        if f not in hidden:
            r.append([500 + 3 * f, 500, 540 + 3 * f, 600, 0.8, 0])
        for k in range(others):
            x = 100 + 150 * k
            r.append([x, 800, x + 40, 900, float(rng.uniform(0.2, 0.95)), 0])
        d[f] = np.array(r, float)
        d[f][:, :4] += rng.normal(0, 0.5, (len(r), 4))
    return d


def ids(trk, d, f, row=1):
    """ID that the tracker shows on detection `row` of frame f, or None."""
    t = trk[trk[:, 0] == f]
    hit = np.abs(t[:, 2:4] - d[f][row, :2]).max(1) < 1
    return int(t[hit][0, 1]) if hit.any() else None


@test
def without_our_parts_it_is_the_public_tracker():
    from pubcode.ocsort import ocsort as O
    for low, thr in ((False, 0.5), (False, 0.3), (True, 0.5)):
        d = scene(others=6)
        a = C.run_ocsort({f: x[:, :5] for f, x in d.items()}, 1, 200, 90, thr, size=SIZE)
        if low:                                           # the official code with its option for low-score boxes
            t = O.OCSort(det_thresh=thr, max_age=90, min_hits=3, iou_threshold=0.3, delta_t=3, inertia=0.2, use_byte=True)
            b = [np.c_[np.full(len(x), f), x[:, 4], x[:, :2], x[:, 2:4] - x[:, :2], np.ones(len(x))]
                 for f in d for x in [t.update(d[f][:, :5].copy(), SIZE, SIZE)] if len(x)]
            assert len(np.concatenate(b)) > len(a)
            a = np.concatenate(b)
        b, _ = W.run(d, 1, 200, FPS, SIZE, life=90, det_thresh=thr, low_boxes=low, at_once=False)
        key = lambda t: t[np.lexsort((t[:, 2], t[:, 0]))]
        a, b = key(a), key(b)
        assert a.shape == b.shape and np.allclose(a[:, 2:6], b[:, 2:6])
        assert len(set(zip(a[:, 1], b[:, 1]))) == len(set(a[:, 1])) == len(set(b[:, 1]))       # the same tracks, other numbers


@test
def a_hidden_person_keeps_the_id():
    d = scene()
    plain, _ = W.run(d, 1, 200, FPS, SIZE, life=30)
    ours, t = W.run(d, 1, 200, FPS, SIZE, life=30, rule=RULE)
    assert ids(plain, d, 50) != ids(plain, d, 150)
    assert ids(ours, d, 50) == ids(ours, d, 150) is not None and len(t.links) == 1


@test
def a_stranger_far_away_gets_a_new_id():
    d = scene()
    for f in range(120, 201):
        d[f][1, :4] += [400, 0, 400, 0]
    ours, t = W.run(d, 1, 200, FPS, SIZE, life=30, rule=RULE)
    assert not t.links and ids(ours, d, 50) != ids(ours, d, 150)


@test
def an_id_is_never_on_two_boxes_and_never_taken_from_someone_in_view():
    for seed in range(5):
        d = scene(others=8, seed=seed)
        ours, t = W.run(d, 1, 200, FPS, SIZE, life=10, det_thresh=0.6, rule=RULE)
        assert len(ours) == len({(f, i) for f, i in ours[:, :2]})
        for frame, i, last, first in t.links:
            assert last < first <= frame
            f = ours[ours[:, 1] == i, 0]
            assert not ((f > last) & (f < frame)).any()


@test
def a_known_track_is_shown_at_once():
    d = scene(hidden=(60, 61))
    slow, _ = W.run(d, 1, 200, FPS, SIZE, at_once=False)
    fast, _ = W.run(d, 1, 200, FPS, SIZE)
    assert ids(slow, d, 62) is None and ids(fast, d, 62) == ids(fast, d, 50) is not None


@test
def it_never_looks_ahead():
    d = scene(others=5)
    a, _ = W.run(d, 1, 200, FPS, SIZE, life=30, rule=RULE)
    b, _ = W.run({f: x for f, x in d.items() if f <= 140}, 1, 140, FPS, SIZE, life=30, rule=RULE)
    assert np.array_equal(a[a[:, 0] <= 140], b)


@test
def it_works_on_top_of_another_tracker():
    d = scene(others=4)
    host = C.run_byte({f: x[:, :5] for f, x in d.items()}, 1, 200, FPS, 30, size=SIZE)
    ours, w = W.on_top(host, d, FPS, rule=RULE)
    same = W.on_top(host, d, FPS)[0]
    near = lambda t, f: int(t[(t[:, 0] == f)][np.abs(t[t[:, 0] == f][:, 2:4] - d[f][1, :2]).sum(1).argmin(), 1])
    assert near(host, 50) != near(host, 150) and near(ours, 50) == near(ours, 150)
    assert np.array_equal(ours[:, 2:], host[:, 2:]) and len(ours) == len({(f, i) for f, i in ours[:, :2]})
    assert len(set(zip(host[:, 1], same[:, 1]))) == len(set(host[:, 1])) == len(set(same[:, 1]))      # no rule: only new numbers


@test
def far_late_or_resized_is_not_compared():
    def known(f, x, h=100):
        k = W.Known()
        for i in range(5):
            k.add(f + i, np.array([x, 500, x + 40, 500 + h], float), 0, 0.9)
        return k
    old = known(1, 100)
    assert W.compare(old, known(50, 150), FPS) is not None
    assert W.compare(old, known(50, 1000), FPS) is None
    assert W.compare(old, known(400, 100), FPS) is None
    assert W.compare(old, known(50, 100, 450), FPS) is None
    x = W.compare(old, known(50, 200), FPS)
    assert abs(x[1] - 1.0) < 1e-6 and abs(x[3] - 45 / 30) < 1e-9


@test
def the_rule_learns_what_is_true():
    rng = np.random.default_rng(0)
    P = pd.DataFrame(rng.normal(0, 1, (2000, 8)), columns=W.FEATURES)
    P["group"] = np.arange(2000) % 2
    P["right"] = P.look * 3 - P.dist * 2 + rng.normal(0, 0.5, 2000) > 1
    P.loc[:50, "look"] = np.nan
    r = T.learn(P)
    for g, k in ((0, "small"), (1, "vehicle")):
        d = P[(P.group == g) & P.look.notna()]
        p = np.array([W.chance(x, r[k]) for x in d[list(W.FEATURES)].values])
        assert ((p > 0.5) == d.right).mean() > 0.9
        assert 0 <= W.chance([0] * 6 + [None, None], r[k]) <= 1


@test
def the_measure_counts_right():
    m = {f: {7: 1} for f in range(1, 50)} | {f: {7: 1} for f in range(80, 90)} | {f: {8: 5} for f in range(1, 40)} | {}
    assert T.before_after(m, 7, 50, 79, 90) == "kept"
    m[80] = {7: 2}
    assert T.before_after(m, 7, 50, 79, 90) == "switched"
    assert T.before_after(m, 7, 50, 60, 10) == "lost"
    assert T.before_after(m, 8, 45, 50, 3) == "untracked"


@test
def identities_given_back_are_judged():
    m = {f: {7: 1, 8: 2} for f in range(1, 50)} | {f: {7: 1, 9: 2} for f in range(80, 100)}
    assert T.judge([(80, 1, 49, 78), (80, 2, 49, 78), (80, 3, 49, 78)], m) == [(80, 1, 49, 78, 7, 7), (80, 2, 49, 78, 8, 9), (80, 3, 49, 78, -1, -1)]


@test
def boxes_of_several_detectors_are_joined():
    b = np.array([[0, 0, 10, 20, .5, 0], [0, 0, 10, 19, .9, 0], [0, 0, 10, 20, .4, 1], [50, 0, 90, 40, .6, 2], [50, 0, 90, 41, .7, 7]], float)
    j = T.join(b)
    assert sorted(j[:, 4]) == [.4, .7, .9]
    g = np.array([[0, 0, 100, 100, .5, 3], [40, 40, 60, 60, .5, 3], [200, 0, 220, 20, .5, 3]], float)
    assert T.no_giants(g).tolist() == g[1:].tolist()


@test
def cut_outs_and_colours():
    im = np.zeros((1080, 1920, 3), np.uint8); im[500:600, 100:140] = (0, 0, 255)
    c = K.cut(im, [100, 500, 140, 600], 0)
    assert c.shape == (256, 128, 3) and K.cut(im, [-50, 0, 2, 100], 0) is None
    a, b = K.colour(c), K.colour(c[:, :, ::-1])
    assert abs(a @ a - 1) < 1e-6 and a @ b < 0.9
    looks = K.Looks(lambda f: im, lambda cuts: np.ones((len(cuts), 4)) / 2)
    f, h = looks([(1, np.array([100, 500, 140, 600.])), (2, np.array([-50, 0, 2, 100.]))], 0)
    assert f.shape == (1, 4) and h.shape == (1, len(a)) and looks([(2, np.array([-50, 0, 2, 100.]))], 0) is None


@test
def the_documents_quote_the_saved_results():
    import json
    import waiting_figure as F
    read = lambda *p: open(os.path.join(ROOT, *p), encoding="utf-8").read()
    J = json.loads(read("runs/v2/waiting/results.json"))
    E = pd.read_csv(os.path.join(ROOT, "runs/v2/waiting/events.csv.gz"))
    k = E.assign(kept=E.kept_3s == "kept").pivot_table(index=["target", "seq", "gt_id", "start"], columns="arm", values="kept", aggfunc="first")
    count = lambda a, b, t: (int((k.loc[t][a] & ~k.loc[t][b].astype(bool)).sum()), int((~k.loc[t][a].astype(bool) & k.loc[t][b]).sum()))
    pairs = [(b, a) for _, a, b in F.rows(J) if a]
    gain = {t: np.sum([count(b, a, t) for b, a in pairs], axis=0) for t in (True, False)}
    page, doc = read("README.md"), read("docs/v2_tracker_result.md")
    best = J["arms"][J["chosen"]["OC-SORT"]]
    assert f"Ours kept {J['arms'][J['chosen']['ours']]['target_kept'] - best['target_kept']} more than OC-SORT and lost none" in page
    assert count(J["chosen"]["ours"], J["chosen"]["OC-SORT"], True)[1] == 0
    for text in (page, doc):
        assert F.table(J) in text
        assert f"saved {gain[True][0]} identities behind a bus or truck and lost {gain[True][1] or 'none'}" in text
    assert f"saved {gain[False][0]} and lost {gain[False][1]}" in doc
    ours = J["chosen"]["ours"]
    for name, a, _ in F.rows(J)[:-1]:
        x, y = count(ours, a, True)
        assert f"| {name} | {x} | {y} | {J['arms'][a]['target_strict']} |" in doc, (name, x, y)
    A = J["arms"][ours]
    assert F.parts(J) in doc
    assert f"{A['given_back_right']} to the right road user and {A['given_back_wrong']} to a wrong one" in doc
    assert f"ours kept {A['target_strict']} and OC-SORT {J['arms'][J['chosen']['OC-SORT']]['target_strict']}" in page
    assert f"{A['target_untracked']} had no identity" in doc and f"{A['target_switched']} came out with another one" in doc


for n, r in results:
    print(f"{r[:4]}  {n}" + ("" if r == "PASS" else f"  {r}"))
sys.exit(any(r != "PASS" for _, r in results))
