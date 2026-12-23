"""
tools/test_track_own_pairs.py - tests of tools/track_own_pairs.py on made-up outcomes.

    python tools/test_track_own_pairs.py
"""
import os, sys, tempfile
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import track_own_pairs as P                     # noqa: E402

results = []


def test(fn):
    try:
        fn(); results.append((fn.__name__, "PASS"))
    except BaseException as e:
        results.append((fn.__name__, f"FAIL {e!r}"[:400]))
    return fn


def table(runs, life=1.0):
    """runs: {(input, tracker): {clip: one letter per occlusion: k(ept) s(witched) l(ost) u(ntracked)}}; every second
    occlusion of a clip is a target."""
    word = dict(k="kept", s="switched", l="lost", u="untracked")
    return pd.DataFrame([dict(clip=c, input=i, tracker=t, lifetime_s=life, track=n + 1, first=10 * n, last=10 * n + 5,
                              target=n % 2 == 1, outcome=word[x])
                         for (i, t), clips in runs.items() for c, s in clips.items() for n, x in enumerate(s)])


def row(T, **k):
    m = np.logical_and.reduce([T[c] == v for c, v in k.items()])
    assert m.sum() == 1, (k, int(m.sum()))
    return T[m].iloc[0]


@test
def a_pair_is_counted_by_hand():
    T = P.pairs(table({("oracle", "SORT"): {"a": "klku", "b": "ll"}, ("oracle", "OC-SORT"): {"a": "kkuk", "b": "ks"}}))
    r = row(T, a="OC-SORT", b="SORT", events="all")
    # pairs: a1 k/k, a2 k/l, (a3 u, a4 u in SORT left out), b1 k/l, b2 s/l
    assert (r.occlusions, r.pairs, r.untracked_a, r.untracked_b, r.clips) == (6, 4, 1, 1, 2), r
    assert (r.only_a_keeps, r.only_b_keeps) == (2, 0) and np.isclose(r["diff"], 3 / 4 - 1 / 4) and np.isclose(r.p_exact, 0.5), r
    t = row(T, a="OC-SORT", b="SORT", events="target")                  # every second one: a2, a4, b2
    assert (t.occlusions, t.pairs, t.only_a_keeps) == (3, 2, 1), t
    assert r.lo <= r["diff"] <= r.hi


@test
def the_interval_resamples_clips():
    """Ten occlusions of one clip are one draw, not ten: clips that disagree give a wide interval, equal ones none."""
    split = P.pairs(table({("oracle", "SORT"): {"a": "l" * 10, "b": "k" * 10}, ("oracle", "OC-SORT"): {"a": "k" * 10, "b": "k" * 10}}))
    r = row(split, a="OC-SORT", events="all")
    assert np.isclose(r["diff"], 0.5) and r.lo == 0 and r.hi == 1 and r.p_exact < 0.01, r
    same = P.pairs(table({("oracle", "SORT"): {"a": "lk", "b": "lk"}, ("oracle", "OC-SORT"): {"a": "kk", "b": "kk"}}))
    r = row(same, a="OC-SORT", events="all")
    assert r.lo == r.hi == r["diff"] == 0.5, r


@test
def the_comparisons_are_the_fixed_ones():
    names = ["SORT", "ByteTrack", "ByteTrack (exact)", "OC-SORT", "Deep OC-SORT", "Deep OC-SORT (no ReID)", "StrongSORT"]
    T = P.pairs(table({(i, t): {"a": "kl", "b": "lk"} for i in ("oracle", "COCO", "UVH-26") for t in names}))
    T = T[T.events == "all"]
    for i in ("oracle", "COCO", "UVH-26"):
        x = T[T.on == i]
        assert set(zip(x.kind, x.a, x.b)) == {("tracker", t, "SORT") for t in names[1:]} | {
            ("tracker", "OC-SORT", "ByteTrack"), ("tracker", "OC-SORT", "ByteTrack (exact)"),
            ("reid", "Deep OC-SORT", "Deep OC-SORT (no ReID)")}, x
    d = T[T.kind == "detector"]
    assert set(d.on) == set(names) and set(zip(d.a, d.b)) == {("UVH-26", "COCO")}
    assert len(T) == 3 * 9 + 7


@test
def other_lifetimes_and_empty_groups_are_left_out():
    E = pd.concat([table({("oracle", "SORT"): {"a": "l"}, ("oracle", "OC-SORT"): {"a": "k"}}),
                   table({("oracle", "SORT"): {"a": "k"}, ("oracle", "OC-SORT"): {"a": "l"}}, life=3.0)])
    T = P.pairs(E)                                                      # one occlusion, not a target
    r = T.iloc[0]
    assert len(T) == 1 and (r.occlusions, r.only_a_keeps, r.only_b_keeps) == (1, 1, 0), T
    none = P.pairs(table({("oracle", "SORT"): {"a": "u"}, ("oracle", "OC-SORT"): {"a": "k"}}))
    assert none.iloc[0].pairs == 0 and "diff" not in none


@test
def it_stops_when_the_runs_list_different_occlusions():
    E = table({("oracle", "SORT"): {"a": "kk"}, ("oracle", "OC-SORT"): {"a": "k"}})
    try:
        P.pairs(E)
    except ValueError as e:
        assert "same occlusions" in str(e); return
    raise AssertionError("did not stop")


@test
def the_command_line_writes_the_table():
    d = tempfile.mkdtemp(prefix="p23_pairs_")
    try:
        P.main(["--run", d])
    except SystemExit as e:
        assert "run tools/track_own.py first" in str(e)
    table({("oracle", "SORT"): {"a": "lk"}, ("oracle", "OC-SORT"): {"a": "kk"}}).to_csv(os.path.join(d, "events.csv"), index=False)
    P.main(["--run", d])
    T = pd.read_csv(os.path.join(d, "pairs.csv"))
    assert list(T.events) == ["all", "target"] and T.only_a_keeps.tolist() == [1, 0], T


if __name__ == "__main__":
    w = max(len(n) for n, _ in results)
    for n, r in results:
        print(f"{n:<{w}}  {r}")
    bad = [n for n, r in results if r != "PASS"]
    print("ALL PASS" if not bad else f"{len(bad)} FAILED")
    sys.exit(1 if bad else 0)
