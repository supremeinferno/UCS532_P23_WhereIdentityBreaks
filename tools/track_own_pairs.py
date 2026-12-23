"""
tools/track_own_pairs.py - the paired comparisons on our clips (docs/v2_protocol_own_clips.md, Section 8).

    python tools/track_own_pairs.py [--run runs/v2/track_own]

Reads events.csv of tools/track_own.py and writes pairs.csv next to it. The comparisons were fixed before any clip of
ours existed. All are at the 1 s lifetime, once over all occlusions and once over targets:

  tracker    each tracker against SORT, and OC-SORT against ByteTrack, on the same input. Every comparison with
             ByteTrack comes a second time with "ByteTrack (exact)".
  detector   UVH-26 vehicles against COCO vehicles, for each tracker
  reid       with ReID against without, for the trackers that run both ways

A pair counts an occlusion if both runs track the object when it starts. Each row gives the difference in survival, its
95% interval from resampling clips, how many occlusions only one of the two keeps, and the exact binomial p on those.
All of it is descriptive: occlusions in one clip are not independent, and no row is a verdict.
"""
import os, sys, argparse
import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from p23 import core as C                       # noqa: E402

LIFE = 1.0                                      # seconds: the main table's lifetime
BASE, BYTE, EXACT = "SORT", "ByteTrack", "ByteTrack (exact)"
WITH, WITHOUT = "UVH-26", "COCO"
KEY = ["clip", "track", "first", "last"]


def comparisons(E):
    """(kind, input or tracker, run A, run B) for every comparison whose two runs exist; a run is (input, tracker)."""
    runs = {inp: list(dict.fromkeys(g.tracker)) for inp, g in E.groupby("input", sort=False)}
    out = []
    for inp, names in runs.items():
        out += [("tracker", inp, (inp, t), (inp, BASE)) for t in names if t != BASE and BASE in names]
        out += [("tracker", inp, (inp, "OC-SORT"), (inp, b)) for b in (BYTE, EXACT) if {"OC-SORT", b} <= set(names)]
        out += [("reid", inp, (inp, t), (inp, f"{t} (no ReID)")) for t in names if f"{t} (no ReID)" in names]
    if {WITH, WITHOUT} <= set(runs):
        out += [("detector", t, (WITH, t), (WITHOUT, t)) for t in runs[WITH] if t in runs[WITHOUT]]
    return out


def compare(a, b):
    """Two runs' outcomes per occlusion (indexed by KEY) -> survival difference and what it rests on."""
    if not a.index.equals(b.index):
        raise ValueError("the two runs do not list the same occlusions")
    both = ((a != "untracked") & (b != "untracked")).to_numpy()
    ka, kb = (a[both] == "kept").to_numpy(), (b[both] == "kept").to_numpy()
    clip = a.index.get_level_values("clip").to_numpy()
    only_a, only_b = int((ka & ~kb).sum()), int((~ka & kb).sum())
    r = dict(occlusions=len(a), untracked_a=int((a == "untracked").sum()), untracked_b=int((b == "untracked").sum()),
             pairs=int(both.sum()), clips=len(set(clip[both])), only_a_keeps=only_a, only_b_keeps=only_b)
    if both.any():
        lo, hi = C.fast_cluster_boot(ka, clip[both], kept_b=kb)
        r.update(S_a=ka.mean(), S_b=kb.mean(), diff=ka.mean() - kb.mean(), lo=lo, hi=hi,
                 p_exact=float(binomtest(only_a, only_a + only_b, 0.5).pvalue) if only_a + only_b else 1.0)
    return r


def pairs(E, life=LIFE):
    E = E[np.isclose(E.lifetime_s, life)]
    rows = []
    for which, e in (("all", E), ("target", E[E.target.astype(bool)])):
        got = {k: g.set_index(KEY).outcome.sort_index() for k, g in e.groupby(["input", "tracker"], sort=False)}
        for kind, on, a, b in comparisons(E):
            if a in got and b in got:
                rows.append(dict(kind=kind, on=on, events=which, a=a[1] if kind != "detector" else a[0],
                                 b=b[1] if kind != "detector" else b[0], lifetime_s=life) | compare(got[a], got[b]))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Paired comparisons on our clips (docs/v2_protocol_own_clips.md, Section 8).")
    ap.add_argument("--run", default=os.path.join(ROOT, "runs/v2/track_own"))
    a = ap.parse_args(argv)
    p = os.path.join(a.run, "events.csv")
    if not os.path.exists(p):
        sys.exit(f"no {p}: run tools/track_own.py first")
    E = pd.read_csv(p)
    if not np.isclose(E.lifetime_s, LIFE).any():
        sys.exit(f"{p} has no run at the {LIFE:g} s lifetime")
    T = pairs(E)
    T.to_csv(os.path.join(a.run, "pairs.csv"), index=False, float_format="%.6g")
    print(f"{len(T)} comparisons at {LIFE:g} s, descriptive only -> {os.path.join(a.run, 'pairs.csv')}")
    return T


if __name__ == "__main__":
    main()
