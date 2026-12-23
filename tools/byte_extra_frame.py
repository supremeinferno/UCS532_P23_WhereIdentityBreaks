"""
tools/byte_extra_frame.py - what ByteTrack's extra frame (docs/v2_boxmot_pin.md, Section 4) does to the ride-along
run's rows "ByteTrack against SORT and OC-SORT at the same lifetime" (docs/v2_ridealong_result.md).

It reruns only ByteTrack, on the run's 12 videos and two inputs: once as published, which must give every saved
outcome again, and once with the extra frame removed (track_own.run_byte_exact). SORT and OC-SORT come from the
saved outcomes. Exploratory: written on 23 Dec 2026, after the results were known. Needs data/traffic (no frames).

    python tools/byte_extra_frame.py [--workers 2]
"""
import os, sys, glob, argparse
from multiprocessing import Pool
import pandas as pd

sys.modules.setdefault("huggingface_hub", None)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (os.path.join(ROOT, "tools"), os.path.join(ROOT, "data/ext"), ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)
import track_own as T                           # noqa: E402
from p23 import core as C, data as D            # noqa: E402

KEY = ["seq", "gt_id", "start"]
THR, WINDOW = 0.5, 5                            # tools/ridealong_test.py: OCC_THR, W_AFTER
OLD, NEW = "bytetrack_ref", "bytetrack_exact"
ROWS = [("ByteTrack − SORT", "byte", "sort_L30_base"), ("OC-SORT − ByteTrack", "ocsort_L30_base", "byte")]


def one_video(seq_dir):
    s = D.load_traffic_sequence(seq_dir)
    C.add_occlusion(s)
    ev = C.extract_events(s, THR)
    inputs = {"YOLOv8": C.load_detections(f"{ROOT}/results/detections/traffic/{s.name}_yolov8.txt.gz"),
              "oracle": C.oracle_detections(s, THR)}
    rows = []
    for inp, dets in inputs.items():
        for arm, trk in ((OLD, C.run_byte(dets, 1, s.n_frames, s.fps, 30)),
                         (NEW, T.run_byte_exact(dets, 1, s.n_frames, s.fps, C.byte_default_life(s.fps)))):
            m = C.match_frames(s.gt, trk)
            rows += [(s.name, r.gt_id, r.start, inp, arm, C.outcome(m, r.gt_id, r.start, r.end, WINDOW)) for r in ev.itertuples()]
    return pd.DataFrame(rows, columns=KEY + ["input", "arm", "outcome"])


def compare(o, inp, a, b):
    """S_a - S_b over the events both arms track at entry, with the result note's video bootstrap."""
    d = o[o.input == inp]
    j = pd.concat([d[d.arm == x].set_index(KEY).outcome.rename(n) for n, x in (("a", a), ("b", b))], axis=1, join="inner")
    j = j[(j.a != "untracked") & (j.b != "untracked")]
    ka, kb = (j.a == "kept").to_numpy(float), (j.b == "kept").to_numpy(float)
    lo, hi = C.fast_cluster_boot(ka, j.index.get_level_values("seq").to_numpy(), kept_b=kb)
    return f"{ka.mean() - kb.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]".replace("-", "−"), len(j)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=2); a = ap.parse_args()
    C.setup_public_code(os.path.join(ROOT, "data/ext"))
    saved = pd.read_csv(os.path.join(ROOT, "runs/v2/ridealong/outcomes.csv.gz"))
    dirs = [os.path.join(ROOT, "data/traffic", s) for s in sorted(saved.seq.unique())]
    miss = [d for d in dirs if not glob.glob(os.path.join(d, "gt", "gt.txt"))]
    if miss:
        sys.exit(f"missing ground truth: {miss}")
    with Pool(a.workers) as pool:
        new = pd.concat(pool.map(one_video, dirs, chunksize=1), ignore_index=True)
    k = KEY + ["input"]
    chk = saved[saved.arm == OLD].set_index(k).outcome.to_frame("saved").join(new[new.arm == OLD].set_index(k).outcome, how="outer")
    if not (chk.saved == chk.outcome).all():
        sys.exit(f"{int((chk.saved != chk.outcome).sum())} of {len(chk)} saved ByteTrack outcomes not reproduced: nothing below would be comparable")
    print(f"all {len(chk)} saved ByteTrack outcomes reproduced\n")
    o = pd.concat([saved[KEY + ["input", "arm", "outcome"]], new[new.arm == NEW]], ignore_index=True)
    print("| Comparison | Input | ByteTrack as published | Extra frame removed |\n|---|---|---|---|")
    for name, x, y in ROWS:
        for inp in ("YOLOv8", "oracle"):
            r = [compare(o, inp, *(arm if v == "byte" else v for v in (x, y))) for arm in (OLD, NEW)]
            print(f"| {name} | {inp} | {r[0][0]} ({r[0][1]} events) | {r[1][0]} ({r[1][1]} events) |")
    w = new.pivot(index=k, columns="arm", values="outcome")
    print("\nevents whose outcome changes when the extra frame is removed:")
    print(w[w[OLD] != w[NEW]].reset_index().groupby(["input", OLD, NEW]).size().to_string())


if __name__ == "__main__":
    main()
