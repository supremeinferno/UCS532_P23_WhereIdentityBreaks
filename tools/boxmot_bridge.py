"""
tools/boxmot_bridge.py - do BoxMOT's trackers, run through our hand-over, score like the official code?
The videos, the settings and the rule were fixed in docs/v2_boxmot_pin.md, Section 7, before the first run.

    python tools/boxmot_bridge.py BOXMOT_PYTHON [--out runs/v2/boxmot_bridge] [--jobs 4]

BoxMOT's OC-SORT and ByteTrack get the official runs' settings and the perfect boxes (oracle) of the detection study's
seven FastTracker videos, at the 1 s lifetime. Only ground truth is used, no detector output. HOTA and IDF1 must agree
within 1 point on every video. For information, it also counts the occlusions with the same outcome in both.
Written to --out: bridge.csv (both versions' scores per video) and bridge.json (verdict and versions).
"""
import os, sys, json, shutil, argparse, tempfile
from multiprocessing import Pool
import pandas as pd

sys.modules.setdefault("huggingface_hub", None)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (os.path.join(ROOT, "tools"), os.path.join(ROOT, "data/ext"), ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)
import boxmot_job as BJ                         # noqa: E402
from p23 import core as C, data as D            # noqa: E402
from p23.util import load_config                # noqa: E402

LIMIT = 1.0                                     # points of HOTA and of IDF1, on every video
MATCHED = {"OC-SORT": dict(tracker="ocsort", options={"det_thresh": 0.5, "inertia": 0.2}),
           "ByteTrack": dict(tracker="bytetrack", options={"track_thresh": 0.5, "match_thresh": 0.8})}


def official(name, dets, seq, life):
    if name == "OC-SORT":
        return C.run_ocsort(dets, 1, seq.n_frames, max_age=life)
    return C.run_byte(dets, 1, seq.n_frames, seq.fps, C._byte_buffer(life, seq.fps))


def one_video(args):
    path, python, out = args
    seq = D.load_traffic_sequence(path)
    C.add_occlusion(seq)
    dets, life, ev = C.oracle_detections(seq), int(round(seq.fps)), C.extract_events(seq)
    runs = [dict(name=k, input="oracle", tracker=v["tracker"], life=life, options=v["options"]) for k, v in MATCHED.items()]
    folder = BJ.write_job(os.path.join(out, "jobs"), seq.name, {"oracle": dets}, runs, seq.n_frames, seq.width, seq.height)
    BJ.run(python, folder)
    theirs, info = BJ.read(folder)
    root, rows = tempfile.mkdtemp(prefix="p23_bridge_"), []
    try:
        C.write_gt_for_trackeval(seq, root)
        for k in MATCHED:
            ends = {}
            for who, trk in (("official", official(k, dets, seq, life)), ("BoxMOT", theirs[k])):
                C.write_tracks_for_trackeval(trk, seq, f"{k}__{who}", root)
                m = C.match_frames(seq.gt, trk)
                ends[who] = [C.outcome(m, r.gt_id, r.start, r.end) for r in ev.itertuples()]
            rows.append(dict(video=seq.name, tracker=k, occlusions=len(ev),
                             same_outcome=sum(a == b for a, b in zip(ends["official"], ends["BoxMOT"])),
                             kept_official=ends["official"].count("kept"), kept_BoxMOT=ends["BoxMOT"].count("kept")))
        sc = C.trackeval_scores([seq], [f"{k}__{w}" for k in MATCHED for w in ("official", "BoxMOT")], root)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    sc = sc[sc.seq == seq.name].set_index("tracker")
    for r in rows:
        for q in ("HOTA", "IDF1", "MOTA", "IDSW"):
            a, b = (float(sc.loc[f"{r['tracker']}__{w}", q]) for w in ("official", "BoxMOT"))
            r.update({f"{q}_official": round(a, 3), f"{q}_BoxMOT": round(b, 3), f"{q}_diff": round(b - a, 3)})
    return rows, info


def main():
    ap = argparse.ArgumentParser(description="BoxMOT against the official code (docs/v2_boxmot_pin.md, Section 7).")
    ap.add_argument("python", metavar="BOXMOT_PYTHON")
    ap.add_argument("--root", default=os.path.join(ROOT, "data/fasttracker"), help="unpacked FastTracker videos")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs/v2/boxmot_bridge"))
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    cfg = load_config(os.path.join(ROOT, "configs/default.yaml"))
    dirs = {v: os.path.join(a.root, v) for v in cfg["detection_study"]["videos"]}
    D.check_traffic_gt(dirs, cfg["traffic"]["gt_sha256"], type("Log", (), {"info": staticmethod(print)}))
    C.setup_public_code(os.path.join(ROOT, "data/ext"))
    with Pool(a.jobs) as pool:
        got = pool.map(one_video, [(d, a.python, a.out) for d in dirs.values()], chunksize=1)
    T = pd.DataFrame([r for rows, _ in got for r in rows]).sort_values(["tracker", "video"])
    worst = T.groupby("tracker")[["HOTA_diff", "IDF1_diff"]].agg(lambda x: float(x.abs().max()))
    ok = bool((worst <= LIMIT).all().all())
    T.to_csv(os.path.join(a.out, "bridge.csv"), index=False)
    json.dump(dict(rule=f"|HOTA| and |IDF1| differences of at most {LIMIT:g} point on every video", passed=ok, videos=len(dirs),
                   largest_difference={k: worst.loc[k].round(3).to_dict() for k in worst.index}, matched_settings=MATCHED,
                   occlusions=int(T.occlusions.sum()), same_outcome=int(T.same_outcome.sum()), versions=got[0][1]["versions"],
                   settings={k: got[0][1]["runs"][k]["settings"] for k in MATCHED}),
              open(os.path.join(a.out, "bridge.json"), "w"), indent=1)
    print(T[["video", "tracker", "HOTA_official", "HOTA_diff", "IDF1_official", "IDF1_diff", "IDSW_official", "IDSW_BoxMOT",
             "occlusions", "same_outcome", "kept_official", "kept_BoxMOT"]].to_string(index=False))
    print(f"\nlargest difference: {worst.round(3).to_dict('index')}\n" +
          ("PASS: the BoxMOT hand-over agrees with the official code" if ok else
           "FAIL: explain the difference before any BoxMOT number is used"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
