"""
tools/track_own.py - score trackers on our clips (docs/v2_protocol_own_clips.md).

    python tools/track_own.py [--clips data/own] [--dets runs/v2/detstudy_own/dets] [--out runs/v2/track_own]
                              [--inputs oracle COCO UVH-26] [--lifetimes 0.5 1 2 3 5] [--code-only]
                              [--boxmot PYTHON] [--jobs 2]

Each clip folder holds <clip>_cvat.zip, clip.json and the filled-in occluder sheet <clip>_events.csv.
--boxmot also runs the 2023+ trackers from BoxMOT, given the Python of its own environment (docs/v2_boxmot_pin.md).
They need the clip's frames.zip and the ReID weights, and --jobs clips run at the same time.
The detector inputs reuse the detection study's caches of our clips (<dets>/COCO_640, <dets>/UVH-26_640).
For every clip, input, lifetime and tracker, the tracker runs on every frame. It is scored with TrackEval,
and the outcome of every occlusion that counts is found. Written to --out:

  checks.json     per clip: the perfect-tracker and swap checks (Section 9) and the sheet's counts
  trackeval.csv   TrackEval scores per clip and over all clips (seq = ALL)
  events.csv      one row per occlusion and run: clip, input, tracker, lifetime_s, track, first, last,
                  hidden, occluder, occluder_label, target, from_code, outcome
  survival.csv    survival over all occlusions and over targets, with clip-bootstrap 95% intervals

--code-only scores the code's own events and Eq. 1 occluders, without a sheet. It is for trying the
code out, and every output then says so.
"""
import os, sys, re, json, shutil, argparse, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from p23 import core as C, detstudy as DS       # noqa: E402
import occluder_sheet as OS                     # noqa: E402
import own_events as OE                         # noqa: E402
import boxmot_job as BJ                         # noqa: E402

THR, WINDOW, MIN_SCORE, IMGSZ = 0.5, 5, 0.1, 640
LIFETIMES = (0.5, 1.0, 2.0, 3.0, 5.0)           # seconds; 1 s is the main table (Section 6)
INPUTS = ("oracle", "COCO", "UVH-26")
INPUT_LABELS = {"oracle": "oracle: ground truth of objects that are not hidden",
                "COCO": "COCO vehicles + shared pedestrians",
                "UVH-26": "UVH-26 vehicles + shared pedestrians"}
COCO_KEEP = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}
TWO_WHEEL = {"bicycle", "motorcycle", "twowheeler"}


def _n(x):
    return re.sub(r"[\s_\-]", "", str(x).lower())


# ----------------------------------------------------------------------------
# clips
# ----------------------------------------------------------------------------
def clip_names(clips):
    return sorted(d for d in os.listdir(clips) if os.path.isdir(os.path.join(clips, d)) and not d.startswith((".", "_")))


def load(clips, name, code_only=False):
    """The clip's sequence (scene_hidden counts as hidden, Eq. 1 added), its occlusions and the sheet's counts."""
    cdir = os.path.join(clips, name)
    fps = float(json.load(open(os.path.join(cdir, "clip.json")))["fps"])
    seq, meta = OS.load_clip(os.path.join(cdir, f"{name}_cvat.zip"), name, fps)      # picture size: clip.json
    sheet = None if code_only else os.path.join(cdir, f"{name}_events.csv")
    if sheet is not None and not os.path.exists(sheet):
        sys.exit(f"{name}: no filled-in occluder sheet ({sheet}). Fill it in, or use --code-only to try the code out.")
    ev, counts = OE.occlusions(seq, sheet, meta["export"])
    bad = OE.problems(counts)
    if bad:
        sys.exit(f"{name}: the occluder sheet is not final: {'; '.join(bad)}")
    return seq, ev, counts


# ----------------------------------------------------------------------------
# inputs (Section 7)
# ----------------------------------------------------------------------------
def oracle(seq, thr=THR):
    """Ground-truth boxes, score 1, of objects that are not hidden: Eq. 1 below thr and no scene_hidden tick."""
    g = seq.gt[(seq.gt.occ < thr) & (seq.gt.vis >= thr)]
    return {int(f): np.c_[C.to_xyxy(d[["x", "y", "w", "h"]].values), np.ones(len(d))] for f, d in g.groupby("frame")}


def _rides(veh, per):
    """For each person box, whether it rides one of the vehicle boxes (pre-registration §6's rule)."""
    if not len(veh):
        return np.zeros(len(per), bool)
    return np.array([bool((DS.join_riders(veh, per[[j]]) != veh).any()) for j in range(len(per))], bool)


def detector_inputs(coco, uvh, min_score=MIN_SCORE):
    """The COCO and UVH-26 inputs from the two detectors' cached boxes (frame, x, y, w, h, conf, cls name).

    Pedestrians are the same in both: COCO person boxes that ride no two-wheeler or bicycle box of either
    detector. COCO's own riders are folded into its two-wheelers; UVH-26 boxes riders inside already."""
    out = {"COCO": {}, "UVH-26": {}}
    coco = coco[(coco.conf >= min_score) & coco.cls.map(_n).isin(COCO_KEEP)]
    uvh = uvh[uvh.conf >= min_score]
    cg, ug = dict(tuple(coco.groupby("frame"))), dict(tuple(uvh.groupby("frame")))
    for f in sorted(set(cg) | set(ug)):
        c = cg.get(f, coco.iloc[:0]); u = ug.get(f, uvh.iloc[:0])
        cb, cs, cn = C.to_xyxy(c[["x", "y", "w", "h"]].values), c.conf.values, c.cls.map(_n).values
        ub, us, un = C.to_xyxy(u[["x", "y", "w", "h"]].values), u.conf.values, u.cls.map(_n).values
        per, ctw, utw = cn == "person", np.isin(cn, list(TWO_WHEEL)), np.isin(un, list(TWO_WHEEL))
        ped = ~_rides(np.r_[cb[ctw], ub[utw]].reshape(-1, 4), cb[per])
        pb, ps = cb[per][ped], cs[per][ped]
        veh_b = cb[~per].copy()
        two = ctw[~per]
        veh_b[two] = DS.join_riders(veh_b[two], cb[per])
        out["COCO"][int(f)] = np.c_[np.r_[veh_b, pb].reshape(-1, 4), np.r_[cs[~per], ps]]
        out["UVH-26"][int(f)] = np.c_[np.r_[ub, pb].reshape(-1, 4), np.r_[us, ps]]
    return out


def inputs_for(seq, name, dets, wanted):
    got = {}
    if "oracle" in wanted:
        got["oracle"] = oracle(seq)
    if {"COCO", "UVH-26"} & set(wanted):
        tj = os.path.join(os.path.dirname(os.path.abspath(dets)), "timing.json")
        if not os.path.exists(tj):
            sys.exit(f"no {tj}: cannot tell which frames the detectors ran on")
        k = int(json.load(open(tj))["k"])
        if k != 1:
            sys.exit(f"the detection caches hold only every k-th frame (k = {k}): tracking needs every frame "
                     "(docs/v2_protocol_own_clips.md, Section 7), so run the detectors on every frame for it")
        p = {d: os.path.join(dets, f"{d}_{IMGSZ}", f"{name}.csv.gz") for d in ("COCO", "UVH-26")}
        miss = [x for x in p.values() if not os.path.exists(x)]
        if miss:
            sys.exit(f"{name}: no detection caches {miss}. Run tools/detstudy_own.py detect first, or use --inputs oracle.")
        both = detector_inputs(pd.read_csv(p["COCO"]), pd.read_csv(p["UVH-26"]))
        got.update({k: v for k, v in both.items() if k in wanted})
    return got


# ----------------------------------------------------------------------------
# trackers (Section 6): each at its published defaults, with the lifetime given in frames
# ----------------------------------------------------------------------------
def run_byte_exact(dets, f0, f1, fps, life):
    """The official ByteTrack without its extra frame. Its code leaves a track it has just removed matchable for one
    more frame, and a track found again that way is dropped the next time it is lost (docs/v2_boxmot_pin.md, Section 4).
    Here each removed track leaves the lost list at once, so `life` means what it means for SORT and OC-SORT.
    The official file is not changed."""
    from pubcode.byte import byte_tracker as B
    from pubcode.byte.basetrack import TrackState

    class Exact(B.BYTETracker):
        def update(self, *a):
            out = super().update(*a)
            self.lost_stracks = [t for t in self.lost_stracks if t.state != TrackState.Removed]
            return out

    keep, B.BYTETracker = B.BYTETracker, Exact
    try:
        return C.run_byte(dets, f0, f1, fps, C._byte_buffer(life, fps))
    finally:
        B.BYTETracker = keep


def trackers(fps, life):
    return {"SORT": lambda d, a, b: C.run_sort(d, a, b, max_age=life),
            "ByteTrack": lambda d, a, b: C.run_byte(d, a, b, fps, C._byte_buffer(life, fps)),
            "ByteTrack (exact)": lambda d, a, b: run_byte_exact(d, a, b, fps, life),
            "OC-SORT": lambda d, a, b: C.run_ocsort(d, a, b, max_age=life)}


def run_name(inp, trk, life_s):
    return f"{inp}__{trk}__{life_s:g}s"


def frames_of(life_s, fps):
    return max(1, int(round(life_s * fps)))


def boxmot_tracks(python, clips, dets, out, seqs, inputs, lifetimes, jobs=2):
    """Run BoxMOT's trackers in their own environment -> ({(clip, run name): tracks}, {clip: what ran}).
    The frames must be the ones the detectors saw, as the detection study's clip list recorded them."""
    if not os.path.exists(BJ.REID["path"]):
        sys.exit(f"no ReID weights at {BJ.REID['path']}: copy them from the team drive (docs/v2_boxmot_pin.md, Section 5)")
    lst = os.path.join(os.path.dirname(os.path.abspath(dets)), "frames.json") if dets else ""
    seen = json.load(open(lst)) if os.path.exists(lst) else {}
    folders = {}
    for name, seq in seqs.items():
        try:
            frames = BJ.zip_frames(os.path.join(clips, name, "frames.zip"), seq.n_frames)
        except (OSError, BJ.HandoverError) as e:
            sys.exit(f"{name}: {e}")
        want = seen.get(name, {}).get("frames_unpacked_sha256")
        if want != frames["sha256"] and (want or set(inputs[name]) != {"oracle"}):
            sys.exit(f"{name}: frames.zip does not hold the frames the detectors saw ({lst or 'no frames.json'})")
        runs = [dict(name=run_name(inp, t, s), input=inp, tracker=v["tracker"], life=frames_of(s, seq.fps), options=v["options"])
                for inp in inputs[name] for s in lifetimes for t, v in BJ.rows_at(s).items()]
        folders[name] = BJ.write_job(os.path.join(out, "boxmot"), name, inputs[name], runs, seq.n_frames, seq.width,
                                     seq.height, frames, BJ.REID)
    got, info = {}, {}
    try:
        with ThreadPoolExecutor(jobs) as pool:
            list(pool.map(lambda f: BJ.run(python, f), folders.values()))
        for name, f in folders.items():
            t, i = BJ.read(f)
            got.update({(name, k): v for k, v in t.items()})
            info[name] = dict(job=os.path.basename(f), **{k: i[k] for k in ("seconds", "versions", "frames_sha256",
                                                                          "reid_sha256", "zero_size_boxes_left_out")})
            # the camera-motion step does not depend on the lifetime, so one lifetime tells it all
            info[name]["camera_shift_px"] = {k: v["camera_shift_px"] for k, v in i["runs"].items()
                                             if v["camera_shift_px"] and k.endswith(f"__{lifetimes[0]:g}s")}
    except BJ.HandoverError as e:
        sys.exit(str(e))
    return got, info


# ----------------------------------------------------------------------------
# checks (Section 9)
# ----------------------------------------------------------------------------
def checks(seq):
    root = tempfile.mkdtemp(prefix="p23_track_own_check_")
    try:
        C.write_gt_for_trackeval(seq, root)
        C.write_tracks_for_trackeval(C.gt_as_tracker(seq), seq, "perfect", root)
        sw = C.swapped_tracker(seq)
        names = ["perfect"] + (["swap"] if sw is not None else [])
        if sw is not None:
            C.write_tracks_for_trackeval(sw, seq, "swap", root)
        sc = C.trackeval_scores([seq], names, root).set_index(["tracker", "seq"])
    finally:
        shutil.rmtree(root, ignore_errors=True)
    p = sc.loc[("perfect", seq.name)]
    out = dict(perfect={k: float(p[k]) for k in ("HOTA", "MOTA", "IDF1")} | {"IDSW": int(p.IDSW), "GT": int(p.GT)})
    out["perfect_pass"] = all(abs(out["perfect"][k] - 100) < 1e-6 for k in ("HOTA", "MOTA", "IDF1")) and out["perfect"]["IDSW"] == 0
    if sw is not None:
        out["swap_IDSW"] = int(sc.loc[("swap", seq.name)].IDSW)
        out["swap_pass"] = out["swap_IDSW"] == 2
    else:
        out["swap_IDSW"], out["swap_pass"] = None, None      # fewer than two objects live across the middle
    return out


# ----------------------------------------------------------------------------
# the evaluation
# ----------------------------------------------------------------------------
def outcomes(seq, ev, trk):
    m = C.match_frames(seq.gt, trk, THR)
    return [C.outcome(m, int(r.track), int(r.first), int(r.last), WINDOW, WINDOW) for r in ev.itertuples()]


def survival_table(E):
    rows = []
    for (inp, trk, life), g in E.groupby(["input", "tracker", "lifetime_s"]):
        for which, e in (("all", g), ("target", g[g.target])):
            t = e[e.outcome != "untracked"]
            kept = (t.outcome == "kept").to_numpy(float)
            lo, hi = C.fast_cluster_boot(kept, t["clip"].to_numpy()) if len(t) else (np.nan, np.nan)
            rows.append(dict(input=inp, tracker=trk, lifetime_s=life, events=which, n=len(e), untracked=int(len(e) - len(t)),
                             kept=int(kept.sum()), switched=int((t.outcome == "switched").sum()),
                             lost=int((t.outcome == "lost").sum()), S=C.survival(e) if len(e) else np.nan,
                             S_lo=lo, S_hi=hi, clips=int(e["clip"].nunique())))
    return pd.DataFrame(rows)


def evaluate(clips, dets, out, wanted=INPUTS, lifetimes=LIFETIMES, code_only=False, ext=None, boxmot=None, jobs=2):
    C.setup_public_code(ext or os.path.join(ROOT, "data/ext"))
    names = clip_names(clips)
    if not names:
        sys.exit(f"no clip folders in {clips}")
    os.makedirs(out, exist_ok=True)
    root = tempfile.mkdtemp(prefix="p23_track_own_")
    seqs, runs, rows, info = [], [], [], {}
    loaded = {name: load(clips, name, code_only) for name in names}
    inputs = {name: inputs_for(loaded[name][0], name, dets, wanted) for name in names}
    more, ran = boxmot_tracks(boxmot, clips, dets, out, {n: x[0] for n, x in loaded.items()}, inputs, lifetimes,
                              jobs) if boxmot else ({}, None)
    try:
        for name in names:
            seq, ev, counts = loaded[name]
            info[name] = dict(checks(seq), sheet="code only" if code_only else "filled-in sheet",
                              sheet_counts=counts, occlusions=int(len(ev)), targets=int(ev.target.sum()),
                              added_by_people=int((~ev.from_code).sum()))
            C.write_gt_for_trackeval(seq, root)
            seqs.append(seq)
            for inp, d in inputs[name].items():
                for life_s in lifetimes:
                    tracks = {t: fn(d, 1, seq.n_frames) for t, fn in trackers(seq.fps, frames_of(life_s, seq.fps)).items()}
                    if boxmot:
                        tracks |= {t: more[name, run_name(inp, t, life_s)] for t in BJ.rows_at(life_s)}
                        if life_s == 1.0:
                            tracks[BJ.AS_SHIPPED] = BJ.as_shipped(tracks["BoostTrack++"])
                    for tname, trk in tracks.items():
                        rn = run_name(inp, tname, life_s)
                        C.write_tracks_for_trackeval(trk, seq, rn, root)
                        if rn not in runs:
                            runs.append(rn)
                        for r, o in zip(ev.itertuples(), outcomes(seq, ev, trk)):
                            rows.append(dict(clip=name, input=inp, tracker=tname, lifetime_s=life_s, track=int(r.track),
                                             first=int(r.first), last=int(r.last), hidden=r.hidden, occluder=r.occluder,
                                             occluder_label=r.occluder_label, target=bool(r.target),
                                             from_code=bool(r.from_code), outcome=o))
        te = C.trackeval_scores(seqs, runs, root)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    parts = te.tracker.str.split("__", expand=True)
    te.insert(0, "input", parts[0]); te.insert(1, "tracker_name", parts[1]); te.insert(2, "lifetime", parts[2])
    te.insert(1, "input_label", te.input.map(INPUT_LABELS))
    E = pd.DataFrame(rows, columns=["clip", "input", "tracker", "lifetime_s", "track", "first", "last", "hidden",
                                    "occluder", "occluder_label", "target", "from_code", "outcome"])
    S = survival_table(E) if len(E) else pd.DataFrame()
    if len(S):
        S.insert(1, "input_label", S.input.map(INPUT_LABELS))
    note = "code only: the code's events and Eq. 1 occluders, not people's answers" if code_only else "people's answers on the sheets"
    te.to_csv(os.path.join(out, "trackeval.csv"), index=False)
    E.to_csv(os.path.join(out, "events.csv"), index=False)
    S.to_csv(os.path.join(out, "survival.csv"), index=False)
    json.dump(dict(events_from=note, inputs={k: INPUT_LABELS[k] for k in wanted}, lifetimes_s=list(lifetimes), window_frames=WINDOW,
                   clips=info, boxmot=ran), open(os.path.join(out, "checks.json"), "w"), indent=1)
    bad = [n for n, i in info.items() if not i["perfect_pass"] or i["swap_pass"] is False]
    print(f"{len(names)} clips, {len(runs)} runs; events from {note}.")
    print("checks: " + ("all pass" if not bad else f"FAILED on {bad}: do not report these numbers"))
    return te, E, S, info


def main(argv=None):
    ap = argparse.ArgumentParser(description="Score trackers on our clips (docs/v2_protocol_own_clips.md).")
    ap.add_argument("--clips", default=os.path.join(ROOT, "data/own"))
    ap.add_argument("--dets", default=os.path.join(ROOT, "runs/v2/detstudy_own/dets"))
    ap.add_argument("--out", default=os.path.join(ROOT, "runs/v2/track_own"))
    ap.add_argument("--inputs", nargs="+", default=list(INPUTS), choices=INPUTS)
    ap.add_argument("--lifetimes", nargs="+", type=float, default=list(LIFETIMES), help="seconds")
    ap.add_argument("--code-only", action="store_true", help="no sheet: the code's events and Eq. 1 occluders")
    ap.add_argument("--boxmot", metavar="PYTHON", help="also run BoxMOT's trackers, with the Python of its environment")
    ap.add_argument("--jobs", type=int, default=2, help="clips that BoxMOT's trackers run on at the same time")
    a = ap.parse_args(argv)
    return evaluate(a.clips, a.dets, a.out, a.inputs, a.lifetimes, a.code_only, boxmot=a.boxmot, jobs=a.jobs)


if __name__ == "__main__":
    main()
