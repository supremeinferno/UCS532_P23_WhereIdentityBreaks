"""
p23/pipeline.py - the experiments, in the order of the proposal.

For every slice that has ground-truth tracks (DanceTrack, our own clip):
  0  negative controls (perfect tracker, single swap)            Gate 1
  1  detections: YOLOv8 once, cached; oracle from ground truth
  2  five tracker arms x two inputs -> MOTA / IDF1 / HOTA         Arms A, C
  3  identity survival S per occlusion event + paired tests      Arm B
  4  second-association ablation and the pre-registered check    Arm D
  5  controlled gap sweep S(k), k50, zero-gap control            Arm E
  6  switch attribution, 10-switch case study, fixes tested      Arm F
Then, across slices: occlusion statistics (O5), adding UVH-26.
Nothing here is tuned: every threshold is the value fixed in the proposal.
"""
import os, glob, shutil, json
import numpy as np
import pandas as pd

from . import core as C
from . import data as D
from . import figures as F
from .util import dump

ARMS = [C.ARM_A, C.ARM_AP, C.ARM_B, C.ARM_C, C.ARM_O]
PAIRS = [(C.ARM_B, C.ARM_AP), (C.ARM_B, C.ARM_A), (C.ARM_B, C.ARM_C), (C.ARM_O, C.ARM_B)]


# ----------------------------------------------------------------------------
# detections
# ----------------------------------------------------------------------------
def run_detector(seq, weights, cache, conf, classes, imgsz, device, log, batch=16):
    """Run an Ultralytics detector once over the frames and cache the boxes (committed to results/)."""
    if os.path.exists(cache):
        log.info(f"{seq.name}: reusing cached detections {cache}")
        return C.load_detections(cache)
    from ultralytics import YOLO
    model = YOLO(weights)
    paths = [(f, seq.frame_path(f)) for f in range(1, seq.n_frames + 1)]
    paths = [(f, p) for f, p in paths if os.path.exists(p)]
    rows = []
    for i in range(0, len(paths), batch):
        chunk = paths[i:i + batch]
        res = model.predict([p for _, p in chunk], conf=conf, classes=classes, imgsz=imgsz,
                            device=device, verbose=False)
        for (f, _), r in zip(chunk, res):
            b = r.boxes.xyxy.cpu().numpy(); s = r.boxes.conf.cpu().numpy(); c = r.boxes.cls.cpu().numpy()
            rows += [[f, -1, round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2), round(float(sc), 4), int(k)]
                     for (x1, y1, x2, y2), sc, k in zip(b, s, c)]
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    pd.DataFrame(rows).to_csv(cache, header=False, index=False)
    log.info(f"{seq.name}: {len(rows)} boxes from {os.path.basename(str(weights))} cached to {cache}")
    return C.load_detections(cache)


# ----------------------------------------------------------------------------
# one slice with ground-truth tracks
# ----------------------------------------------------------------------------
def analyse_slice(name, seqs, cfg, log, timer, det_classes, anonymise=False, extra_inputs=None):
    ev_cfg = cfg["evaluation"]
    seed, out = cfg["seed"], os.path.join(cfg["results_dir"], name)
    te = os.path.join(cfg["data_dir"], "work", f"te_{name}")
    shutil.rmtree(te, ignore_errors=True)
    shutil.rmtree(out, ignore_errors=True)          # no stale table from an earlier run can survive
    os.makedirs(f"{out}/tables", exist_ok=True)
    R = {"slice": name, "sequences": [s.name for s in seqs],
         "frames": int(sum(s.n_frames for s in seqs)), "fps": sorted({s.fps for s in seqs})}

    # ---- occlusion and events ------------------------------------------------
    with timer.stage(f"{name}: occlusion (Eq. 1) and events"):
        for s in seqs:
            C.add_occlusion(s)
        events = pd.concat([C.extract_events(s, ev_cfg["occ_thr"]) for s in seqs], ignore_index=True)
        events.to_csv(f"{out}/tables/occlusion_events.csv", index=False)
        R["events"] = int(len(events))
        R["gate1_events"] = "PASS" if len(events) >= 50 else "BELOW FLOOR (50)"
        log.info(f"{name}: {len(events)} occlusion events ({R['gate1_events']}); "
                 f"{sum(s.gt['id'].nunique() for s in seqs)} tracks, {sum(len(s.gt) for s in seqs)} boxes")

    # ---- 0  negative controls ------------------------------------------------
    with timer.stage(f"{name}: negative controls"):
        for s in seqs:
            C.write_gt_for_trackeval(s, te)
            C.write_tracks_for_trackeval(C.gt_as_tracker(s), s, "control_perfect", te)
            sw = C.swapped_tracker(s)
            C.write_tracks_for_trackeval(sw if sw is not None else C.gt_as_tracker(s), s, "control_swap", te)
        ctrl = C.trackeval_scores(seqs, ["control_perfect", "control_swap"], te)
        ctrl.to_csv(f"{out}/tables/controls.csv", index=False)
        p = ctrl[(ctrl.tracker == "control_perfect") & (ctrl.seq == "ALL")].iloc[0]
        swaps = ctrl[(ctrl.tracker == "control_swap") & (ctrl.seq != "ALL")]
        has_swap = [C.swapped_tracker(s) is not None for s in seqs]
        ok_perfect = all(abs(p[m] - 100) < 1e-6 for m in ("MOTA", "IDF1", "HOTA")) and p.IDSW == 0
        ok_swap = all(int(r.IDSW) == (2 if h else 0) for r, h in zip(swaps.itertuples(), has_swap))
        R["control_perfect"] = "PASS" if ok_perfect else "FAIL"
        R["control_swap"] = "PASS" if ok_swap else "FAIL"
        log.info(f"{name}: perfect-tracker control {R['control_perfect']} "
                 f"(MOTA {p.MOTA:.4f}, IDF1 {p.IDF1:.4f}, HOTA {p.HOTA:.4f}, IDSW {p.IDSW}); "
                 f"single-swap control {R['control_swap']} (IDSW per sequence {list(swaps.IDSW)})")
        if not (ok_perfect and ok_swap):
            raise RuntimeError(f"{name}: a negative control failed - every later number would be meaningless")

    # ---- 1  detections ---------------------------------------------------------
    with timer.stage(f"{name}: detections"):
        dcfg = cfg["detector"]
        try:
            import torch
            dev = 0 if torch.cuda.is_available() else "cpu"
        except Exception:
            dev = "cpu"
        inputs = {"YOLOv8": {}}
        for s in seqs:
            inputs["YOLOv8"][s.name] = run_detector(
                s, dcfg["weights"], f"{cfg['results_dir']}/detections/{name}/{s.name}_yolov8.txt.gz",
                dcfg["conf"], det_classes, dcfg["imgsz"], dev, log)
        for k, v in (extra_inputs or {}).items():
            inputs[k] = v
        inputs["oracle"] = {s.name: C.oracle_detections(s, ev_cfg["occ_thr"]) for s in seqs}

    # ---- 2  arms x inputs -> TrackEval -------------------------------------------
    with timer.stage(f"{name}: tracking and TrackEval"):
        tracks, tname = {}, {}
        for inp, per in inputs.items():
            for s in seqs:
                for arm, fn in C.make_arms(s.fps).items():
                    trk = fn(per[s.name], 1, s.n_frames)
                    tracks[(inp, arm, s.name)] = trk
                    tname[(inp, arm)] = f"{inp}__{C.ARM_CODE[arm]}"
                    C.write_tracks_for_trackeval(trk, s, tname[(inp, arm)], te)
        sc = C.trackeval_scores(seqs, sorted(set(tname.values())), te)
        back = {v: k for k, v in tname.items()}
        sc.insert(0, "arm", sc.tracker.map(lambda t: back[t][1]))
        sc.insert(0, "input", sc.tracker.map(lambda t: back[t][0]))
        sc = sc.drop(columns="tracker")
        sc.to_csv(f"{out}/tables/metrics_per_sequence.csv", index=False)
        A = sc[sc.seq == "ALL"].drop(columns="seq").reset_index(drop=True)
        A.to_csv(f"{out}/tables/metrics_overall.csv", index=False)
        log.info(f"{name}: MOTA / IDF1 / HOTA\n{A.round(2).to_string(index=False)}")

    # ---- 3  identity survival per event ------------------------------------------
    with timer.stage(f"{name}: identity survival per occlusion event"):
        outs = {}
        for (inp, arm, sname), trk in tracks.items():
            s = next(q for q in seqs if q.name == sname)
            m = C.match_frames(s.gt, trk)
            outs.setdefault((inp, arm), []).append(C.score_events(events[events.seq == sname], m, ev_cfg["w_after"]))
        outs = {k: pd.concat(v, ignore_index=True) for k, v in outs.items()}
        # v2 fix: the bootstrap resamples whole VIDEOS. Events in one video share the camera,
        # the scene and the traffic, so v1's resampling of single tracks gave intervals that were
        # too narrow. The per-track interval is kept as a secondary column (S_lo_track, S_hi_track).
        rows = []
        for (inp, arm), e in outs.items():
            u = e[e.outcome != "untracked"]
            kept = (u.outcome == "kept").values
            lo, hi = C.fast_cluster_boot(kept, u.seq.values, ev_cfg["n_boot"], seed)
            tlo, thi = C.fast_cluster_boot(kept, (u.seq + "_" + u.gt_id.astype(str)).values, ev_cfg["n_boot"], seed)
            rows.append(dict(input=inp, arm=arm, events=len(u), kept=int(kept.sum()),
                             switched=int((u.outcome == "switched").sum()), lost=int((u.outcome == "lost").sum()),
                             untracked=int((e.outcome == "untracked").sum()), S=C.survival(e), S_lo=lo, S_hi=hi,
                             S_lo_track=tlo, S_hi_track=thi))
        B = pd.DataFrame(rows)
        B.to_csv(f"{out}/tables/event_survival.csv", index=False)

        def paired(inp, X, Y):
            a, b = outs[(inp, X)], outs[(inp, Y)]
            ok = ((a.outcome != "untracked") & (b.outcome != "untracked")).values
            ka, kb = (a.outcome == "kept").values[ok], (b.outcome == "kept").values[ok]
            lo, hi = C.fast_cluster_boot(ka, a.seq.values[ok], ev_cfg["n_boot"], seed, kept_b=kb)
            tlo, thi = C.fast_cluster_boot(ka, (a.seq + "_" + a.gt_id.astype(str)).values[ok], ev_cfg["n_boot"],
                                           seed, kept_b=kb)
            mc = C.mcnemar(ka, kb)
            return dict(input=inp, A=X, B=Y, events=int(ok.sum()),
                        diff=float(ka.mean() - kb.mean()) if ok.any() else float("nan"), lo=lo, hi=hi,
                        lo_track=tlo, hi_track=thi,
                        only_A=mc["only_a"], only_B=mc["only_b"], p=mc["p"], test=mc["test"])
        P = pd.DataFrame([paired(i, X, Y) for i in inputs for X, Y in PAIRS])
        P.to_csv(f"{out}/tables/paired_differences.csv", index=False)

        rows = []
        for (inp, arm), e in outs.items():
            e = e[e.outcome != "untracked"].copy()
            e["depth"] = np.where(e.max_occ < 0.9, "partial", "full")
            e["length"] = pd.cut(e.dur, [0, 5, 15, 30, 1e9], labels=["1-5", "6-15", "16-30", ">30"]).astype(str)
            e["class"] = e.cls.map(lambda c: seqs[0].class_names.get(int(c), str(c)))
            for by in ("depth", "length", "class"):
                for val, g in e.groupby(by):
                    rows.append(dict(input=inp, arm=arm, stratum=by, value=str(val), events=len(g),
                                     S=float((g.outcome == "kept").mean())))
        ST = pd.DataFrame(rows)
        ST.to_csv(f"{out}/tables/event_survival_stratified.csv", index=False)

    # ---- 4  switches, ablation and the pre-registered criterion -----------------
    with timer.stage(f"{name}: switch attribution and the pre-registered criterion"):
        sws = {}
        for (inp, arm, sname), trk in tracks.items():
            s = next(q for q in seqs if q.name == sname)
            sw = C.find_switches(s, C.match_frames(s.gt, trk), inputs[inp][sname],
                                 events[events.seq == sname], ev_cfg["w_after"])
            sws.setdefault((inp, arm), []).append(sw)
        cols = ["seq", "gt_id", "cls", "from_frame", "frame", "old_id", "new_id", "gap", "in_event", "cause"]
        sws = {k: (pd.concat(v, ignore_index=True) if sum(len(x) for x in v) else pd.DataFrame(columns=cols))
               for k, v in sws.items()}
        SW = pd.DataFrame([dict(input=i, arm=a, switches=len(s), inside_events=int(s.in_event.sum()) if len(s) else 0,
                                **{c: int((s.cause == c).sum()) for c in ("occlusion", "detector miss", "association")})
                           for (i, a), s in sws.items()])
        SW.to_csv(f"{out}/tables/switches_by_cause.csv", index=False)
        R["predictions"] = check_predictions(A, B, P, ST, SW, inputs)
        for k, v in R["predictions"].items():
            log.info(f"{name}: prediction {k}: {v['verdict']} -- {v['evidence']}")

    # ---- 5  controlled gap sweep ------------------------------------------------
    with timer.stage(f"{name}: controlled gap sweep (oracle boxes)"):
        ks = ev_cfg["gap_ks"]
        per_seq = max(1, int(np.ceil(ev_cfg["n_targets"] / len(seqs))))
        parts, tg_all = [], []
        for s in seqs:
            tg = C.pick_gap_targets(s, ks, per_seq, 10, seed=seed)
            if len(tg) == 0:
                continue
            tg_all.append(tg)
            parts.append(C.gap_sweep(s, inputs["oracle"][s.name], C.make_sweep_arms(s.fps, ev_cfg["sweep_long_life"]),
                                     tg, ks, ev_cfg["w_after"]))
            log.info(f"{name}: {s.name} gap sweep, {len(tg)} targets")
        if parts:
            sweep = pd.concat(parts, ignore_index=True)
            tg_all = pd.concat(tg_all, ignore_index=True)
            sweep.to_csv(f"{out}/tables/gap_sweep_raw.csv", index=False)
            u = sweep[sweep.outcome != "untracked"].assign(kept=lambda d: (d.outcome == "kept").astype(float))
            Sk = u.pivot_table(index="arm", columns="k", values="kept", aggfunc="mean").reindex(columns=ks)
            Nk = u.pivot_table(index="arm", columns="k", values="kept", aggfunc="count").reindex(columns=ks).fillna(0)
            kpos = [k for k in ks if k > 0]
            Sk["k50"] = [C.k50(kpos, [Sk.loc[a, k] for k in kpos]) for a in Sk.index]
            Sk.to_csv(f"{out}/tables/gap_sweep.csv")
            ci = {}
            for arm in Sk.index:
                cu = u[u.arm == arm]
                ci[arm] = {int(k): C.fast_cluster_boot(cu[cu.k == k].kept.values, cu[cu.k == k].seq.values,
                                                       2000, seed) for k in kpos}   # v2: whole videos
            z = Sk[0].dropna() if 0 in Sk else []
            R["zero_gap_control"] = ("not run (no k=0 target)" if not len(z) else
                                     "PASS" if bool((z == 1.0).all()) else "FAIL")
            if R["zero_gap_control"] == "FAIL":
                raise RuntimeError(f"{name}: zero-gap control failed - the deletion script or the window is wrong")
            comp = tg_all.cls.map(lambda c: seqs[0].class_names.get(int(c), str(c))).value_counts().to_dict()
            R["gap_targets"] = {"n": int(len(tg_all)), "composition": comp, "per_k": Nk.iloc[0].astype(int).to_dict()}
            R["k50"] = {a: (v if isinstance(v, str) else round(float(v), 1)) for a, v in Sk["k50"].items()}
            log.info(f"{name}: zero-gap control {R['zero_gap_control']}; targets {comp}\n{Sk.round(2).to_string()}")
            F.gap_sweep(Sk, ci, kpos, f"{out}/fig_gap_sweep.png", name, ev_cfg["sweep_long_life"])
        else:
            R["zero_gap_control"] = "not run (no eligible targets)"

    # ---- 6  case study and fixes -------------------------------------------------
    with timer.stage(f"{name}: case study and fixes"):
        sw_b = sws[("YOLOv8", C.ARM_B)]
        case = C.pick_case_study(sw_b, 10, seed).reset_index(drop=True) if len(sw_b) else sw_b
        if len(case):
            case["class"] = case.cls.map(lambda c: seqs[0].class_names.get(int(c), str(c)))
            case["proposed_fix"] = case.cause.map(C.PROPOSED_FIX)
            strips = []
            for i, r in enumerate(case.itertuples()):
                s = next(q for q in seqs if q.name == r.seq)
                png = f"{out}/case_study/switch_{i + 1:02d}_{r.cause.replace(' ', '_')}.png"
                strips.append(C.draw_strip(s, r, tracks[("YOLOv8", C.ARM_B, r.seq)], png, anonymise=anonymise)
                              if s.img_dir else None)
            case["strip"] = [os.path.relpath(p, out) if p else "" for p in strips]
            F.case_montage(case, strips, f"{out}/fig_case_study.png", n=4)
        case.to_csv(f"{out}/tables/case_study_10_switches.csv", index=False)
        R["case_study"] = {"switches_ByteTrack_YOLOv8": int(len(sw_b)),
                           "causes": sw_b.cause.value_counts().to_dict() if len(sw_b) else {},
                           "selected": case.cause.value_counts().to_dict() if len(case) else {}}

        # The cheapest fixes, fixed in advance (no tuning), each run once on the same data.
        fixes = {"ByteTrack (baseline)": dict(track_buffer=30),
                 "fix 1: keep lost tracks 3x longer": dict(track_buffer=90),
                 "fix 2: high-score threshold 0.4": dict(track_buffer=30, track_thresh=0.4)}
        frow = []
        for label, kw in fixes.items():
            tn = "fix__" + str(len(frow))
            evo = []
            for s in seqs:
                trk = C.run_byte(inputs["YOLOv8"][s.name], 1, s.n_frames, s.fps, **kw)
                C.write_tracks_for_trackeval(trk, s, tn, te)
                evo.append(C.score_events(events[events.seq == s.name], C.match_frames(s.gt, trk), ev_cfg["w_after"]))
            m = C.trackeval_scores(seqs, [tn], te)
            m = m[m.seq == "ALL"].iloc[0]
            frow.append(dict(setting=label, S=C.survival(pd.concat(evo)), IDSW=int(m.IDSW), IDF1=m.IDF1,
                             MOTA=m.MOTA, HOTA=m.HOTA, FP=int(m.FP), FN=int(m.FN)))
        FX = pd.DataFrame(frow)
        FX.to_csv(f"{out}/tables/fix_tests.csv", index=False)
        log.info(f"{name}: fixes\n{FX.round(3).to_string(index=False)}")

    # ---- figures --------------------------------------------------------------------
    F.rankings(A, B, "YOLOv8", f"{out}/fig_rankings.png", name)
    F.second_association(ST, list(inputs), f"{out}/fig_second_association.png", name)
    F.switch_causes(SW, list(inputs), f"{out}/fig_switch_causes.png", name)

    R["tables"] = dict(A=A, B=B, P=P, SW=SW, FX=FX, ST=ST)
    R["occlusion_stats"] = occlusion_stats(name, seqs, events)
    return R


# ----------------------------------------------------------------------------
# the predictions written in the proposal (Section 6.2), checked mechanically
# ----------------------------------------------------------------------------
def check_predictions(A, B, P, ST, SW, inputs):
    """Each entry: what the proposal predicted, the verdict, and the numbers behind it."""
    out = {}

    def a(inp, arm, col):
        r = A[(A.input == inp) & (A.arm == arm)]
        return float(r[col].iloc[0]) if len(r) else float("nan")

    def st(inp, arm, depth):
        r = ST[(ST.input == inp) & (ST.arm == arm) & (ST.stratum == "depth") & (ST.value == depth)]
        return (float(r.S.iloc[0]), int(r.events.iloc[0])) if len(r) else (float("nan"), 0)

    det = "YOLOv8"
    # P1: ByteTrack beats SORT on MOTA and IDF1 overall (both SORT settings)
    wins = {m: (a(det, C.ARM_B, m) > a(det, C.ARM_A, m), a(det, C.ARM_B, m) > a(det, C.ARM_AP, m)) for m in ("MOTA", "IDF1")}
    held = all(all(v) for v in wins.values())
    out["P1 ByteTrack beats SORT on MOTA and IDF1"] = dict(
        verdict="HELD" if held else "DID NOT HOLD",
        evidence="; ".join(f"{m}: b {a(det, C.ARM_B, m):.1f} vs a {a(det, C.ARM_A, m):.1f}, a' {a(det, C.ARM_AP, m):.1f}"
                           for m in ("MOTA", "IDF1")))

    # P2: the advantage over matched SORT is concentrated in partial occlusions
    sp_b, n_p = st(det, C.ARM_B, "partial"); sp_a, _ = st(det, C.ARM_AP, "partial")
    sf_b, n_f = st(det, C.ARM_B, "full"); sf_a, _ = st(det, C.ARM_AP, "full")
    dp, df = sp_b - sp_a, sf_b - sf_a
    if min(n_p, n_f) < 10:
        v2 = "NOT TESTABLE (fewer than 10 events in a stratum)"
    else:
        v2 = "HELD" if (dp > 0 and dp > df) else "DID NOT HOLD"
    out["P2 advantage concentrated in partial occlusions"] = dict(
        verdict=v2, evidence=f"S(b)-S(a') partial {dp:+.3f} ({n_p} events), full {df:+.3f} ({n_f} events)")

    # P3: the advantage vanishes on oracle boxes, which have no low-score tier
    pr = P[(P.A == C.ARM_B) & (P.B == C.ARM_AP)].set_index("input")
    d_det, d_or = float(pr.loc[det, "diff"]), float(pr.loc["oracle", "diff"])
    lo, hi = float(pr.loc["oracle", "lo"]), float(pr.loc["oracle", "hi"])
    dlo = float(pr.loc[det, "lo"])
    if dlo <= 0:
        v3 = "NOT TESTABLE (no clear advantage on detector boxes to vanish)"
    else:
        v3 = "HELD" if (lo <= 0 <= hi) else "DID NOT HOLD"
    out["P3 advantage vanishes with oracle boxes"] = dict(
        verdict=v3, evidence=f"S(b)-S(a') YOLOv8 {d_det:+.3f} (CI low {dlo:+.3f}); oracle {d_or:+.3f} (95% CI {lo:+.3f} to {hi:+.3f})")

    # P4: switching the 2nd association off lowers survival (on detector boxes)
    pc = P[(P.input == det) & (P.A == C.ARM_B) & (P.B == C.ARM_C)].iloc[0]
    if pc.lo > 0:
        v4 = "HELD"
    elif pc.hi < 0:
        v4 = "DID NOT HOLD (reversed)"
    elif abs(pc["diff"]) < 1e-12 and abs(pc.hi - pc.lo) < 1e-12:
        v4 = "DID NOT HOLD (no difference)"
    else:
        v4 = "INCONCLUSIVE (95% CI includes 0)"
    out["P4 removing the 2nd association lowers survival"] = dict(
        verdict=v4, evidence=f"S(b)-S(c) {pc['diff']:+.3f} (95% CI {pc.lo:+.3f} to {pc.hi:+.3f}, {pc.events} events)")

    # Pre-registered criterion: >= half of ByteTrack's switch reduction vs a' is inside events
    s_ap = SW[(SW.input == det) & (SW.arm == C.ARM_AP)].iloc[0]
    s_b = SW[(SW.input == det) & (SW.arm == C.ARM_B)].iloc[0]
    red, red_in = int(s_ap.switches - s_b.switches), int(s_ap.inside_events - s_b.inside_events)
    if red <= 0:
        v, ev = "NOT MET", f"ByteTrack did not reduce switches against a' ({int(s_b.switches)} vs {int(s_ap.switches)})"
    else:
        share = red_in / red
        v = "MET" if share >= 0.5 else "NOT MET"
        ev = f"reduction {red} switches ({int(s_ap.switches)} -> {int(s_b.switches)}), {red_in} of it inside events ({share:.0%})"
    out["Pre-registered criterion (b vs a')"] = dict(verdict=v, evidence=ev)
    return out


# ----------------------------------------------------------------------------
# occlusion statistics (O5) - same definition (Eq. 1) for every source
# ----------------------------------------------------------------------------
def occlusion_stats(name, seqs, events=None):
    g = pd.concat([s.gt.assign(seq=s.name) for s in seqs], ignore_index=True)
    frames = g.groupby(["seq", "frame"]).size()
    d = dict(source=name, boxes=int(len(g)), frames=int(len(frames)), objects_per_frame=float(frames.mean()),
             share_hidden_50=float((g.occ >= 0.5).mean()), share_hidden_25=float((g.occ >= 0.25).mean()),
             mean_hidden=float(g.occ.mean()), occ_values=g.occ.values,
             by_class={seqs[0].class_names.get(int(c), str(c)): float((gg.occ >= 0.5).mean()) for c, gg in g.groupby("cls")})
    if events is not None and len(events):
        obj_min = len(g) / float(np.mean([s.fps for s in seqs])) / 60.0
        d.update(events_per_object_minute=float(len(events) / obj_min), median_event_frames=float(events.dur.median()),
                 share_objects_ever_occluded=float(events.groupby(["seq"]).gt_id.nunique().sum() /
                                                   g.groupby("seq")["id"].nunique().sum()))
    return d


# ----------------------------------------------------------------------------
# the Indian-detector comparison on our clip (vehicles only)
# ----------------------------------------------------------------------------
def indian_detector(seq, weights, cfg, log, timer):
    """YOLOv8 (COCO) vs UVH-26's YOLO11-X (Bengaluru CCTV) on the clip's vehicles, same trackers."""
    name = "own_clip_vehicles"
    out = os.path.join(cfg["results_dir"], name)
    te = os.path.join(cfg["data_dir"], "work", f"te_{name}")
    shutil.rmtree(te, ignore_errors=True)
    shutil.rmtree(out, ignore_errors=True)          # no stale table from an earlier run can survive
    os.makedirs(f"{out}/tables", exist_ok=True)
    with timer.stage("own clip: Indian detector vs YOLOv8 (vehicles)"):
        vs = D.vehicles_only(seq)
        C.add_occlusion(vs)
        ev = C.extract_events(vs, cfg["evaluation"]["occ_thr"])
        try:
            import torch
            dev = 0 if torch.cuda.is_available() else "cpu"
        except Exception:
            dev = "cpu"
        dcfg = cfg["detector"]
        dets = {"YOLOv8 (COCO)": run_detector(vs, dcfg["weights"], f"{cfg['results_dir']}/detections/{name}/yolov8_vehicles.txt.gz",
                                              dcfg["conf"], [1, 2, 3, 5, 7], dcfg["imgsz"], dev, log),
                "UVH-26 YOLO11-X": run_detector(vs, weights, f"{cfg['results_dir']}/detections/{name}/uvh26_yolo11x.txt.gz",
                                                dcfg["conf"], None, dcfg["imgsz"], dev, log)}
        C.write_gt_for_trackeval(vs, te)
        rows, names = [], {}
        for dn, d in dets.items():
            for arm in (C.ARM_AP, C.ARM_B):
                trk = C.make_arms(vs.fps)[arm](d, 1, vs.n_frames)
                tn = f"{'uvh' if 'UVH' in dn else 'v8'}__{C.ARM_CODE[arm]}"
                names[tn] = (dn, arm)
                C.write_tracks_for_trackeval(trk, vs, tn, te)
                e = C.score_events(ev, C.match_frames(vs.gt, trk), cfg["evaluation"]["w_after"])
                rows.append(dict(detector=dn, arm=arm, S=C.survival(e), events=int((e.outcome != "untracked").sum())))
        m = C.trackeval_scores([vs], list(names), te)
        m = m[m.seq == "ALL"]
        T = pd.DataFrame(rows).merge(m.assign(detector=m.tracker.map(lambda t: names[t][0]),
                                              arm=m.tracker.map(lambda t: names[t][1]))
                                     [["detector", "arm", "MOTA", "IDF1", "HOTA", "IDSW", "FP", "FN"]], on=["detector", "arm"])
        T.to_csv(f"{out}/tables/indian_detector.csv", index=False)
        log.info(f"Indian detector comparison (vehicles only)\n{T.round(2).to_string(index=False)}")
    return T


# ----------------------------------------------------------------------------
# annotator agreement (proposal, control 5): a second, blind annotation of part of the clip
# ----------------------------------------------------------------------------
def annotator_agreement(seq, path, cfg, log, timer):
    """Score a blind re-annotation of a stretch of our clip against the main annotation, with the
    same TrackEval code as the trackers (the first pass plays the ground truth)."""
    with timer.stage("own clip: annotator agreement"):
        g2, _ = D._read_cvat_mot(path)
        g2 = g2[g2.flag != 0]
        f0, f1 = int(g2.frame.min()), int(g2.frame.max())
        g1 = seq.gt[(seq.gt.frame >= f0) & (seq.gt.frame <= f1)].copy()
        g1["frame"] -= f0 - 1
        sub = C.Sequence(seq.name + "-agree", g1, g1.copy(), f1 - f0 + 1, seq.fps, seq.width, seq.height)
        trk = g2[["frame", "id", "x", "y", "w", "h"]].to_numpy(float)
        trk[:, 0] -= f0 - 1
        trk = np.c_[trk, np.ones(len(trk))]
        te = os.path.join(cfg["data_dir"], "work", "te_agreement")
        shutil.rmtree(te, ignore_errors=True)
        C.write_gt_for_trackeval(sub, te)
        C.write_tracks_for_trackeval(trk, sub, "second_pass", te)
        r = C.trackeval_scores([sub], ["second_pass"], te)
        r = r[r.seq == "ALL"].iloc[0]
        out = dict(frames=f"{f0}-{f1}", seconds=round((f1 - f0 + 1) / seq.fps, 1),
                   objects_first=int(g1["id"].nunique()), objects_second=int(g2["id"].nunique()),
                   IDF1=round(float(r.IDF1), 1), IDSW=int(r.IDSW), MOTA=round(float(r.MOTA), 1),
                   HOTA=round(float(r.HOTA), 1))
        os.makedirs(os.path.join(cfg["results_dir"], "own_clip", "tables"), exist_ok=True)
        pd.DataFrame([out]).to_csv(os.path.join(cfg["results_dir"], "own_clip", "tables", "annotator_agreement.csv"),
                                   index=False)
        log.info(f"annotator agreement (frames {f0}-{f1}): {out}")
        return out
