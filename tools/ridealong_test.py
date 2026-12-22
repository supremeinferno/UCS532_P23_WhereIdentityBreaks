"""
tools/ridealong_test.py - v2 prototype test of ride-along on FastTracker-MOT (12 videos).

Settings, arms and the decision rule are fixed in docs/v2_ridealong_preregistration.md.
Inputs: v1's cached YOLOv8m detections (primary) and the oracle (upper bound only).
Needs only the ground truth in data/traffic/<video>/ (gt/gt.txt, gt/labels.txt, seqinfo.ini);
no frames. Writes runs/v2/ridealong/ (not committed).

    python tools/ridealong_test.py [--workers 8]
"""
import os, sys, glob, json, time, argparse, shutil
from multiprocessing import Pool
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (ROOT, os.path.join(ROOT, "data/ext"), os.path.join(ROOT, "data/ext/TrackEval")):
    if p not in sys.path:
        sys.path.insert(0, p)
from p23 import core as C, data as D, ridealong as RA

SMALL = {1, 7, 8, 14}            # person, bike, motorbike, pm
BIG = {2, 3, 4, 5, 13}           # bus_small, bus_big, truck_small, truck_big, heavy_equipment
LIVES = (30, 90)                 # frames at 30 fps
VARIANTS = (None,) + RA.MODES    # None = base tracker
W_AFTER, OCC_THR, N_BOOT, SEED = 5, 0.5, 10000, 0
DUR_BINS, DUR_LAB = [0, 5, 15, 30, 90, 1e9], ["1-5", "6-15", "16-30", "31-90", ">90"]
PRIMARY = dict(input="YOLOv8", host="ocsort", L=90, variant="ride", set="target")


def arm_name(host, L, variant):
    return f"{host}_L{L}_{variant or 'base'}"


def entry_id(match, gid, start, lookback=5):
    for f in range(start - 1, start - 1 - lookback, -1):
        t = match.get(f, {}).get(gid)
        if t is not None:
            return t
    return None


def one_video(args):
    """Every arm on one video, both inputs. Writes TrackEval files; returns event outcomes."""
    seq_dir, te, out = args
    t0 = time.time()
    s = D.load_traffic_sequence(seq_dir)
    C.add_occlusion(s)
    ev = C.extract_events(s, OCC_THR)
    ev["target"] = ev.cls.isin(SMALL) & ev.occluder_cls.isin(BIG)
    C.write_gt_for_trackeval(s, te)
    inputs = {"YOLOv8": C.load_detections(f"{ROOT}/results/detections/traffic/{s.name}_yolov8.txt.gz"),
              "oracle": C.oracle_detections(s, OCC_THR)}
    rows, att = [], []
    for inp, dets in inputs.items():
        arms = {"bytetrack_ref": (lambda: (C.run_byte(dets, 1, s.n_frames, s.fps, 30), []))}
        for L in LIVES:
            life = int(round(L * s.fps / 30.0))
            for v in VARIANTS:
                arms[arm_name("sort", L, v)] = (lambda life=life, v=v: RA.run_sort_ra(dets, 1, s.n_frames, life, v))
                arms[arm_name("ocsort", L, v)] = (lambda life=life, v=v: RA.run_ocsort_ra(
                    dets, 1, s.n_frames, life, v, size=(s.height, s.width)))
        for arm, fn in arms.items():
            trk, log = fn()
            C.write_tracks_for_trackeval(trk, s, f"{inp}__{arm}", te)
            m = C.match_frames(s.gt, trk)
            lg = pd.DataFrame(log)
            for r in ev.itertuples():
                e = entry_id(m, r.gt_id, r.start)
                o = C.outcome(m, r.gt_id, r.start, r.end, W_AFTER)
                rode = False
                if e is not None and len(lg):
                    g = lg[(lg.track == e) & (lg.frame <= r.end) & (lg.end >= r.start - W_AFTER)]
                    rode = bool(len(g))
                rows.append((s.name, r.gt_id, r.start, inp, arm, o, rode))
            if len(lg):
                why = lg.why.value_counts().to_dict()
                att.append(dict(seq=s.name, input=inp, arm=arm, attachments=len(lg),
                                matched_again=why.get("matched again", 0), occluder_deleted=why.get("occluder deleted", 0),
                                track_deleted=why.get("track deleted", 0), median_cover=float(lg.cover.median())))
                lg.assign(seq=s.name, input=inp, arm=arm).to_csv(
                    f"{out}/attachments/{s.name}__{inp}__{arm}.csv.gz", index=False)
    oc = pd.DataFrame(rows, columns=["seq", "gt_id", "start", "input", "arm", "outcome", "rode"])
    print(f"  {s.name}: {len(ev)} events ({int(ev.target.sum())} target), {time.time() - t0:.0f}s", flush=True)
    return ev, oc, pd.DataFrame(att), (s.name, s.n_frames)


class _Seq:
    def __init__(self, name, n):
        self.name, self.n_frames = name, n


def score_chunk(args):
    seqinfo, trackers, te = args
    return C.trackeval_scores([_Seq(*x) for x in seqinfo], trackers, te)


def boot(kept, video, kept_b=None):
    return C.fast_cluster_boot(kept, video, N_BOOT, SEED, kept_b=kept_b)


def mcnemar_exact(a_kept, b_kept):
    """Exact McNemar: two-sided binomial test on the discordant pairs, at every sample size
    (core.mcnemar switches to chi-square from 25 pairs; the pre-registration fixes the exact test)."""
    from scipy.stats import binomtest
    a = np.asarray(a_kept, bool); b = np.asarray(b_kept, bool)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    p = 1.0 if n10 + n01 == 0 else float(binomtest(n10, n10 + n01, 0.5).pvalue)
    return dict(only_a=n10, only_b=n01, p=p, test="exact binomial")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs/v2/ridealong"))
    a = ap.parse_args()
    out, te = a.out, os.path.join(a.out, "te")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(f"{out}/attachments", exist_ok=True)
    C.setup_public_code(os.path.join(ROOT, "data/ext"))
    dirs = sorted(d.rstrip("/") for d in glob.glob(f"{ROOT}/data/traffic/*/") if os.path.exists(f"{d}/gt/gt.txt"))
    t0 = time.time()
    print(f"{len(dirs)} videos, {a.workers} workers", flush=True)
    with Pool(a.workers) as pool:
        res = pool.map(one_video, [(d, te, out) for d in dirs], chunksize=1)
    ev = pd.concat([r[0] for r in res], ignore_index=True)
    oc = pd.concat([r[1] for r in res], ignore_index=True)
    att = pd.concat([r[2] for r in res], ignore_index=True)
    seqinfo = [r[3] for r in res]
    ev.to_csv(f"{out}/events.csv", index=False)
    att.to_csv(f"{out}/attachments_per_video.csv", index=False)
    oc = oc.merge(ev[["seq", "gt_id", "start", "end", "dur", "max_occ", "cls", "occluder_cls", "target"]],
                  on=["seq", "gt_id", "start"], how="left")
    oc.to_csv(f"{out}/outcomes.csv.gz", index=False)
    print(f"tracking done in {time.time() - t0:.0f}s; TrackEval ...", flush=True)

    # ---- TrackEval guard metrics -------------------------------------------------
    t1 = time.time()
    names = sorted({f"{i}__{r}" for i, r in oc[["input", "arm"]].drop_duplicates().itertuples(index=False)})
    chunks = [names[k::a.workers] for k in range(a.workers) if names[k::a.workers]]
    with Pool(len(chunks)) as pool:
        M = pd.concat(pool.map(score_chunk, [(seqinfo, c, te) for c in chunks]), ignore_index=True)
    M.insert(0, "arm", M.tracker.str.split("__").str[1])
    M.insert(0, "input", M.tracker.str.split("__").str[0])
    M = M.drop(columns="tracker")
    M.to_csv(f"{out}/trackeval_per_video.csv", index=False)
    MA = M[M.seq == "ALL"].drop(columns="seq").reset_index(drop=True)
    MA.to_csv(f"{out}/trackeval_overall.csv", index=False)
    print(f"TrackEval done in {time.time() - t1:.0f}s", flush=True)

    # ---- survival per arm and event set ------------------------------------------
    oc["dur_bin"] = pd.cut(oc.dur, DUR_BINS, labels=DUR_LAB).astype(str)
    sets = {"all": lambda d: d, "target": lambda d: d[d.target], "full": lambda d: d[d.max_occ >= 0.9]}
    sets.update({f"dur {b}": (lambda d, b=b: d[d.dur_bin == b]) for b in DUR_LAB})
    rows = []
    for (inp, arm), d in oc.groupby(["input", "arm"]):
        for sn, f in sets.items():
            u = f(d); u = u[u.outcome != "untracked"]
            k = (u.outcome == "kept").values
            lo, hi = boot(k, u.seq.values) if len(u) else (np.nan, np.nan)
            rows.append(dict(input=inp, arm=arm, set=sn, events=len(u), kept=int(k.sum()),
                             switched=int((u.outcome == "switched").sum()), lost=int((u.outcome == "lost").sum()),
                             S=float(k.mean()) if len(u) else np.nan, S_lo=lo, S_hi=hi,
                             rode=int(u.rode.sum()), videos=int(u.seq.nunique())))
    SV = pd.DataFrame(rows)
    SV.to_csv(f"{out}/survival.csv", index=False)

    # ---- paired: each variant vs its base (same host, same L, same input) -----------
    piv = oc.pivot_table(index=["seq", "gt_id", "start", "input"], columns="arm", values="outcome", aggfunc="first")
    info = oc.drop_duplicates(["seq", "gt_id", "start"]).set_index(["seq", "gt_id", "start"])[["target", "max_occ"]]
    rows = []
    for inp in ("YOLOv8", "oracle"):
        P = piv.xs(inp, level="input")
        P = P.join(info, how="left")
        for host in ("ocsort", "sort"):
            for L in LIVES:
                base = arm_name(host, L, None)
                mb = MA[(MA.input == inp) & (MA.arm == base)].iloc[0]
                for v in RA.MODES:
                    arm = arm_name(host, L, v)
                    mv = MA[(MA.input == inp) & (MA.arm == arm)].iloc[0]
                    for sn in ("target", "all", "full"):
                        d = P if sn == "all" else (P[P.target] if sn == "target" else P[P.max_occ >= 0.9])
                        ok = (d[arm] != "untracked") & (d[base] != "untracked")
                        d = d[ok]
                        ka, kb = (d[arm] == "kept").values, (d[base] == "kept").values
                        vid = d.index.get_level_values("seq").values
                        lo, hi = boot(ka, vid, kb) if len(d) else (np.nan, np.nan)
                        mc = mcnemar_exact(ka, kb)
                        rows.append(dict(input=inp, host=host, L=L, variant=v, set=sn, events=len(d),
                                         videos=int(len(set(vid))), S_variant=float(ka.mean()) if len(d) else np.nan,
                                         S_base=float(kb.mean()) if len(d) else np.nan,
                                         diff=float(ka.mean() - kb.mean()) if len(d) else np.nan, lo=lo, hi=hi,
                                         only_variant=mc["only_a"], only_base=mc["only_b"], p=mc["p"], test=mc["test"],
                                         switched_variant=int((d[arm] == "switched").sum()),
                                         switched_base=int((d[base] == "switched").sum()),
                                         HOTA_diff=float(mv.HOTA - mb.HOTA), IDF1_diff=float(mv.IDF1 - mb.IDF1),
                                         IDSW_variant=int(mv.IDSW), IDSW_base=int(mb.IDSW)))
    PR = pd.DataFrame(rows)

    # ---- the pre-registered decision, for every comparison (only one is primary) ---
    def verdict(g):
        t = g[g.set == "target"].iloc[0]; al = g[g.set == "all"].iloc[0]
        guards = {"all-events survival drop <= 0.01": bool(al["diff"] >= -0.01),
                  "HOTA drop <= 0.5": bool(t.HOTA_diff >= -0.5),
                  "IDSW rise <= 2%": bool(t.IDSW_variant <= 1.02 * t.IDSW_base),
                  "target 'switched' rise <= max(1, 5% of paired)":
                      bool(t.switched_variant - t.switched_base <= max(1.0, 0.05 * t.events))}
        if t["diff"] <= 0 or not all(guards.values()):
            v = "NO-GO"
        elif t["diff"] >= 0.05 and t.p < 0.05:
            v = "PROMISING"
        else:
            v = "WEAK"
        return v, guards
    vrows = []
    for key, g in PR.groupby(["input", "host", "L", "variant"]):
        v, guards = verdict(g)
        vrows.append(dict(zip(["input", "host", "L", "variant"], key), verdict=v,
                          guards_failed="; ".join(k for k, ok in guards.items() if not ok) or "none"))
    VD = pd.DataFrame(vrows)
    PR = PR.merge(VD, on=["input", "host", "L", "variant"])
    PR.to_csv(f"{out}/paired.csv", index=False)
    VD.to_csv(f"{out}/verdicts.csv", index=False)

    pm = PR[(PR.input == PRIMARY["input"]) & (PR.host == PRIMARY["host"]) & (PR.L == PRIMARY["L"])
            & (PR.variant == PRIMARY["variant"])]
    prim = pm[pm.set == "target"].iloc[0].to_dict()
    gfail = prim["guards_failed"]
    summary = dict(primary=PRIMARY, verdict=prim["verdict"], guards_failed=gfail,
                   target=dict((k, prim[k]) for k in ("events", "videos", "S_variant", "S_base", "diff", "lo", "hi",
                                                      "only_variant", "only_base", "p", "test",
                                                      "switched_variant", "switched_base")),
                   all_events=pm[pm.set == "all"].iloc[0][["events", "S_variant", "S_base", "diff", "lo", "hi"]].to_dict(),
                   HOTA_diff=prim["HOTA_diff"], IDSW_variant=prim["IDSW_variant"], IDSW_base=prim["IDSW_base"],
                   events_total=int(len(ev)), target_events=int(ev.target.sum()),
                   target_videos=int(ev[ev.target].seq.nunique()), minutes=round(time.time() - t0) / 60)
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1, default=float)

    # per-video view of the primary comparison
    P = piv.xs(PRIMARY["input"], level="input").join(info)
    a_, b_ = arm_name("ocsort", 90, "ride"), arm_name("ocsort", 90, None)
    d = P[P.target & (P[a_] != "untracked") & (P[b_] != "untracked")]
    pv = pd.DataFrame({"events": d.groupby(level="seq").size(),
                       "kept_ride": (d[a_] == "kept").groupby(level="seq").sum(),
                       "kept_base": (d[b_] == "kept").groupby(level="seq").sum()})
    pv.to_csv(f"{out}/primary_per_video.csv")

    pd.set_option("display.width", 220)
    print("\nTrackEval (all GT, ignore regions skipped)")
    print(MA[["input", "arm", "HOTA", "IDF1", "MOTA", "IDSW"]].round(2).to_string(index=False))
    print("\nSurvival on target events")
    print(SV[SV.set == "target"][["input", "arm", "events", "kept", "switched", "lost", "S", "S_lo", "S_hi", "rode"]]
          .round(3).to_string(index=False))
    print("\nPaired: variant vs base (target events)")
    print(PR[PR.set == "target"][["input", "host", "L", "variant", "events", "S_variant", "S_base", "diff", "lo", "hi",
                                  "only_variant", "only_base", "p", "HOTA_diff", "verdict", "guards_failed"]]
          .round(3).to_string(index=False))
    print("\nPrimary per video\n", pv.to_string())
    print("\nSUMMARY", json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
