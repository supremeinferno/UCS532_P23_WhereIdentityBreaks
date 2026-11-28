"""
p23/export.py - one source of truth for every reported number.

Writes, from the result tables:
  results/summary.json        every headline number (read by the slide generator)
  results/tables/*.tex        the report's tables (\\input by report/main.tex)
  results/RESULTS.md          a readable summary
  README.md                   the results block between the RESULTS markers
So the report, the README and the slides cannot disagree with the logs.
"""
import os, re, json
import numpy as np
import pandas as pd

from . import core as C
from .util import dump

SHORT = {C.ARM_A: "SORT (default)", C.ARM_AP: "SORT, matched lifetime", C.ARM_B: "ByteTrack",
         C.ARM_C: "ByteTrack, no 2nd round", C.ARM_O: "OC-SORT"}
SLICE_NAME = {"dancetrack": "DanceTrack (val subset)", "traffic": "Dense traffic (FastTracker)",
              "own_clip": "Own clip (Patiala)"}


def _f(x, d=1):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def _tex_escape(s):
    return str(s).replace("%", r"\%").replace("_", r"\_").replace("&", r"\&").replace("#", r"\#").replace("->", r"$\rightarrow$").replace("<", r"$<$").replace(">", r"$>$")


def _tex_table(path, header, rows, colspec, note=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    L = [r"\begin{tabular}{" + colspec + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        L.append(r"\midrule" if r == "MID" else " & ".join(str(c) for c in r) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(L) + "\n")


def build(results, occ_stats, extra, cfg, env, runtime):
    rd = cfg["results_dir"]
    td = os.path.join(rd, "tables")
    import shutil
    shutil.rmtree(td, ignore_errors=True)            # rebuilt from scratch every run
    os.makedirs(td, exist_ok=True)
    summ = {"seed": cfg["seed"], "environment": env, "runtime_s": runtime, "slices": {}, "occlusion": [], "extra": {}}

    main_rows, oracle_rows, abl_rows, pred_rows, gap_rows, fix_rows, md = [], [], [], [], [], [], []
    for R in results:
        sl = R["slice"]; T = R["tables"]; nm = SLICE_NAME.get(sl, sl)
        A, B, P, SW, FX, ST = T["A"], T["B"], T["P"], T["SW"], T["FX"], T["ST"]
        s = {k: v for k, v in R.items() if k not in ("tables", "occlusion_stats")}
        s["arms"] = {}
        for inp in A.input.unique():
            for arm in A[A.input == inp].arm:
                a = A[(A.input == inp) & (A.arm == arm)].iloc[0]
                b = B[(B.input == inp) & (B.arm == arm)].iloc[0]
                s["arms"].setdefault(inp, {})[SHORT[arm]] = dict(
                    MOTA=round(a.MOTA, 1), IDF1=round(a.IDF1, 1), HOTA=round(a.HOTA, 1), IDSW=int(a.IDSW),
                    S=round(b.S, 3), S_lo=round(b.S_lo, 3), S_hi=round(b.S_hi, 3), events=int(b.events))
        s["paired"] = [dict(input=r.input, A=SHORT[r.A], B=SHORT[r.B], diff=round(r["diff"], 3), lo=round(r.lo, 3),
                            hi=round(r.hi, 3), events=int(r.events), p=round(r.p, 4)) for _, r in P.iterrows()]
        s["switches"] = [dict(input=r.input, arm=SHORT[r.arm], total=int(r.switches), inside_events=int(r.inside_events),
                              occlusion=int(r.occlusion), detector_miss=int(r["detector miss"]),
                              association=int(r.association)) for _, r in SW.iterrows()]
        s["fixes"] = FX.round(3).to_dict("records")
        summ["slices"][sl] = s

        # main table (detector boxes) and oracle table
        for inp, bucket in (("YOLOv8", main_rows), ("oracle", oracle_rows)):
            if bucket:
                bucket.append("MID")
            for arm in [C.ARM_A, C.ARM_AP, C.ARM_B, C.ARM_C, C.ARM_O]:
                a = A[(A.input == inp) & (A.arm == arm)]
                b = B[(B.input == inp) & (B.arm == arm)]
                if not len(a):
                    continue
                a, b = a.iloc[0], b.iloc[0]
                bucket.append([nm if arm == C.ARM_A else "", SHORT[arm], _f(a.MOTA), _f(a.IDF1), _f(a.HOTA),
                               int(a.IDSW), f"{_f(b.S, 2)} [{_f(b.S_lo, 2)}, {_f(b.S_hi, 2)}]"])
        # ablation
        for inp in ("YOLOv8", "oracle"):
            for arm in (C.ARM_B, C.ARM_C):
                a = A[(A.input == inp) & (A.arm == arm)].iloc[0]
                g = lambda d: ST[(ST.input == inp) & (ST.arm == arm) & (ST.stratum == "depth") & (ST.value == d)]
                gp, gf = g("partial"), g("full")
                abl_rows.append([nm if (inp == "YOLOv8" and arm == C.ARM_B) else "", inp, SHORT[arm],
                                 f"{_f(gp.S.iloc[0], 2) if len(gp) else '--'} ({int(gp.events.iloc[0]) if len(gp) else 0})",
                                 f"{_f(gf.S.iloc[0], 2) if len(gf) else '--'} ({int(gf.events.iloc[0]) if len(gf) else 0})",
                                 int(a.IDSW), _f(a.MOTA), _f(a.IDF1)])
        # predictions
        for k, v in R["predictions"].items():
            pred_rows.append([nm, _tex_escape(k), _tex_escape(v["verdict"]), _tex_escape(v["evidence"])])
        # gap sweep
        gs = pd.read_csv(os.path.join(rd, sl, "tables", "gap_sweep.csv"), index_col=0) \
            if os.path.exists(os.path.join(rd, sl, "tables", "gap_sweep.csv")) else None
        if gs is not None:
            ks = [c for c in gs.columns if c not in ("k50",) and c != "0"]
            order = lambda a: (["SORT", "ByteTrack", "OC-SORT"].index(a.split(",")[0]) if a.split(",")[0] in
                               ("SORT", "ByteTrack", "OC-SORT") else 9, 0 if ("default" in a or "matched" in a) else 1)
            gs = gs.loc[sorted(gs.index, key=order)]
            if gap_rows:
                gap_rows.append("MID")
            for j, (arm, r) in enumerate(gs.iterrows()):
                gap_rows.append([nm if j == 0 else "", arm] + [_f(r[k], 2) for k in ks] + [_tex_escape(_k50(r["k50"]))])
            summ["slices"][sl]["gap_sweep"] = {arm: {k: (None if pd.isna(r[k]) else round(float(r[k]), 3)) for k in ks} | {"k50": str(r["k50"])}
                                              for arm, r in gs.iterrows()}
            gap_hdr = ["Data", "Arm"] + [f"k={k}" for k in ks] + [r"$k_{50}$"]
        for _, r in FX.iterrows():
            fix_rows.append([nm, _tex_escape(r.setting), _f(r.S, 2), int(r.IDSW), _f(r.IDF1), _f(r.MOTA), int(r.FP), int(r.FN)])

    hdr = ["Data", "Arm", "MOTA", "IDF1", "HOTA", "IDSW", "S [95\\% CI]"]
    _tex_table(f"{td}/main_table.tex", hdr, main_rows, "llrrrrl")
    _tex_table(f"{td}/oracle_table.tex", hdr, oracle_rows, "llrrrrl")
    _tex_table(f"{td}/ablation.tex", ["Data", "Boxes", "Arm", "S partial (n)", "S full (n)", "IDSW", "MOTA", "IDF1"],
               abl_rows, "lllllrrr")
    _tex_table(f"{td}/predictions.tex", ["Data", "Prediction (proposal, Oct)", "Outcome", "Evidence"], pred_rows,
               "p{1.6cm}p{3.9cm}p{3.1cm}p{7.6cm}")
    if gap_rows:
        _tex_table(f"{td}/gap_sweep.tex", gap_hdr, gap_rows, "ll" + "r" * (len(gap_hdr) - 2))
    _tex_table(f"{td}/fixes.tex", ["Data", "Setting", "S", "IDSW", "IDF1", "MOTA", "FP", "FN"], fix_rows, "llrrrrrr")

    # occlusion statistics (O5)
    occ_rows = []
    for o in occ_stats:
        summ["occlusion"].append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items() if k != "occ_values"})
        occ_rows.append([_tex_escape(o["source"]), f"{o['boxes']:,}", _f(o["objects_per_frame"]),
                         _f(100 * o["share_hidden_50"]), _f(100 * o["share_hidden_25"]), _f(o["mean_hidden"], 3),
                         _f(o.get("events_per_object_minute"), 2) if o.get("events_per_object_minute") else "--"])
    _tex_table(f"{td}/occlusion.tex", ["Source", "Boxes", "Obj./frame", r"\% $\geq$50\% hidden", r"\% $\geq$25\% hidden",
                                       "Mean hidden", "Events / obj.-min"], occ_rows, "lrrrrrr")
    if extra.get("indian_detector") is not None:
        T = extra["indian_detector"]
        summ["extra"]["indian_detector"] = T.round(3).to_dict("records")
        _tex_table(f"{td}/indian_detector.tex", ["Detector", "Arm", "MOTA", "IDF1", "HOTA", "IDSW", "S"],
                   [[r.detector, SHORT[r.arm], _f(r.MOTA), _f(r.IDF1), _f(r.HOTA), int(r.IDSW), _f(r.S, 2)]
                    for _, r in T.iterrows()], "llrrrrr")
    summ["extra"].update({k: v for k, v in extra.items() if k != "indian_detector"})
    dump(summ, os.path.join(rd, "summary.json"))
    _macros(summ, os.path.join(td, "numbers.tex"), rd)
    _markdown(summ, results, occ_stats, cfg, env, runtime)
    return summ


_SL = {"dancetrack": "DT", "traffic": "TR", "own_clip": "OWN"}
_ARM = {"SORT (default)": "a", "SORT, matched lifetime": "ap", "ByteTrack": "b",
        "ByteTrack, no 2nd round": "c", "OC-SORT": "o"}
_PAIR = {"ByteTrack|SORT, matched lifetime": "BvsAP", "ByteTrack|SORT (default)": "BvsA",
         "ByteTrack|ByteTrack, no 2nd round": "BvsC", "OC-SORT|ByteTrack": "OvsB"}


def _k50(v):
    """k50 is a number of frames, or a bound such as '<2' / '>60'; numbers get one decimal."""
    try:
        return f"{float(v):.1f}"
    except (TypeError, ValueError):
        return str(v)


def _macros(summ, path, rd=None):
    """Every number the report's TEXT uses, as a LaTeX macro (e.g. \\DTbIDFone).
    The report never contains a hand-typed result, so it cannot drift from the logs."""
    def name(*parts):
        n = "".join(parts)
        for d, w in zip("0123456789", ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")):
            n = n.replace(d, w)
        return re.sub(r"[^A-Za-z]", "", n)
    M = {"Seed": summ["seed"], "RuntimeMin": f"{sum(summ['runtime_s'].values()) / 60:.0f}",
         "GPU": _tex_escape(summ["environment"].get("gpu", "?"))}
    for sl, s in summ["slices"].items():
        P = _SL.get(sl, name(sl).upper())
        M[P + "Seqs"] = len(s.get("sequences", []))
        M[P + "Frames"] = s.get("frames", "--")
        M[P + "Events"] = s.get("events", "--")
        for k, kk in (("control_perfect", "CtrlPerfect"), ("control_swap", "CtrlSwap"),
                      ("zero_gap_control", "CtrlZeroGap"), ("gate1_events", "GateOne")):
            M[P + kk] = _tex_escape(s.get(k, "--"))
        fps = sorted(set(s.get("fps") or []))
        M[P + "Fps"] = "--" if not fps else (f"{fps[0]:g}" if len(fps) == 1 else f"{fps[0]:g}--{fps[-1]:g}")
        gt = s.get("gap_targets", {})
        if gt:
            M[P + "GapTargets"] = gt.get("n", "--")
            M[P + "GapTargetsMin"] = min(gt.get("per_k", {"x": "--"}).values())
        for i, fx in enumerate(s.get("fixes", [])):
            for k, d in (("S", 3), ("IDSW", 0), ("IDF1", 1), ("MOTA", 1), ("HOTA", 1), ("FP", 0), ("FN", 0)):
                M[name(P, "Fix", str(i), k)] = f"{fx[k]:.{d}f}" if d else int(fx[k])
        # event outcomes and FP/FN per arm, read from this run's tables
        if rd:
            import pandas as _pd
            for fn, cols in (("event_survival.csv", ("kept", "switched", "lost", "untracked")),
                             ("metrics_overall.csv", ("FP", "FN"))):
                fp = os.path.join(rd, sl, "tables", fn)
                if os.path.exists(fp):
                    for _, r in _pd.read_csv(fp).iterrows():
                        if r.arm in SHORT and SHORT[r.arm] in _ARM:
                            suf = "" if r.input == "YOLOv8" else "Or"
                            for c in cols:
                                M[name(P, _ARM[SHORT[r.arm]], c if c.isupper() else c.capitalize(), suf)] = int(r[c])
        cs = s.get("case_study", {})
        M[P + "SwB"] = cs.get("switches_ByteTrack_YOLOv8", "--")
        for inp, arms in s["arms"].items():
            suf = "" if inp == "YOLOv8" else "Or"
            for arm, v in arms.items():
                a = _ARM[arm]
                for k in ("MOTA", "IDF1", "HOTA"):
                    M[name(P, a, k, suf)] = f"{v[k]:.1f}"
                M[name(P, a, "IDSW", suf)] = v["IDSW"]
                M[name(P, a, "S", suf)] = f"{v['S']:.2f}"
                M[name(P, a, "CI", suf)] = f"[{v['S_lo']:.2f}, {v['S_hi']:.2f}]"
        for r in s["paired"]:
            k = _PAIR.get(f"{r['A']}|{r['B']}")
            if k:
                suf = "" if r["input"] == "YOLOv8" else "Or"
                M[name(P, "d", k, suf)] = f"{r['diff']:+.2f}"
                M[name(P, "d", k, "CI", suf)] = f"[{r['lo']:+.2f}, {r['hi']:+.2f}]"
        for r in s["switches"]:
            if r["input"] == "YOLOv8" and r["arm"] in _ARM:
                a = _ARM[r["arm"]]
                for k, kk in (("total", "SwTotal"), ("occlusion", "SwOcc"), ("detector_miss", "SwMiss"),
                              ("association", "SwAssoc"), ("inside_events", "SwInside")):
                    M[name(P, a, kk)] = r[k]
        for i, (k, v) in enumerate(s.get("predictions", {}).items()):
            M[name(P, "Pred", str(i + 1))] = _tex_escape(v["verdict"])
        for arm, g in s.get("gap_sweep", {}).items():          # e.g. \\DTKfiftyByteTrackLong
            kind = "Def" if ("default" in arm or "matched" in arm) else "Long"
            M[name(P, "Kfifty", arm.split(",")[0], kind)] = _tex_escape(_k50(g["k50"]))
    ag = summ["extra"].get("annotator_agreement")
    if isinstance(ag, dict):
        for k in ("IDF1", "IDSW", "MOTA", "HOTA", "seconds"):
            M[name("Agree", k)] = ag[k]
    for o in summ["occlusion"]:
        P = {"DanceTrack": "DT", "Own clip": "OWN", "UVH-26": "UVH", "FastTracker": "TR"}.get(
            o["source"].split(" val")[0].split(",")[0].split(" traffic")[0], None)
        if P:
            M[P + "HiddenFifty"] = f"{100 * o['share_hidden_50']:.1f}"
            M[P + "ObjPerFrame"] = f"{o['objects_per_frame']:.1f}"
    # a slice that did not run still gets every macro ("--"), so the report always compiles
    for k in list(M):
        if k.startswith("DT"):
            M.setdefault("OWN" + k[2:], "--")
            M.setdefault("TR" + k[2:], "--")
    for k in ("UVHHiddenFifty", "UVHObjPerFrame", "AgreeIDFone", "AgreeIDSW", "AgreeMOTA", "AgreeHOTA", "Agreeseconds"):
        M.setdefault(k, "--")
    L = ["% generated by p23/export.py from results/summary.json - do not edit"]
    L += [f"\\providecommand{{\\{k}}}{{}}\\renewcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())]
    open(path, "w").write("\n".join(L) + "\n")


def _markdown(summ, results, occ_stats, cfg, env, runtime):
    rd = cfg["results_dir"]
    L = ["| Data | Arm | MOTA | IDF1 | HOTA | IDSW | S (event survival) [95% CI] |", "|---|---|---|---|---|---|---|"]
    for sl, s in summ["slices"].items():
        for arm, v in s["arms"].get("YOLOv8", {}).items():
            L.append(f"| {SLICE_NAME.get(sl, sl)} | {arm} | {v['MOTA']:.1f} | {v['IDF1']:.1f} | {v['HOTA']:.1f} | "
                     f"{v['IDSW']} | {v['S']:.2f} [{v['S_lo']:.2f}, {v['S_hi']:.2f}] |")
    total = sum(runtime.values())
    hw = (f"**Hardware:** {env.get('gpu')} GPU, {env.get('cpu_count')} CPU cores, {env.get('ram_gb')} GB RAM; "
          f"Python {env.get('python')}, PyTorch {env.get('torch')}, Ultralytics {env.get('ultralytics')}.  \n"
          f"**Runtime of `bash run_all.sh`:** {total / 60:.0f} min in total (per stage: `results/logs/runtime.json`). "
          f"**Seed:** {summ['seed']} (printed at the top of `results/logs/run_all.log`).")
    block = "\n".join(["Detector boxes: YOLOv8m (COCO), cached in `results/detections/`. "
                       "S = share of occlusion events after which the object keeps its identity.", "", *L, "", hw])
    open(os.path.join(rd, "RESULTS.md"), "w").write("# Results\n\n" + block + "\n\n## Pre-declared predictions\n\n" +
        "\n".join(f"- **{sl}** - {k}: **{v['verdict']}** ({v['evidence']})"
                  for sl, s in summ["slices"].items() for k, v in s["predictions"].items()) + "\n")
    rp = "README.md"
    if cfg.get("write_readme", True) and os.path.exists(rp):     # never with --smoke
        t = open(rp).read()
        t2 = re.sub(r"<!-- RESULTS:START -->.*<!-- RESULTS:END -->",
                    "<!-- RESULTS:START -->\n" + block.replace("\\", "\\\\") + "\n<!-- RESULTS:END -->", t, flags=re.S)
        open(rp, "w").write(t2)
