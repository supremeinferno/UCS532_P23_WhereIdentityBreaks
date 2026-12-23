"""
tools/detstudy_report.py - the detection study's result tables as markdown, made straight from the
result files, so that no number is copied by hand into docs/v2_detection_result.md.

    python tools/detstudy_report.py                                # FastTracker: runs/v2/detstudy
    python tools/detstudy_report.py --out runs/v2/detstudy_own     # our clips

Reads results.json (from the analyse stage) and, if present, exploratory_without_487-670.json
(tools/detstudy_explore.py) and results_exploratory.json (tools/detstudy_own.py). Writes
<out>/report_tables.md and prints it.
"""
import os, json, math, argparse

A, B = "UVH-26", "COCO"
VERDICT = {"a higher": "UVH-26 higher", "b higher": "COCO higher",
           "a higher recall but clearly lower precision: no win": "UVH-26 higher recall, clearly lower precision: no win",
           "b higher recall but clearly lower precision: no win": "COCO higher recall, clearly lower precision: no win"}


def _nan(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def f3(x):
    return "–" if _nan(x) else f"{x:.3f}"


def sg(x):
    return "–" if _nan(x) else f"{x:+.3f}"


def ci(c):
    return "–" if not c or any(_nan(v) for v in c) else f"[{c[0]:+.3f}, {c[1]:+.3f}]"


def verdict(r):
    v = r.get("verdict") or r.get("rule_applied_for_comparison") or "–"
    return VERDICT.get(v, v)


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    return out + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]


RULE = "Pre-registered rule, for comparison only"


def paired_table(groups, last="Verdict"):
    head = ["Group", "Videos", "Boxes", "Objects", "Recall UVH-26", "Recall COCO", "UVH-26 minus COCO",
            "95% CI, videos", "95% CI, objects", "Videos higher (UVH-26 / COCO)", "Sign test p", last]
    rows = [(name, r["videos"], r["boxes"], r["objects"], f3(r["recall_a"]), f3(r["recall_b"]), sg(r["diff"]),
             ci(r["ci_videos"]), ci(r["ci_objects"]), f"{r['videos_a_higher']} / {r['videos_b_higher']}",
             f3(r["sign_p"]), verdict(r)) for name, r in groups]
    return table(head, rows)


def gap_cell(x):
    return "–" if not x or _nan(x.get("gap", x.get("value"))) else \
        f"{sg(x.get('gap', x.get('value')))} {ci(x.get('ci_videos'))}, p = {f3(x.get('sign_p'))}"


def per_video_table(r):
    rows = [(v, x["n_all_frames"], x["n"], f3(x["recall_a"]), f3(x["recall_b"]), sg(x["recall_a"] - x["recall_b"]))
            for v, x in sorted(r["per_video"].items())]
    return table(["Video", "Boxes, every frame", "Boxes, evaluated", "Recall UVH-26", "Recall COCO",
                  "UVH-26 minus COCO"], rows)


def gap_table(S):
    rows = []
    for band in ("visible+partly", "visible", "partly"):
        g = S.get(f"near_far_gap_{band}")
        if g is None:
            continue
        cells = [band.replace("+", " or "), g["videos"], g["boxes_near"], g["boxes_far"]]
        for d in (B, A):
            x = g.get(d, {})
            cells += [f3(x.get("recall_near")), f3(x.get("recall_far")), gap_cell(x)]
        cells.append(gap_cell(g.get("gap_difference")))
        rows.append(cells)
    head = ["Hidden-share band", "Videos", "Near boxes", "Far boxes", "COCO near", "COCO far", "COCO gap (far minus near)",
            "UVH-26 near", "UVH-26 far", "UVH-26 gap", "COCO gap minus UVH-26 gap"]
    return table(head, rows)


def recall_table(recs, cols, names):
    rows = [[x[c] for c in cols] + [x["boxes"], f3(x[f"recall_{B}"]), f3(x[f"recall_{A}"])] for x in recs]
    return table(names + ["Boxes, evaluated", "Recall COCO", "Recall UVH-26"], rows)


def render(out):
    R = json.load(open(os.path.join(out, "results.json")))
    S = R["secondary"]
    L = [f"Made by `tools/detstudy_report.py` from `{os.path.join(os.path.basename(out), 'results.json')}`. "
         f"Score threshold {R['operating_point']}.", "",
         f"Videos used: {', '.join(R['videos_used'])}. Left out: {', '.join(R['videos_left_out']) or 'none'}.", "",
         "### Primary comparison (Q2)", ""]
    L += paired_table([("Near, visible or partly hidden", R["primary"])])
    groups = [("Near, visible", S["near_visible"]), ("Near, partly hidden", S["near_partly"]),
              ("Far, visible or partly hidden", S["far"])]
    eq = S.get("equal_precision")
    if eq:
        th = eq["thresholds"]
        groups.append((f"Primary group at equal precision (thresholds UVH-26 {f3(th[A])}, COCO {f3(th[B])})", eq["near"]))
    if "imgsz_1280" in S:
        groups.append(("Primary group at image size 1280", S["imgsz_1280"]["near"]))
    L += ["", "### The other groups and checks (secondary: no verdict of their own)", ""]
    L += paired_table(groups, last=RULE)
    p = R["precision"]
    L += ["", f"Precision at {R['operating_point']}: UVH-26 {f3(p[A])}, COCO {f3(p[B])}."
          + (f" Equal-precision target {f3(eq['precision'])}." if eq else "")
          + (f" At image size 1280: UVH-26 {f3(S['imgsz_1280']['precision'][A])}, COCO {f3(S['imgsz_1280']['precision'][B])}."
             if "imgsz_1280" in S else ""), "",
          "### Primary comparison, video by video", ""]
    L += per_video_table(R["primary"])
    L += ["", "### Q1: far recall minus near recall", ""]
    L += gap_table(S)
    L += ["", "### Recall by box height (visible or partly hidden)", ""]
    L += recall_table(S["by_height"], ["height", "near"], ["Height (px)", "Near or far"])
    L += ["", "### Recall by video, hidden-share band and near or far", ""]
    L += recall_table(S["by_video"], ["video", "vis", "near"], ["Video", "Hidden-share band", "Near or far"])
    m = R["check_mostly_hidden"]
    if m:
        m = m[0]
        flag = max(m[f"recall_{A}"], m[f"recall_{B}"]) > 0.3
        L += ["", "### Check: mostly hidden boxes", "",
              f"{m['boxes']} evaluated boxes; recall COCO {f3(m[f'recall_{B}'])}, UVH-26 {f3(m[f'recall_{A}'])}. "
              + ("**Above 0.3: look for an alignment or matching error before reporting anything else.**" if flag
                 else "Both at or below 0.3, as expected.")]
    p = os.path.join(out, "exploratory_without_487-670.json")
    if os.path.exists(p):
        X = json.load(open(p))
        L += ["", f"### Exploratory: without frames {X['left_out']['frames'][0]}–{X['left_out']['frames'][1]} of "
                  f"`{X['left_out']['video']}`", ""]
        for z in sorted(k for k in X if k.startswith("imgsz_")):
            r = X[z]
            L += [f"Image size {z[6:]}: {r['boxes_left_out']} ground-truth boxes left out, {r['near_boxes_left_out']} of "
                  f"them near and visible or partly hidden. Precision without the stretch: UVH-26 "
                  f"{f3(r['result']['precision'][A])}, COCO {f3(r['result']['precision'][B])}.", ""]
            L += paired_table([(k.replace("_", " ").capitalize(), r["result"][k])
                               for k in ("primary", "near_visible", "near_partly", "far")], last=RULE)
            L += [""]
    p = os.path.join(out, "results_exploratory.json")
    if os.path.exists(p):
        E = json.load(open(p))
        t = E["ticked_boxes"]
        L += ["", "### Exploratory: the scene_hidden tick and pre-labels", "",
              f"Ticked two-wheeler boxes: {t['all']}, of which {t['near_visible_or_partly']} near and visible or partly hidden.", ""]
        groups = [(f"Ticked counted as partly: near, {k[5:]}", v) for k, v in E["ticked_counted_as_partly"].items()]
        groups += [("Primary without ticked boxes", E["primary_without_ticked"]),
                   ("Primary, clips with pre-labels", E["primary_prelabels_true"]),
                   ("Primary, clips without pre-labels", E["primary_prelabels_false"])]
        L += paired_table(groups, last="Verdict (none: exploratory)")
    txt = "\n".join(L).rstrip() + "\n"
    with open(os.path.join(out, "report_tables.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    return txt


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs/v2/detstudy"))
    print(render(ap.parse_args().out))
