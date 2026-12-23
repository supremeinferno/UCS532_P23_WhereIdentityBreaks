"""
tools/detstudy_result_doc.py - the words around the numbers in docs/v2_detection_result.md, written and merged before
the stamped analysis first ran.

    python tools/detstudy_run.py analyse
    python tools/detstudy_explore.py
    python tools/detstudy_report.py
    python tools/detstudy_result_doc.py             # fills the three marked blocks of the document

Every number comes from results.json, exploratory_without_487-670.json and report_tables.md. Which sentence is used
follows from the numbers as printed (3 decimals), so the reading cannot be bent after the fact. It writes nothing if
recall on mostly hidden boxes is above 0.3 (docs/v2_detection_deviations.md: look for the error first), or if the
verdict is one that 3 videos cannot give.
"""
import os, sys, json, math, argparse

A, B = "UVH-26", "COCO"
MARGIN = 0.05                                   # the pre-registration's precision margin (Section 8)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def nan(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def f(x):
    return "–" if nan(x) else f"{x:.3f}"


def sg(x):
    return "–" if nan(x) else f"{x:+.3f}".replace("-", "−")


def ci(c):
    return f"[{sg(c[0])}, {sg(c[1])}]"


def ahead(d):
    """Who is ahead, on the numbers as printed (3 decimals)."""
    return "neither" if nan(d) or round(d, 3) == 0 else A if d > 0 else B


def names(xs):
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def q1_reading(coco, uvh):
    miss = [d for d, x in ((B, coco), (A, uvh)) if round(x, 3) > 0]
    return "So both miss more two-wheelers near a bus or truck than far from one." if len(miss) == 2 else \
           f"So only {miss[0]} misses more two-wheelers near a bus or truck than far from one." if miss else \
           "So neither misses more two-wheelers near a bus or truck than far from one."


def in_short(R):
    p, s, pr = R["primary"], R["secondary"], R["precision"]
    if p["videos"] == 3 and p["verdict"] not in ("no clear difference", "too few boxes or videos: descriptive only"):
        sys.exit(f"STOP: verdict {p['verdict']!r} cannot come from 3 videos")
    L = ["We compared one detector, YOLO11-X, with two sets of weights: **COCO** (everyday photos) and **UVH-26** (Indian "
         "traffic cameras). The question is how many of the two-wheelers near a bus or truck each one finds (recall).", ""]
    L += [f"- **The main comparison.** On FastTracker-MOT, only {p['videos']} videos meet the pre-registered minimum of 50 near "
          f"two-wheeler boxes, so the sign test cannot reach p < 0.05 there (the smallest possible p is 0.25). We report this "
          f"as a first look. UVH-26's recall on near two-wheelers was {f(p['recall_a'])} against COCO's {f(p['recall_b'])}, a "
          f"difference of {sg(p['diff'])} (95% interval over videos {ci(p['ci_videos'])}; UVH-26 higher in "
          f"{p['videos_a_higher']} of {p['videos']} videos)."]
    L += [f"- **Its pre-registered label** is \"{p['verdict']}\". With so few videos the rule could give no other label, whatever "
          "the size of the difference. It does not mean that the two are equally good."]
    gap = pr[A] - pr[B]
    t = (f"- **False alarms.** At the same score threshold, UVH-26's precision was {f(pr[A])} and COCO's {f(pr[B])}. ")
    if abs(gap) > MARGIN:
        lo = B if gap > 0 else A
        t += f"{lo}'s is lower by more than the 0.05 that the rule allows" + \
             (", so part of its extra recall is bought with false alarms. " if ahead(p["diff"]) == lo else
              ", and its recall is not higher either. ")
    else:
        t += "They differ by no more than the 0.05 that the rule allows. "
    e = s.get("equal_precision")
    if e:
        t += f"With both set to the same precision, the recall difference is {sg(e['near']['diff'])}."
    L += [t.rstrip()]
    z = s.get("imgsz_1280")
    if z:
        d, w0, w1 = z["near"]["diff"], ahead(p["diff"]), ahead(z["near"]["diff"])
        how = "the same detector is ahead" if w0 == w1 and w0 != "neither" else \
              "neither is ahead at either size" if w0 == w1 else "the picture changes with image size"
        L += [f"- **Bigger images.** At image size 1280 the recalls are {f(z['near']['recall_a'])} (UVH-26) and "
              f"{f(z['near']['recall_b'])} (COCO), a difference of {sg(d)}: {how}."]
    g = s["near_far_gap_visible+partly"]
    if g["videos"]:
        L += [f"- **Near against far (Q1).** Far recall minus near recall was {sg(g[B]['gap'])} for COCO and {sg(g[A]['gap'])} "
              f"for UVH-26, over {g['videos']} video{'s' * (g['videos'] != 1)}. COCO's gap minus UVH-26's was "
              f"{sg(g['gap_difference']['value'])}. {q1_reading(g[B]['gap'], g[A]['gap'])} Box size may play a part: see the "
              "table by box height."]
    return "\n".join(L)


def shows(R, X):
    p, s = R["primary"], R["secondary"]
    cells = [("near and visible", s["near_visible"]), ("near and partly hidden", s["near_partly"]),
             ("far", s["far"])]
    if s.get("equal_precision"):
        cells.append(("near at equal precision", s["equal_precision"]["near"]))
    if s.get("imgsz_1280"):
        cells.append(("near at image size 1280", s["imgsz_1280"]["near"]))
    cells = [(n, r) for n, r in cells if r["videos"]]
    main, L = ahead(p["diff"]), []
    by = {w: [n for n, r in cells if ahead(r["diff"]) == w] for w in (A, B, "neither")}
    if main != "neither" and len(by[main]) == len(cells):
        L += [f"- **The direction is the same everywhere.** {main} is ahead in the main comparison and in all {len(cells)} other "
              "groups and checks."]
    else:
        t = f"- **The direction is not the same everywhere.** In the main comparison {main} is ahead."
        for w in (A, B, "neither"):
            if by[w]:
                t += f" {w[0].upper() + w[1:]} is ahead for two-wheelers {names(by[w])}."
        L += [t]
    n, a, b = p["videos"], p["videos_a_higher"], p["videos_b_higher"]
    L += ["- **The videos " + (f"agree.** {A if a else B} is higher in all {n}." if max(a, b) == n and n else
          f"do not agree.** UVH-26 is higher in {a}, COCO in {b}, of {n}.")]
    lo, hi = p["ci_videos"]
    L += [f"- **The interval over videos {'leaves out' if lo > 0 or hi < 0 else 'includes'} zero,** but it comes from {n} videos. "
          "Resampling so few gives only a handful of different draws, so the interval is a rough guide and not a test."]
    if X:
        q = X["imgsz_640"]["result"]["primary"]
        L += [f"- **The stretch we could not check for timing does not decide it.** Without frames 487–670 of that video the "
              f"difference is {sg(q['diff'])}, against {sg(p['diff'])} with them." if ahead(q["diff"]) == main else
              f"- **The stretch we could not check for timing matters.** Without frames 487–670 of that video the difference is "
              f"{sg(q['diff'])}, against {sg(p['diff'])} with them, so another detector would be ahead."]
    L += ["- **What it cannot show.** It cannot confirm or reject our hypothesis that Indian training data helps near buses and "
          "trucks. That is the job of our own clips. Their code, thresholds and decision rule are stamped, and this result changes "
          "none of them."]
    return "\n".join(L)


def fill(text, blocks):
    """Put each block between its two marker lines; everything else in the document stays as it is."""
    for k, v in blocks.items():
        a, b = f"<!-- made by detstudy_result_doc.py: {k} -->\n", f"<!-- end: {k} -->\n"
        if text.count(a) != 1 or text.count(b) != 1 or text.index(a) > text.index(b):
            sys.exit(f"the document must hold one block {k!r}")
        text = text[:text.index(a) + len(a)] + v.strip() + "\n" + text[text.index(b):]
    return text


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fill the marked blocks of the detection study's result document.")
    ap.add_argument("--run", default=os.path.join(ROOT, "runs/v2/detstudy"))
    ap.add_argument("--doc", default=os.path.join(ROOT, "docs/v2_detection_result.md"))
    a = ap.parse_args(argv)
    R = json.load(open(os.path.join(a.run, "results.json")))
    m = R.get("check_mostly_hidden") or []
    if m and max(m[0][f"recall_{A}"], m[0][f"recall_{B}"]) > 0.3:
        sys.exit("STOP: recall on mostly hidden boxes is above 0.3. Look for the error first: tools/detstudy_mostly_hidden.py")
    x = os.path.join(a.run, "exploratory_without_487-670.json")
    X = json.load(open(x)) if os.path.exists(x) else None
    tables = open(os.path.join(a.run, "report_tables.md"), encoding="utf-8").read()
    text = fill(open(a.doc, encoding="utf-8").read(), {"in short": in_short(R), "tables": tables, "what it shows": shows(R, X)})
    with open(a.doc, "w", encoding="utf-8") as h:
        h.write(text)
    print(f"filled {a.doc}")


if __name__ == "__main__":
    main()
