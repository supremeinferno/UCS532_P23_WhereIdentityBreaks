"""
tools/detstudy_result_doc.py - the words around the numbers in docs/v2_detection_result.md, written and merged before
the stamped analysis first ran.

    python tools/detstudy_run.py analyse
    python tools/detstudy_explore.py
    python tools/detstudy_report.py
    python tools/detstudy_result_doc.py             # fills the three marked blocks of the document
    python tools/detstudy_result_doc.py --line README.md    # only the one-line result, between its marks in that file

Every number comes from results.json, exploratory_without_487-670.json and report_tables.md. Which sentence is used
follows from the numbers as printed (3 decimals), so the reading cannot be bent after the fact. It writes nothing if
recall on mostly hidden boxes is above 0.3 (docs/v2_detection_deviations.md: look for the error first), or if the
verdict is one that 3 videos cannot give.
"""
import os, re, sys, json, math, argparse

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


def q1_reading(g):
    """Which detector misses a larger share near than far, from near_far_gap's result; a caution if zero is in the interval."""
    miss, n = [d for d in (B, A) if round(g[d]["gap"], 3) > 0], g["videos"]
    who = "both miss" if len(miss) == 2 else f"only {miss[0]} misses" if miss else "neither misses"
    t = (f"So {who} a larger share of the two-wheelers near a bus or truck than of those far from one, in "
         f"{'this video' if n == 1 else f'these {n} videos'}.")
    weak = [d for d in miss if g[d]["ci_videos"][0] <= 0]
    return t + (f" {names(weak)}'s interval{'s' * (len(weak) > 1)} include{'s' * (len(weak) == 1)} zero, so that may be chance." if weak else "")


def at_equal_precision(R):
    """The recall difference with both detectors at the same precision, and what that says about the lead in the main
    comparison. False alarms are named as a cause only if the detector in the lead is the less precise one."""
    e, d, pr = R["secondary"]["equal_precision"]["near"]["diff"], R["primary"]["diff"], R["precision"]
    t, lead = f"With both set to the same precision, the recall difference is {sg(e)}", ahead(d)
    if lead == "neither" or nan(e):
        return t + "."
    main, then = round(abs(d), 3), round(e if d > 0 else -e, 3)
    cheap = round(pr[lead], 3) < round(pr[B if lead == A else A], 3)
    if then <= 0:
        how = ("the lead is gone" if then == 0 else "the lead goes to the other detector") + ", so it came with false alarms" * cheap
    elif then < main:
        how = "the lead is smaller" + ", so part of it comes with false alarms" * cheap
    else:
        how = f"the lead is {'the same' if then == main else 'bigger'}, so false alarms do not explain it"
    return f"{t}: {how}."


def one_line(R):
    """The result in three sentences, for the front page and the status page. The same words whoever is ahead."""
    p, pr, pct = R["primary"], R["precision"], lambda x: f"{100 * x:.1f}%"
    return (f"In a first look at the {p['videos']} videos that have enough of them ({p['objects']} two-wheelers), the detector trained on "
            f"Indian traffic (UVH-26) found {pct(p['recall_a'])} of the boxes near a bus or truck, and the same detector trained on everyday "
            f"photos (COCO) found {pct(p['recall_b'])}. UVH-26 was higher in {p['videos_a_higher']} of the {p['videos']} videos, and COCO in "
            f"{p['videos_b_higher']}. Precision was {pct(pr[A])} for UVH-26 and {pct(pr[B])} for COCO. So few videos cannot settle the question.")


def impossible(R):
    p = R["primary"]
    if p["videos"] <= 3 and p["verdict"] not in ("no clear difference", "too few boxes or videos: descriptive only"):
        sys.exit(f"STOP: verdict {p['verdict']!r} cannot come from {p['videos']} videos")


def in_short(R):
    p, s, pr = R["primary"], R["secondary"], R["precision"]
    L = ["We compared one detector, YOLO11-X, with two sets of weights: **COCO** (everyday photos) and **UVH-26** (Indian "
         "traffic cameras). The question is how many of the two-wheelers near a bus or truck each one finds (recall).", ""]
    L += [f"- **The main comparison.** On FastTracker-MOT, only {p['videos']} videos meet the pre-registered minimum of 50 near "
          f"two-wheeler boxes, so the sign test cannot reach p < 0.05 there (the smallest possible p is 0.25). We report this "
          f"as a first look. UVH-26's recall on near two-wheelers was {f(p['recall_a'])} against COCO's {f(p['recall_b'])}, a "
          f"difference of {sg(p['diff'])} (95% interval over videos {ci(p['ci_videos'])}; UVH-26 higher in "
          f"{p['videos_a_higher']} of {p['videos']} videos). Together these videos hold only {p['objects']} such two-wheelers."]
    L += [f"- **Its pre-registered label** is \"{p['verdict']}\". With so few videos the rule could give no other label, whatever "
          "the size of the difference. It does not mean that the two are equally good."]
    gap = pr[A] - pr[B]
    L += [f"- **False alarms.** At the same score threshold, UVH-26's precision was {f(pr[A])} and COCO's {f(pr[B])}. " +
          (f"{B if gap > 0 else A}'s is lower by more than the 0.05 that the rule allows. " if abs(gap) > MARGIN else
           "They differ by no more than the 0.05 that the rule allows. ") + at_equal_precision(R)]
    z = s.get("imgsz_1280")
    if z:
        d, w0, w1 = z["near"]["diff"], ahead(p["diff"]), ahead(z["near"]["diff"])
        how = "the same detector is ahead" if w0 == w1 and w0 != "neither" else \
              "neither is ahead at either size" if w0 == w1 else "the picture changes with image size"
        L += [f"- **Bigger images.** At image size 1280 the recalls are {f(z['near']['recall_a'])} (UVH-26) and "
              f"{f(z['near']['recall_b'])} (COCO), a difference of {sg(d)}: {how}."]
    g = s["near_far_gap_visible+partly"]
    if g["videos"]:
        q = g["gap_difference"]
        L += [f"- **Near against far (Q1).** Far recall minus near recall was {sg(g[B]['gap'])} {ci(g[B]['ci_videos'])} for COCO and "
              f"{sg(g[A]['gap'])} {ci(g[A]['ci_videos'])} for UVH-26, over {g['videos']} video{'s' * (g['videos'] != 1)}. COCO's gap "
              f"minus UVH-26's was {sg(q['value'])} {ci(q['ci_videos'])}. {q1_reading(g)} "
              "Box size may play a part: see the table by box height."]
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
    again = sum(name.startswith("near") for name, _ in cells)
    L[-1] += f" {again} of these {len(cells)} look at the same near boxes again, so they are not independent evidence."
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


LINE = re.compile(r"<!-- one-line result -->.*?<!-- end -->", re.S)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fill the marked blocks of the detection study's result document.")
    ap.add_argument("--run", default=os.path.join(ROOT, "runs/v2/detstudy"))
    ap.add_argument("--doc", default=os.path.join(ROOT, "docs/v2_detection_result.md"))
    ap.add_argument("--line", metavar="FILE", help="fill only the one-line result of this file")
    a = ap.parse_args(argv)
    R = json.load(open(os.path.join(a.run, "results.json")))
    m = R.get("check_mostly_hidden") or []
    if m and max(m[0][f"recall_{A}"], m[0][f"recall_{B}"]) > 0.3:
        sys.exit("STOP: recall on mostly hidden boxes is above 0.3. Look for the error first: tools/detstudy_mostly_hidden.py")
    impossible(R)
    if a.line:
        text = open(a.line, encoding="utf-8").read()
        if len(LINE.findall(text)) != 1:
            sys.exit(f"{a.line} must hold one place for the one-line result")
        with open(a.line, "w", encoding="utf-8") as h:
            h.write(LINE.sub(lambda _: f"<!-- one-line result -->{one_line(R)}<!-- end -->", text))
        print(f"filled {a.line}")
        return
    x = os.path.join(a.run, "exploratory_without_487-670.json")
    X = json.load(open(x)) if os.path.exists(x) else None
    tables = open(os.path.join(a.run, "report_tables.md"), encoding="utf-8").read()
    text = fill(open(a.doc, encoding="utf-8").read(), {"in short": in_short(R), "tables": tables, "what it shows": shows(R, X)})
    with open(a.doc, "w", encoding="utf-8") as h:
        h.write(text)
    print(f"filled {a.doc}")


if __name__ == "__main__":
    main()
