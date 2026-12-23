"""
tools/test_detstudy_result_doc.py - tests of tools/detstudy_result_doc.py: made-up boxes go through the stamped analysis
code, so the result file has its real form. No real detection file is read.

    python tools/test_detstudy_result_doc.py
"""
import os, sys, json, shutil, tempfile, contextlib, io
import numpy as np
import pandas as pd

sys.modules["huggingface_hub"] = None
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]
import detstudy_run as RUN                      # noqa: E402
import detstudy_explore as EX                   # noqa: E402
import detstudy_report as REPORT                # noqa: E402
import detstudy_result_doc as DOC               # noqa: E402
from p23.util import load_config                # noqa: E402

CFG = load_config(os.path.join(ROOT, "configs/default.yaml")); S = CFG["detection_study"]
TMP = tempfile.mkdtemp(prefix="p23_result_doc_test_")
PAGE = "".join(f"## {h}\n\n<!-- made by detstudy_result_doc.py: {h.lower()} -->\nold\n<!-- end: {h.lower()} -->\n\nkept\n\n"
               for h in ("In short", "Tables", "What it shows"))
results = []


def test(fn):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn()
        results.append((fn.__name__, "PASS"))
    except BaseException as e:
        results.append((fn.__name__, f"FAIL {e!r}"[:400]))
    return fn


def boxes(ru, rc, seed, mostly, weak=(0, 0)):
    """Seven videos, three with enough near boxes. ru and rc are the recalls of UVH-26 and COCO: a number, or f(video, near).
    weak: the share of each one's missed boxes that it finds with a score of 0.15, below the operating point."""
    hit = lambda found, w: 0.6 if found else 0.15 * (w > 0 and rng.random() < w)
    rng, rows = np.random.default_rng(seed), []
    for v in range(7):
        for near, n in (("near", 120 if v < 3 else 10), ("far", 300)):
            for vis in ("visible", "partly", "mostly"):
                a, c = (mostly if vis == "mostly" else x(v, near) if callable(x) else x for x in (ru, rc))
                rows += [(f"video_{v}", i % 60 + 1, 100 * v + i % 7, 40.0 + i % 50, near, vis, True, hit(rng.random() < a, weak[0]),
                          hit(rng.random() < c, weak[1])) for i in range(n)]
    return pd.DataFrame(rows, columns=["video", "frame", "id", "h", "near", "vis", "ev", "hit_UVH-26", "hit_COCO"])


def detections(precision, seed):
    rng = np.random.default_rng(seed); tp = rng.random(4000) < precision
    return pd.DataFrame(dict(video="video_0", frame=1, label=np.where(tp, "tp", "fp"),
                             conf=np.where(tp, rng.uniform(.3, .95, 4000), rng.uniform(.25, .7, 4000))))


def page(ru, rc, precision=(.8, .8), big=None, swap=False, mostly=0.05, change=None, weak=(0, 0)):
    """The filled document for made-up recalls. big: the recalls at 1280. swap: the detectors trade places without the stretch."""
    out = tempfile.mkdtemp(dir=TMP); small, large = boxes(ru, rc, 1, mostly, weak), boxes(*(big or (ru, rc)), 2, mostly, weak)
    D = {"UVH-26": detections(precision[0], 3), "COCO": detections(precision[1], 4)}
    use = sorted(small.video.unique())
    for n in S["detectors"]:                                            # the 1280 part runs only if these files exist
        os.makedirs(os.path.join(out, "dets", f"{n}_1280"))
        for v in use:
            open(os.path.join(out, "dets", f"{n}_1280", f"{v}.csv.gz"), "w").close()
    RUN.usable_videos = lambda S, out: (use, [])
    RUN.evaluate_all = lambda S, cfg, root, out, imgsz, use: ((small if imgsz == S["imgsz"] else large).copy(), D)
    RUN.analyse(S, CFG, None, out)
    other = {"hit_UVH-26": "hit_COCO", "hit_COCO": "hit_UVH-26"} if swap else {}
    json.dump(dict(left_out=dict(video="v", frames=[487, 670]),
                   **{f"imgsz_{z}": dict(boxes_left_out=5, near_boxes_left_out=2, result=EX.compare(b.rename(columns=other), D, S))
                      for z, b in ((640, small), (1280, large))}),
              open(os.path.join(out, "exploratory_without_487-670.json"), "w"), default=lambda x: x.item())
    REPORT.render(out)
    R = json.load(open(os.path.join(out, "results.json")))
    if change:
        change(R); json.dump(R, open(os.path.join(out, "results.json"), "w"))
    doc = os.path.join(out, "doc.md"); open(doc, "w", encoding="utf-8").write(PAGE)
    try:
        DOC.main(["--run", out, "--doc", doc])
    finally:
        text = open(doc, encoding="utf-8").read()
        page.last = text
    first = text
    DOC.main(["--run", out, "--doc", doc])
    assert open(doc, encoding="utf-8").read() == first and first.count("\nkept\n") == 3 and "\nold\n" not in first
    assert "nan" not in first.split("## Tables")[0].lower()
    return first, R


def stops(words, **k):
    try:
        page(**k)
    except SystemExit as e:
        assert words in str(e) and page.last == PAGE, (str(e), page.last[:200]); return
    raise AssertionError("did not stop")


@test
def uvh_ahead_everywhere():
    t, R = page(.7, .5)
    assert f"a difference of {DOC.sg(R['primary']['diff'])} (95% interval" in t and "UVH-26 higher in 3 of 3 videos" in t
    assert "UVH-26 is ahead in the main comparison and in all 5 other groups and checks" in t and "UVH-26 is higher in all 3" in t
    assert 'label** is "no clear difference"' in t and "the same detector is ahead" in t and "leaves out zero" in t
    assert "4 of these 5 look at the same near boxes again, so they are not independent evidence" in t
    assert f"hold only {R['primary']['objects']} such two-wheelers" in t and R["primary"]["objects"] == 21


@test
def coco_ahead_everywhere_mirrors_it():
    t, _ = page(.4, .6, precision=(.6, .8))
    assert "COCO is ahead in the main comparison and in all 5" in t and "COCO is higher in all 3" in t and "difference of −0." in t
    assert "UVH-26's is lower by more than the 0.05 that the rule allows" in t


@test
def videos_and_groups_that_disagree_are_said():
    t, _ = page(lambda v, near: .7 if v == 0 else .3, lambda v, near: .5 if near == "near" else .2, big=(.7, .4))
    assert "The direction is not the same everywhere.** In the main comparison COCO is ahead" in t
    assert "UVH-26 is ahead for two-wheelers far and near at image size 1280" in t and "the picture changes with image size" in t
    assert "UVH-26 is higher in 1, COCO in 2, of 3" in t and "includes zero" in t


@test
def the_false_alarm_reading_follows_equal_precision():
    """Checked for either detector in the lead: the sentence must mirror when the two trade places."""
    less, more = (.55, .8), (.8, .55)                                   # the detector in the lead is the less / more precise one
    for precision, weak, words, cause in ((less, 0, "the lead is the same, so false alarms do not explain it", None),
                                          (less, .3, "the lead is smaller", ", so part of it comes with false alarms"),
                                          (less, .7, "the lead goes to the other detector", ", so it came with false alarms"),
                                          (more, .3, "the lead is smaller", None)):
        for lead in ("UVH-26", "COCO"):
            two = lambda x: x if lead == "UVH-26" else x[::-1]
            t, R = page(*two((.7, .5)), precision=two(precision), weak=two((0, weak)))
            line = next(l for l in t.splitlines() if l.startswith("- **False alarms.**"))
            assert words + (cause or "") + "." in line and ("false alarms" in line.split("precision, the")[1]) == bool(cause or not weak), (lead, line)
            main, equal = R["primary"]["diff"], R["secondary"]["equal_precision"]["near"]["diff"]
            assert f"the recall difference is {DOC.sg(equal)}: " in line and (main > 0) == (lead == "UVH-26"), (main, equal)


@test
def equal_detectors_have_nobody_ahead():
    t, _ = page(1.0, 1.0)
    assert "In the main comparison neither is ahead" in t and "neither is ahead at either size" in t
    assert "So neither misses a larger share of the two-wheelers near a bus or truck" in t
    assert "With both set to the same precision, the recall difference is +0.000." in t


@test
def the_near_far_reading_follows_the_signs():
    for uvh, coco, who in ((.4, .3, "both miss"), (.9, .3, "only COCO misses"), (.4, .9, "only UVH-26 misses"), (.9, .9, "neither misses")):
        t, R = page(lambda v, near: uvh if near == "near" else .6, lambda v, near: coco if near == "near" else .6)
        assert f"So {who} a larger share of the two-wheelers near a bus or truck than of those far from one, in these 3 videos." in t, who
        g = R["secondary"]["near_far_gap_visible+partly"]
        for d in ("COCO", "UVH-26"):
            assert f"{DOC.sg(g[d]['gap'])} {DOC.ci(g[d]['ci_videos'])} for {d}" in t, d
    wide = dict(gap=.02, ci_videos=[-.01, .05]); clear = dict(gap=.2, ci_videos=[.1, .3]); other = dict(gap=-.2, ci_videos=[-.3, -.1])
    for coco, uvh, end in ((wide, wide, "COCO and UVH-26's intervals include zero, so that may be chance."), (clear, clear, "in these 3 videos."),
                           (wide, clear, "COCO's interval includes zero, so that may be chance."), (other, clear, "in these 3 videos."),
                           (clear, wide, "UVH-26's interval includes zero, so that may be chance."), (other, other, "in these 3 videos.")):
        assert DOC.q1_reading({"COCO": coco, "UVH-26": uvh, "videos": 3}).endswith(end), (coco, uvh)


@test
def a_stretch_that_decides_the_result_is_said():
    t, _ = page(.7, .5, swap=True)
    assert "timing matters" in t and "another detector would be ahead" in t
    assert "timing does not decide it" in page(.7, .5)[0]


@test
def it_stops_and_writes_nothing_when_it_must():
    stops("above 0.3", ru=.7, rc=.5, mostly=.6)
    stops("cannot come from 3 videos", ru=.7, rc=.5, change=lambda R: R["primary"].update(verdict="a higher"))
    global PAGE
    whole, PAGE = PAGE, PAGE.replace("<!-- end: tables -->\n", "")
    try:
        stops("one block 'tables'", ru=.7, rc=.5)
    finally:
        PAGE = whole


@test
def the_one_line_result_is_the_same_sentence_for_either_side():
    import re
    out = {}
    for lead, k in (("UVH-26", dict(ru=.7, rc=.5)), ("COCO", dict(ru=.5, rc=.7))):
        _, R = page(**k)
        out[lead] = DOC.one_line(R)
        assert f"found {100 * R['primary']['recall_a']:.1f}% of the boxes near a bus or truck" in out[lead], out[lead]
        assert "at the 3 videos that have enough of them (21 two-wheelers)" in out[lead] and "cannot settle the question" in out[lead]
    a, b = (re.sub(r"[\d.]+", "#", out[x]) for x in ("UVH-26", "COCO"))
    assert a == b and "ahead" not in a
    run = tempfile.mkdtemp(dir=TMP); f = os.path.join(run, "README.md")
    json.dump(R, open(os.path.join(run, "results.json"), "w"))
    open(f, "w").write("3. **Question?** <!-- one-line result -->RESULT<!-- end --> ([details](x))\n")
    for _ in range(2):                                                  # filling it again changes nothing
        DOC.main(["--run", run, "--line", f])
        assert open(f).read() == f"3. **Question?** <!-- one-line result -->{out['COCO']}<!-- end --> ([details](x))\n"
    open(f, "w").write("no place for it\n")
    try:
        DOC.main(["--run", run, "--line", f])
    except SystemExit as e:
        assert "one place" in str(e) and open(f).read() == "no place for it\n"
    else:
        raise AssertionError("did not stop")


@test
def the_real_document_has_the_three_blocks():
    t = open(os.path.join(ROOT, "docs/v2_detection_result.md"), encoding="utf-8").read()
    new = DOC.fill(t, {"in short": "A", "tables": "B", "what it shows": "C"})
    assert [new.count(f"-->\n{x}\n<!-- end") for x in "ABC"] == [1, 1, 1]


if __name__ == "__main__":
    shutil.rmtree(TMP)
    w = max(len(n) for n, _ in results)
    for n, r in results:
        print(f"{n:<{w}}  {r}")
    bad = [n for n, r in results if r != "PASS"]
    print("ALL PASS" if not bad else f"{len(bad)} FAILED")
    sys.exit(1 if bad else 0)
