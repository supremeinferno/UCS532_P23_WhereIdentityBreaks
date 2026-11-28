"""
slides/make_slides.py - the 10-slide talk, built from results/summary.json and results/ figures.

  python slides/make_slides.py [--results results] [--out slides/UCS532_P23_slides.pptx]

Every number on a slide is read from summary.json, the same file that writes the report's numbers
(results/tables/numbers.tex), so the slides and the report cannot disagree. All text is 24 pt or larger.
Order follows the course: problem -> baseline and gap -> method -> setup -> main table -> ablation ->
failure cases -> our extension -> limitations + repo link.
"""
import os, json, argparse
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

ASPHALT, INK, MUTED, PAPER, WHITE = "23262B", "1E2126", "4A5058", "F4F5F6", "FFFFFF"
AMBER, GREEN, RED = "F2A900", "1BAF7A", "E34948"          # signal colours
HEAD, BODY = "Cambria", "Calibri"
W, H = Inches(13.333), Inches(7.5)
MIN_PT = 24


def rgb(h):
    return RGBColor.from_string(h)


class Deck:
    def __init__(self, results, repo):
        self.r, self.repo = results, repo
        self.p = Presentation()
        self.p.slide_width, self.p.slide_height = W, H
        self.blank = self.p.slide_layouts[6]
        self.n = 0

    # ---- primitives --------------------------------------------------------------------
    def slide(self, dark=False):
        s = self.p.slides.add_slide(self.blank)
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = rgb(ASPHALT if dark else WHITE)
        self.n += 1
        if self.n > 1:                                  # slide number in an amber signal disc
            d = s.shapes.add_shape(MSO_SHAPE.OVAL, W - Inches(1.05), H - Inches(1.0), Inches(0.62), Inches(0.62))
            d.fill.solid(); d.fill.fore_color.rgb = rgb(AMBER); d.line.fill.background()
            self.text(s, str(self.n), W - Inches(1.05), H - Inches(1.0), Inches(0.62), Inches(0.62), size=24,
                      color=INK, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, frame=d)
        return s

    def text(self, s, runs, x, y, w, h, size=26, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, frame=None, bullets=False, space=10):
        """runs: a string, or a list of paragraphs; a paragraph is a string or a list of (text, {opts})."""
        assert size >= MIN_PT, "the course asks for 24 pt or larger"
        tb = frame or s.shapes.add_textbox(x, y, w, h)
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = anchor
        for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
            setattr(tf, m, Emu(0) if frame is None else Inches(0.05))
        paras = [runs] if isinstance(runs, str) else runs
        for i, para in enumerate(paras):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            p.space_after = Pt(space)
            parts = [(para, {})] if isinstance(para, str) else para
            if bullets:
                parts = [("●  ", {"color": AMBER})] + list(parts)
            for t, o in parts:
                r = p.add_run()
                r.text = t
                f = r.font
                f.size = Pt(o.get("size", size)); f.bold = o.get("bold", bold); f.name = o.get("font", font)
                f.color.rgb = rgb(o.get("color", color))
        return tb

    def title(self, s, t, dark=False):
        self.text(s, t, Inches(0.6), Inches(0.42), Inches(12.1), Inches(0.9), size=38, bold=True, font=HEAD,
                  color=WHITE if dark else INK)

    def card(self, s, x, y, w, h, fill=PAPER):
        c = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
        c.adjustments[0] = 0.08
        c.fill.solid(); c.fill.fore_color.rgb = rgb(fill); c.line.fill.background()
        return c

    def picture(self, s, rel, x, y, w=None, h=None):
        p = os.path.join(self.r, rel)
        if os.path.exists(p):
            return s.shapes.add_picture(p, x, y, w, h)
        self.text(s, f"(figure not produced: {rel})", x, y, w or Inches(5), Inches(0.6), size=24, color=MUTED)

    def table(self, s, header, rows, x, y, w, col_w, highlight=None):
        t = s.shapes.add_table(len(rows) + 1, len(header), x, y, w, Inches(0.58) * (len(rows) + 1)).table
        for j, cw in enumerate(col_w):
            t.columns[j].width = Inches(cw)
        for i, row in enumerate([header] + rows):
            for j, v in enumerate(row):
                c = t.cell(i, j)
                c.fill.solid()
                c.fill.fore_color.rgb = rgb(ASPHALT if i == 0 else ("FFF4D6" if highlight == i else
                                                                     (WHITE if i % 2 else PAPER)))
                c.margin_left = c.margin_right = Inches(0.1)
                c.vertical_anchor = MSO_ANCHOR.MIDDLE
                tf = c.text_frame
                tf.paragraphs[0].text = ""
                r = tf.paragraphs[0].add_run(); r.text = str(v)
                tf.paragraphs[0].alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT
                r.font.size = Pt(24); r.font.name = BODY; r.font.bold = (i == 0)
                r.font.color.rgb = rgb(WHITE if i == 0 else INK)
        return t


def k50txt(v):
    try:
        return f"{float(v):.1f}"
    except (TypeError, ValueError):
        return str(v)


def fmt(x, d):
    return "--" if x is None else f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="slides/UCS532_P23_slides.pptx")
    ap.add_argument("--repo", default="github.com/supremeinferno/UCS532_P23_WhereIdentityBreaks")
    a = ap.parse_args()
    S = json.load(open(os.path.join(a.results, "summary.json")))
    sl = S["slices"]
    dt, tr, own = sl.get("dancetrack", {}), sl.get("traffic"), sl.get("own_clip")
    mkey = "own_clip" if own else ("traffic" if tr else "dancetrack")   # the slice the talk is about
    main_sl = sl[mkey] if mkey in sl else dt
    NICE = {"own_clip": "our clip", "traffic": "dense traffic", "dancetrack": "DanceTrack"}
    arms = main_sl["arms"]["YOLOv8"]
    D = Deck(a.results, a.repo)
    Lx, Tw = Inches(0.6), Inches(12.1)

    # 1 title ------------------------------------------------------------------------------
    s = D.slide(dark=True)
    D.text(s, "Where Identity Breaks", Lx, Inches(1.7), Tw, Inches(1.2), size=54, bold=True, font=HEAD, color=WHITE)
    D.text(s, "Occlusion-anchored evaluation of SORT, ByteTrack and OC-SORT in dense traffic",
           Lx, Inches(2.9), Inches(11.5), Inches(1.2), size=30, color=AMBER)
    D.text(s, ["Pranav Garg (1024170298)  ·  Jiya Mahajan (1024170296)",
               "UCS532 Computer Vision · Topic P23 · Guide: Dr. Shailendra Tiwari"],
           Lx, Inches(4.7), Tw, Inches(1.3), size=24, color="D5D8DC")

    # 2 problem ----------------------------------------------------------------------------
    s = D.slide()
    D.title(s, "Problem: where does a tracker lose an identity?")
    D.text(s, [
        "Indian intersections: small road users pass behind buses and trucks all the time",
        "MOTA and IDF1 sum over a whole video, so they cannot say where identity breaks",
        [("Our question, per occlusion event: ", {"bold": True}), ("does the object come out with the same ID?", {})],
    ], Lx, Inches(1.6), Inches(6.2), Inches(5), size=26, bullets=True, space=18)
    occ = {o["source"].split(" ")[0]: o for o in S.get("occlusion", [])}
    y = Inches(1.65)
    for k, label in (("Own", "Own clip, Patiala"), ("FastTracker", "Dense traffic CCTV"), ("UVH-26", "UVH-26, Bengaluru"),
                     ("DanceTrack", "DanceTrack")):
        if k in occ:
            D.card(s, Inches(7.3), y, Inches(5.4), Inches(1.45))
            D.text(s, f"{100 * occ[k]['share_hidden_50']:.1f}%", Inches(7.6), y + Inches(0.18), Inches(2.2),
                   Inches(1.1), size=44, bold=True, font=HEAD, color=INK, anchor=MSO_ANCHOR.MIDDLE)
            D.text(s, [label, "of boxes ≥ half hidden"], Inches(9.8), y + Inches(0.2), Inches(2.8), Inches(1.1),
                   size=24, color=MUTED, space=0)
            y += Inches(1.65)

    # 3 baseline and the gap --------------------------------------------------------------
    s = D.slide()
    D.title(s, "Baseline and the gap")
    cols = [("SORT (2016)", "The topic's baseline: Kalman filter + IoU; deletes a lost track after 1 frame"),
            ("ByteTrack (2022)", "Second round matches low-score boxes, which it says are occluded objects"),
            ("OC-SORT (2023)", "Re-anchors motion on the last observation after an occlusion")]
    for i, (h, b) in enumerate(cols):
        x = Inches(0.6 + i * 4.1)
        D.card(s, x, Inches(1.6), Inches(3.8), Inches(3.1))
        D.text(s, [[(h, {"bold": True, "font": HEAD, "size": 28})], b], x + Inches(0.25), Inches(1.8),
               Inches(3.3), Inches(2.8), size=24, space=12)
    D.text(s, [[("Gap: ", {"bold": True, "color": RED}),
                ("no per-event evaluation, and no public 2022+ Indian tracking data with IDs", {})]],
           Lx, Inches(5.1), Tw, Inches(1.2), size=26)

    # 4 method ----------------------------------------------------------------------------
    s = D.slide()
    D.title(s, "Method: same boxes, five arms, scored per event")
    steps = [("1", "Fixed boxes", "cached YOLOv8 + oracle"), ("2", "Five arms", "a, a′, b, c, o"),
             ("3", "Score", "MOTA / IDF1 / HOTA + survival S"), ("4", "Explain", "gap sweep + switch causes")]
    for i, (n, h, b) in enumerate(steps):
        x = Inches(0.6 + i * 3.1)
        D.card(s, x, Inches(1.6), Inches(2.8), Inches(2.6))
        d = s.shapes.add_shape(MSO_SHAPE.OVAL, x + Inches(0.2), Inches(1.8), Inches(0.62), Inches(0.62))
        d.fill.solid(); d.fill.fore_color.rgb = rgb(AMBER); d.line.fill.background()
        D.text(s, n, 0, 0, 0, 0, size=24, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, frame=d)
        D.text(s, [[(h, {"bold": True})], b], x + Inches(0.2), Inches(2.6), Inches(2.45), Inches(1.6), size=24, space=6)
    D.text(s, ["a′ = SORT holding a lost track as long as ByteTrack: “better” ≠ “waits longer”",
               "c = ByteTrack without its 2nd round (the ablation); oracle = GT boxes only while visible"],
           Lx, Inches(4.6), Tw, Inches(2), size=24, bullets=True, space=12)

    # 5 setup -----------------------------------------------------------------------------
    s = D.slide()
    D.title(s, "Setup")
    env = S["environment"]
    rt = sum(S["runtime_s"].values()) / 60
    lines = [[("Data: ", {"bold": True}), (f"DanceTrack val, first {len(dt.get('sequences', []))} videos "
                                          f"({dt.get('events', 0)} events)", {})]]
    if tr:
        lines.insert(0, [("Dense traffic: ", {"bold": True}), (f"FastTracker CCTV (2025), {len(tr['sequences'])} videos, "
                                                              f"{tr['events']} events", {})])
        lines[1][0] = ("Benchmark: ", {"bold": True})
    if own:
        lines.append([("New slice: ", {"bold": True}), (f"our Patiala clip, {own['frames']} frames, "
                                                       f"{own['events']} events", {})])
    lines += [[("Split: ", {"bold": True}), ("no training, nothing tuned; thresholds fixed in the proposal", {})],
              [("Metrics: ", {"bold": True}), ("MOTA, IDF1, HOTA (TrackEval) + event survival S", {})],
              [("Seed: ", {"bold": True}), (f"{S['seed']}, printed in the log; 95% intervals by track bootstrap", {})],
              [("Hardware: ", {"bold": True}), (f"{env.get('gpu')}; whole run {rt:.0f} min", {})]]
    D.text(s, lines, Lx, Inches(1.6), Tw, Inches(5.2), size=26, bullets=True, space=14)

    # 6 main table ------------------------------------------------------------------------
    s = D.slide()
    D.title(s, "Main result: " + NICE[mkey] + ", YOLOv8 boxes")
    order = ["SORT (default)", "SORT, matched lifetime", "ByteTrack", "ByteTrack, no 2nd round", "OC-SORT"]
    rows = [[k, fmt(arms[k]["MOTA"], 1), fmt(arms[k]["IDF1"], 1), fmt(arms[k]["HOTA"], 1), arms[k]["IDSW"],
             fmt(arms[k]["S"], 2)] for k in order if k in arms]
    D.table(s, ["Arm", "MOTA", "IDF1", "HOTA", "IDSW", "S"], rows, Lx, Inches(1.55), Inches(12.1),
            [4.6, 1.5, 1.5, 1.5, 1.5, 1.5], highlight=3)
    pk = next((v for k, v in main_sl["predictions"].items() if k.startswith("P1")), None)
    if all(k in arms for k in ("SORT (default)", "SORT, matched lifetime", "ByteTrack")):
        D.text(s, [[("Lifetime does most of it: ", {"bold": True}),
                    (f"S {fmt(arms['SORT (default)']['S'], 2)} (SORT) \u2192 {fmt(arms['SORT, matched lifetime']['S'], 2)} "
                     f"(SORT, same lifetime) \u2192 {fmt(arms['ByteTrack']['S'], 2)} (ByteTrack)", {})],
                   [("P1, ByteTrack beats SORT on MOTA and IDF1: ", {"bold": True}), (pk["verdict"] if pk else "--", {})]],
               Lx, Inches(5.25), Inches(11.2), Inches(1.6), size=24, bullets=True, space=8)

    # 7 ablation --------------------------------------------------------------------------
    s = D.slide()
    D.title(s, "Ablation: switch off ByteTrack's 2nd round")
    y = Inches(1.6)
    for key, nm in (("traffic", "Dense traffic"), ("dancetrack", "DanceTrack"), ("own_clip", "Our clip")):
        if key not in sl:
            continue
        pr = next((r for r in sl[key]["paired"] if r["input"] == "YOLOv8" and r["A"] == "ByteTrack"
                   and r["B"] == "ByteTrack, no 2nd round"), None)
        if pr is None:
            continue
        D.card(s, Lx, y, Inches(5.6), Inches(2.1))
        D.text(s, f"{pr['diff']:+.2f}", Inches(0.9), y + Inches(0.2), Inches(2.4), Inches(1.0), size=48, bold=True,
               font=HEAD)
        D.text(s, [f"{nm}: S(b) − S(c)", f"95% CI [{pr['lo']:+.2f}, {pr['hi']:+.2f}]"], Inches(0.9),
               y + Inches(1.15), Inches(5.2), Inches(0.9), size=24, color=MUTED, space=0)
        y += Inches(2.35)
        if y > Inches(4.0):                                # room for two cards
            break
    mt = os.path.join(a.results, mkey, "tables", "metrics_overall.csv")
    extra_lines = []
    if os.path.exists(mt):
        import csv
        rows_ = {(r["input"], r["arm"].split()[0]): r for r in csv.DictReader(open(mt))}
        b_, c_ = rows_.get(("YOLOv8", "b")), rows_.get(("YOLOv8", "c"))
        if b_ and c_:
            extra_lines = [[("What it does buy: ", {"bold": True}),
                            (f"missed boxes {int(b_['FN'])} \u2192 {int(c_['FN'])} without it; "
                             f"IDF1 {float(b_['IDF1']):.1f} \u2192 {float(c_['IDF1']):.1f}", {})]]
    p4 = next((v for k, v in main_sl["predictions"].items() if k.startswith("P4")), None)
    p2 = next((v for k, v in main_sl["predictions"].items() if k.startswith("P2")), None)
    D.text(s, [[("P4 (removing it lowers S): ", {"bold": True}), (p4["verdict"] if p4 else "--", {})],
               [("P2 (gain in partial occlusions): ", {"bold": True}), (p2["verdict"] if p2 else "--", {})]]
           + extra_lines, Inches(6.7), Inches(1.6), Inches(6.0), Inches(5.0), size=24, bullets=True, space=18)

    # 8 failure cases ---------------------------------------------------------------------
    s = D.slide()
    D.title(s, "Failure cases: 10 switches chosen by rule")
    D.picture(s, f"{mkey}/fig_case_study.png", Inches(0.6), Inches(1.45), h=Inches(5.6))
    sw = next((r for r in main_sl["switches"] if r["input"] == "YOLOv8" and r["arm"] == "ByteTrack"), None)
    if sw:
        D.text(s, [f"ByteTrack: {sw['total']} switches",
                   [(f"{sw['occlusion']} ", {"bold": True}), ("in occlusions", {})],
                   [(f"{sw['detector_miss']} ", {"bold": True}), ("after a detector miss", {})],
                   [(f"{sw['association']} ", {"bold": True}), ("association errors", {})]],
               Inches(7.9), Inches(1.6), Inches(4.6), Inches(4.8), size=26, bullets=True, space=16)

    # 9 our extension ---------------------------------------------------------------------
    s = D.slide()
    D.title(s, "Our extension: how long can an object hide?")
    gkey = next((k for k in (mkey, "traffic", "dancetrack") if sl.get(k, {}).get("gap_sweep")), mkey)
    D.picture(s, f"{gkey}/fig_gap_sweep.png", Inches(0.6), Inches(1.5), w=Inches(7.4))
    lines = [f"Gap sweep on {NICE[gkey]}: boxes deleted for k frames, 90-frame lifetime:"]
    for arm, g in sl.get(gkey, {}).get("gap_sweep", {}).items():
        if "90" in arm:
            lines.append([(arm.split(",")[0] + ": ", {"bold": True}), (f"k50 {k50txt(g['k50'])} frames", {})])
    if gkey == "traffic" and dt.get("gap_sweep"):
        g90 = {arm.split(",")[0]: k50txt(g["k50"]) for arm, g in dt["gap_sweep"].items() if "90" in arm}
        lines.append([("DanceTrack, for contrast: ", {"bold": True}),
                      (f"SORT {g90.get('SORT', '--')}, OC-SORT {g90.get('OC-SORT', '--')} frames", {})])
    D.text(s, lines, Inches(8.3), Inches(1.6), Inches(4.4), Inches(5.4), size=24, bullets=True, space=12)

    # 10 limitations + repo ----------------------------------------------------------------
    s = D.slide(dark=True)
    D.title(s, "Limitations", dark=True)
    D.text(s, ["No Indian tracking ground truth: traffic videos are not Indian; UVH-26 gives statistics only"
               if not own else "One Indian clip, one viewpoint, daytime",
               "S counts a late-reported track as lost (SORT family's 3-hit rule)",
               "“In front” = lower in the image; box overlap overstates occlusion",
               "Motion-only trackers; COCO has no auto-rickshaw class"],
           Lx, Inches(1.6), Tw, Inches(3.2), size=26, color=WHITE, bullets=True, space=16)
    D.text(s, [[("Code, logs, every number: ", {"color": AMBER, "bold": True})], a.repo,
               "bash run_all.sh reproduces it all"], Lx, Inches(4.9), Tw, Inches(1.8), size=26, color=WHITE, space=6)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    D.p.save(a.out)
    print(f"wrote {a.out} ({len(D.p.slides)} slides)")


if __name__ == "__main__":
    main()
