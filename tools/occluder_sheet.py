"""
tools/occluder_sheet.py - the occluder sheet (docs/v2_annotation_guide.md, Step 7).

Reads a clip's "CVAT for video 1.1" export and lists every proposed occlusion: a run of frames where an
object is at least half hidden, by the boxes (Eq. 1) or by the `scene_hidden` tick, with the object visible
just before and just after. These are the events the evaluation uses (p23.core.extract_events): an object
leaving the picture at its edge, or a box centre inside an ignore region, does not count.

For each event it draws a strip of frames (before, first hidden, most hidden, last hidden, after) with
every box's ID, the event's object in a thick yellow box, and writes a row of <clip>_events.csv for people
to fill in: verdict, occluder_id, notes.

    python tools/occluder_sheet.py <clip>_cvat.zip --frames annotate_kit/frames.zip --clip OWN-CLIP-01 --out sheet

--frames is the folder or zip of frames the CVAT task was made from (000001.jpg = CVAT frame 0).

The occluder_id column starts empty on purpose, and nothing in the sheet or the pictures says which object
the code thinks is the occluder, or where the annotator ticked scene_hidden: people decide from the
pictures. When the sheet is made again after a fix, answers are carried over to events with the same
object and frames. Rows that no longer match an event are kept at the end if they hold answers or were
added by hand, and are reported. The previous sheet is saved as <clip>_events.prev.csv.
"""
import os, sys, csv, re, glob, shutil, argparse, zipfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from p23 import core as C                     # noqa: E402
from p23 import cvat as CV                    # noqa: E402

COLUMNS = ["event", "track", "label", "first_frame", "last_frame", "cvat_first", "cvat_last", "strip",
           "verdict", "occluder_id", "notes"]
ANSWERS = ["verdict", "occluder_id", "notes"]
THR = 0.5                                      # "at least half hidden", as in the evaluation
TARGET = (255, 210, 0)
PALETTE = [(31, 119, 180), (214, 39, 40), (44, 160, 44), (148, 103, 189), (140, 86, 75), (227, 119, 194),
           (23, 190, 207), (127, 127, 127)]          # no yellow or orange: those are the event's object only
PANEL_W, PANEL_H = 480, 360


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                          # Pillow < 10.1
        return ImageFont.load_default()


def load_clip(cvat_path, clip, fps=10.0):
    """Sequence of a CVAT export with scene_hidden folded into the visibility column, plus Eq. 1."""
    boxes, meta = CV.read_cvat_video(cvat_path)
    seq = CV.to_sequence(boxes, meta, clip, fps)
    for g in (seq.gt, seq.gt_all):
        g["vis"] = np.where(g["scene_hidden"].values, 0.0, 1.0)
    C.add_occlusion(seq)
    return seq, meta


def cvat_frame(f, meta):
    """CVAT's frame number of our frame f (ours count from 1, CVAT's from its start frame)."""
    return int(meta.get("start_frame", 0)) + (int(f) - 1) * CV.frame_step(meta)


def find_events(seq):
    """The evaluation's occlusion events, with the frame shown as 'most hidden'."""
    ev = C.extract_events(seq, thr=THR, use_visibility=True)
    rows = []
    for e in ev.itertuples():
        tr = seq.gt[(seq.gt.id == e.gt_id) & (seq.gt.frame >= e.start) & (seq.gt.frame <= e.end)]
        if len(tr) and tr.occ.max() >= THR:
            peak = int(tr.frame.values[int(np.argmax(tr.occ.values))])
        else:                                  # hidden only by the scene or without boxes: the middle frame
            peak = int((e.start + e.end) // 2)
        rows.append(dict(track=int(e.gt_id), label=seq.class_names.get(int(e.cls), str(e.cls)),
                         first_frame=int(e.start), last_frame=int(e.end), peak=peak))
    rows.sort(key=lambda r: (r["first_frame"], r["track"]))
    return rows


class FrameReader:
    """Frames by CVAT frame number, from the folder or zip the task was made from (000001.jpg = frame 0)."""

    def __init__(self, path):
        self.path, self.zip = path, None
        if zipfile.is_zipfile(path):
            self.zip = zipfile.ZipFile(path)
            self.names = {}
            for n in self.zip.namelist():
                m = re.fullmatch(r"(?:.*/)?(\d+)\.jpe?g", n, re.I)
                if m:
                    self.names[int(m.group(1))] = n

    def __call__(self, cvat_f):
        num = int(cvat_f) + 1
        if self.zip is not None:
            if num not in self.names:
                raise FileNotFoundError(f"{self.path}: no frame file numbered {num}")
            with self.zip.open(self.names[num]) as f:
                return Image.open(f).convert("RGB")
        for ext in ("jpg", "jpeg", "png"):
            p = os.path.join(self.path, f"{num:06d}.{ext}")
            if os.path.exists(p):
                return Image.open(p).convert("RGB")
        raise FileNotFoundError(f"{self.path}: no frame file {num:06d}.jpg")


def _window(boxes, W, H, margin=0.5, min_pad=80, min_h=240, aspect=4 / 3, max_aspect=2.5):
    """Crop around the boxes with room to spare, at least 4:3 wide, moved inside the picture (not cut)."""
    x0, y0 = boxes[:, 0].min(), boxes[:, 1].min()
    x1, y1 = (boxes[:, 0] + boxes[:, 2]).max(), (boxes[:, 1] + boxes[:, 3]).max()
    px, py = max(min_pad, margin * (x1 - x0)), max(min_pad, margin * (y1 - y0))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = x1 - x0 + 2 * px, max(min_h, y1 - y0 + 2 * py)
    w = max(w, aspect * h)
    h = max(h, w / max_aspect)
    w, h = min(w, W), min(h, H)
    if w > 0.8 * W and h > 0.8 * H:
        return 0, 0, W, H
    x0 = min(max(0.0, cx - w / 2), W - w)
    y0 = min(max(0.0, cy - h / 2), H - h)
    return int(x0), int(y0), int(round(x0 + w)), int(round(y0 + h))


def draw_strip(seq, ev, meta, read, out_path):
    """One picture: the event's frames side by side, cropped around its object, every box with its ID."""
    f0, f1, pk, tid = ev["first_frame"], ev["last_frame"], ev["peak"], ev["track"]
    plan = [(f0 - 1, "before"), (f0, "first hidden"), (pk, "most hidden"), (f1, "last hidden"), (f1 + 1, "after")]
    frames, caps = [], {}
    for f, c in plan:
        if f not in caps:
            frames.append(f); caps[f] = c
        else:
            caps[f] += ", " + c
    g = seq.gt_all
    near = g[(g.id == tid) & (g.frame >= f0 - 1) & (g.frame <= f1 + 1)]
    win = _window(near[["x", "y", "w", "h"]].values.astype(float), seq.width, seq.height)
    by_frame = {int(f): x for f, x in g[g.frame.isin(frames)].groupby("frame")}
    font, small = _font(18), _font(15)
    panels = []
    for f in frames:
        img = read(cvat_frame(f, meta)).crop(win)
        s = min(PANEL_W / img.width, PANEL_H / img.height, 3.0)
        img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))))
        d = ImageDraw.Draw(img)
        rows = by_frame.get(f)
        if rows is not None:
            for r in sorted(rows.itertuples(), key=lambda r: r.id == tid):     # the event's object last, on top
                bx = [(r.x - win[0]) * s, (r.y - win[1]) * s, (r.x + r.w - win[0]) * s, (r.y + r.h - win[1]) * s]
                if bx[2] < 0 or bx[3] < 0 or bx[0] > img.width or bx[1] > img.height:
                    continue
                col = TARGET if r.id == tid else PALETTE[int(r.id) % len(PALETTE)]
                d.rectangle(bx, outline=col, width=4 if r.id == tid else 2)
                tx, ty = max(0, bx[0]), max(0, bx[1])
                lab = str(int(r.id))
                tb = d.textbbox((tx, ty), lab, font=font)
                d.rectangle([tb[0] - 2, tb[1] - 2, tb[2] + 2, tb[3] + 2], fill=col)
                d.text((tx, ty), lab, fill=(0, 0, 0) if r.id == tid else (255, 255, 255), font=font)
        panels.append((img, [f"frame {f} (CVAT {cvat_frame(f, meta)})", caps[f]]))
    title = [f"{ev['event']}: object {tid} ({ev['label']}), hidden in frames {f0}-{f1}. Its box is yellow.",
             "Write the ID of the object hiding it most, 'scene' or 'unknown'."]
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    title_w = max(probe.textbbox((0, 0), t, font=small)[2] for t in title) + 8
    top, line = 50, 20
    W = max(sum(p.width for p, _ in panels) + 8 * (len(panels) - 1), title_w)
    H = max(p.height for p, _ in panels) + top + 2 * line + 8
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for k, t in enumerate(title):
        d.text((4, 4 + k * line), t, fill=(0, 0, 0), font=small)
    x = 0
    for p, cap in panels:
        sheet.paste(p, (x, top))
        for k, t in enumerate(cap):
            d.text((x + 2, top + p.height + 4 + k * line), t, fill=(0, 0, 0), font=small)
        x += p.width + 8
    sheet.save(out_path, quality=90)


def _key(r):
    return (str(r.get("track", "")).strip(), str(r.get("first_frame", "")).strip(),
            str(r.get("last_frame", "")).strip())


def read_sheet(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def merge_answers(events, old):
    """Carry answers from an earlier sheet to events with the same object and frames.
    Returns (rows, carried, kept): kept = earlier rows that match no event and hold answers or were added
    by hand (their event column is not of the form E001); they go at the end, unchanged."""
    old_by_key = {}
    for r in old:
        old_by_key.setdefault(_key(r), r)
    used, carried, rows = set(), 0, []
    for e in events:
        r = {c: e.get(c, "") for c in COLUMNS}
        o = old_by_key.get(_key(r))
        if o is not None:
            used.add(_key(r))
            for c in ANSWERS:
                r[c] = (o.get(c) or "").strip()
            carried += any(r[c] for c in ANSWERS)
        rows.append(r)
    kept = []
    for r in old:
        if _key(r) in used:
            continue
        answered = any((r.get(c) or "").strip() for c in ANSWERS)
        by_hand = not re.fullmatch(r"E\d+", (r.get("event") or "").strip())
        if answered or by_hand:
            kept.append({c: (r.get(c) or "") for c in COLUMNS})
    return rows + kept, carried, kept


def make_sheet(cvat_path, frames, clip, out, fps=10.0):
    seq, meta = load_clip(cvat_path, clip, fps)
    events = find_events(seq)
    sdir = os.path.join(out, f"{clip}_strips")
    os.makedirs(sdir, exist_ok=True)
    for p in glob.glob(os.path.join(sdir, "E[0-9]*.jpg")):          # only this tool's own pictures
        os.remove(p)
    read = FrameReader(frames)
    for i, e in enumerate(events, 1):
        e["event"] = f"E{i:03d}"
        e["strip"] = f"{clip}_strips/{e['event']}.jpg"
        e["cvat_first"], e["cvat_last"] = cvat_frame(e["first_frame"], meta), cvat_frame(e["last_frame"], meta)
        draw_strip(seq, e, meta, read, os.path.join(out, e["strip"]))
    path = os.path.join(out, f"{clip}_events.csv")
    old = []
    if os.path.exists(path):
        old = read_sheet(path)
        shutil.copyfile(path, os.path.join(out, f"{clip}_events.prev.csv"))
    rows, carried, kept = merge_answers(events, old)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader(); w.writerows(rows)
    return dict(path=path, events=len(events), carried=carried, kept=kept)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cvat", help="<clip>_cvat.zip (CVAT for video 1.1) or its annotations.xml")
    ap.add_argument("--frames", required=True, help="folder or zip of the frames the CVAT task was made from")
    ap.add_argument("--clip", required=True, help="clip name, e.g. OWN-CLIP-01")
    ap.add_argument("--out", default=".", help="folder for <clip>_events.csv and <clip>_strips/")
    ap.add_argument("--fps", type=float, default=10.0)
    a = ap.parse_args(argv)
    r = make_sheet(a.cvat, a.frames, a.clip, a.out, a.fps)
    print(f"{r['events']} proposed occlusions -> {r['path']} (pictures in {a.clip}_strips/)")
    if r["carried"]:
        print(f"carried over the answers of {r['carried']} events from the previous sheet")
    if r["kept"]:
        print(f"{len(r['kept'])} earlier rows match no event now; kept at the end, please check them:")
        for k in r["kept"]:
            print(f"  {k['event'] or '(added)'}: object {k['track']}, frames {k['first_frame']}-{k['last_frame']}")


if __name__ == "__main__":
    main()
