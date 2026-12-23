"""
tools/occluder_sheet.py - the occluder sheet (docs/v2_annotation_guide.md, Step 7).

Reads a clip's "CVAT for video 1.1" export and lists every proposed occlusion: a run of frames where an
object is at least half hidden, by the boxes (Eq. 1) or by the `scene_hidden` tick, with the object visible
just before and just after. These are the events the evaluation uses (p23.core.extract_events): an object
leaving the picture at its edge, or a box centre inside an ignore region, does not count.

For each event it draws a strip of frames (before, first hidden, most hidden, last hidden, after) with
every box's ID, the event's object in a thick yellow box, and writes a row of <clip>_events.csv for people
to fill in: verdict, occluder_id, notes.

    python tools/occluder_sheet.py annotate_kit/C01/C01_cvat.zip --clip C01
    python tools/occluder_sheet.py annotate_kit/C01/C01_cvat.zip --clip C01 --show 124

The second line makes no sheet. It draws the whole picture of CVAT frame 124 with every box's ID, for a row you add
yourself: the numbers on CVAT's screen are not the ones the sheet uses.

--frames is the folder or zip of frames the CVAT task was made from (000001.jpg = CVAT frame 0). Without it, the tool
takes frames.zip next to the export. The sheet and the pictures go next to the export too, unless --out names a folder.

The occluder_id column starts empty on purpose, and nothing in the sheet or the pictures says which object
the code thinks is the occluder, or where the annotator ticked scene_hidden: people decide from the
pictures. When the sheet is made again after a fix, answers are carried over to events with the same
object and frames. Rows that no longer match an event are kept at the end if they hold answers or were
added by hand, and are reported. The previous sheet is saved as <clip>_events.prev.csv, and its export as
<clip>_events_export.prev.zip.

Track numbers belong to one export. CVAT counts the tracks afresh each time it exports, so after a track was deleted,
merged or split, the tracks behind it have other numbers. (Moving a box or ticking scene_hidden changes no number.)
So each row says in its last column which export its numbers come from, and that export is kept as
<clip>_events_export.zip next to the sheet. With a new export, the tool finds every numbered object again by its boxes
and writes its new number. An occluder it cannot find is left empty, to be named again.
"""
import os, sys, csv, re, glob, json, shutil, argparse, zipfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from p23 import core as C                     # noqa: E402
from p23 import cvat as CV                    # noqa: E402
from p23 import data as D                     # noqa: E402

COLUMNS = ["event", "track", "label", "first_frame", "last_frame", "cvat_first", "cvat_last", "strip",
           "verdict", "occluder_id", "notes", "export"]
ANSWERS = ["verdict", "occluder_id", "notes"]
THR = 0.5                                      # "at least half hidden", as in the evaluation
TARGET = (255, 210, 0)
PALETTE = [(31, 119, 180), (214, 39, 40), (44, 160, 44), (148, 103, 189), (140, 86, 75), (227, 119, 194),
           (23, 190, 207), (127, 127, 127)]          # no yellow or orange: those are the event's object only
PANEL_W, PANEL_H = 480, 360
SAME, AHEAD = 0.5, 0.2                         # an object found again: mean IoU, and its lead over the next best


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                          # Pillow < 10.1
        return ImageFont.load_default()


def export_code(path):
    """Short name of one export file, from its sha256. The x keeps a spreadsheet program from reading it as a number."""
    return "x" + D.sha256(path)[:12]


def _size_beside(cvat_path):
    """(width, height) from the kit's clip.json next to the export, or None."""
    p = os.path.join(os.path.dirname(os.path.abspath(cvat_path)), "clip.json")
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        info = json.load(f)
    w, h = info.get("width"), info.get("height")
    return (int(w), int(h)) if w and h else None


def read_export(cvat_path, clip):
    """The boxes and the header of an export (CV.read_cvat_video). An export it would misread, with turned boxes or
    deleted frames, stops the tool."""
    bad = CV.export_problems(cvat_path)
    if bad:
        sys.exit(f"{clip}: {cvat_path} cannot be used yet: {'; '.join(bad)}. Then export again.")
    return CV.read_cvat_video(cvat_path)


def load_clip(cvat_path, clip, fps=10.0, size=None):
    """Sequence of a CVAT export with scene_hidden folded into the visibility column, plus Eq. 1.

    size = (width, height) of the frames. Without it, a clip.json next to the export is asked, then the export itself
    (CVAT leaves the size out for tasks made from pictures). The size decides what counts as leaving the picture.
    meta["export"] is the export's code (export_code)."""
    boxes, meta = read_export(cvat_path, clip)
    try:
        meta = CV.fill_size(meta, size or _size_beside(cvat_path))
    except ValueError as e:
        sys.exit(f"{clip}: {e}. Is this the export of these frames?")
    if not (meta["width"] and meta["height"]):
        print(f"{clip}: neither the export nor a clip.json next to it gives the picture size; taking 1920x1080",
              file=sys.stderr)
        meta = CV.fill_size(meta, (1920, 1080))
    meta = dict(meta, export=export_code(cvat_path))
    seq = CV.scene_hidden_as_hidden(CV.to_sequence(boxes, meta, clip, fps))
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

    def size(self):
        """(width, height) of the first picture."""
        if self.zip is not None:
            if self.names:
                with self.zip.open(self.names[min(self.names)]) as f:
                    return Image.open(f).size
        elif os.path.isdir(self.path):
            pics = sorted(n for n in os.listdir(self.path) if re.fullmatch(r"\d+\.(jpe?g|png)", n, re.I))
            if pics:
                with Image.open(os.path.join(self.path, pics[0])) as im:
                    return im.size
        sys.exit(f"no pictures named 000001.jpg, 000002.jpg, ... in {self.path}. Give --frames the folder or zip that "
                 "the CVAT task was made from.")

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


def _numbered_box(d, bx, number, col, font, ink=(255, 255, 255), width=2):
    d.rectangle(bx, outline=col, width=width)
    at = max(0, bx[0]), max(0, bx[1])
    tb = d.textbbox(at, str(number), font=font)
    d.rectangle([tb[0] - 2, tb[1] - 2, tb[2] + 2, tb[3] + 2], fill=col)
    d.text(at, str(number), fill=ink, font=font)


def draw_frame(seq, meta, read, cvat_f, out_path):
    """The whole picture of one CVAT frame, every box with its ID. Returns our number of that frame."""
    f = (int(cvat_f) - int(meta.get("start_frame", 0))) // CV.frame_step(meta) + 1
    img = read(cvat_f)
    d, font = ImageDraw.Draw(img), _font(20)
    for r in seq.gt_all[seq.gt_all.frame == f].itertuples():
        _numbered_box(d, [r.x, r.y, r.x + r.w, r.y + r.h], int(r.id), PALETTE[int(r.id) % len(PALETTE)], font)
    img.save(out_path, quality=90)
    return f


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
                if r.id == tid:
                    _numbered_box(d, bx, int(r.id), TARGET, font, ink=(0, 0, 0), width=4)
                else:
                    _numbered_box(d, bx, int(r.id), PALETTE[int(r.id) % len(PALETTE)], font)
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


# ----------------------------------------------------------------------------
# the filled-in sheet
# ----------------------------------------------------------------------------
def _number(x):
    """A track or frame number as an int (a spreadsheet may have turned 2 into 2.0), or None."""
    m = re.fullmatch(r"\s*(\d+)(?:\.0+)?\s*", str(x if x is not None else ""))
    return int(m.group(1)) if m else None


def _cell(r, c):
    return (r.get(c) or "").strip()


def _key(r):
    return tuple(str(r.get(c, "") if _number(r.get(c)) is None else _number(r.get(c))).strip()
                 for c in ("track", "first_frame", "last_frame"))


def _by_hand(r):
    """A row people added: its event column is not of the form E001."""
    return not re.fullmatch(r"E\d+", _cell(r, "event"))


def _answered(r):
    return any(_cell(r, c) for c in ANSWERS)


def from_export(r, code):
    """Whether a row's track numbers are those of the export with this code. Rows people added carry no code and pass.
    A row the tool wrote always has one, so without it nothing says which export its numbers mean."""
    return _cell(r, "export") == code if _cell(r, "export") else _by_hand(r)


def read_sheet(path):
    """The sheet's rows, without the empty ones a spreadsheet program may leave behind."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if any(_cell(r, c) for c in r if c)]


class Renumber:
    """Track numbers of an earlier export -> numbers of the same objects in a new one, found by their boxes."""

    def __init__(self, old, new):
        box = ["x", "y", "w", "h"]
        self.old = {int(i): (d.frame.to_numpy(int), C.to_xyxy(d[box].values)) for i, d in old.gt_all.groupby("id")}
        self.new = {int(f): (d.id.to_numpy(int), C.to_xyxy(d[box].values)) for f, d in new.gt_all.groupby("frame")}

    def __call__(self, number, first=None, last=None):
        """The new number of object `number`, judged from the frame before `first` to the frame after `last`; None
        unless exactly one object fits: the mean IoU over the old object's frames (a missing box counts 0) is at least
        SAME, and it leads the next best by AHEAD, or its boxes are the very same and the next best's are not."""
        none = np.empty(0, int), np.empty((0, 4))
        frames, boxes = self.old.get(int(number), none)
        if first is not None and last is not None:
            inside = (frames >= first - 1) & (frames <= last + 1)
            frames, boxes = frames[inside], boxes[inside]
        total = {}
        for f, b in zip(frames, boxes):
            ids, there = self.new.get(int(f), none)
            for i, v in zip(ids, C.iou_matrix(b[None], there)[0]):
                total[int(i)] = total.get(int(i), 0.0) + float(v)
        best = sorted(((v / len(frames), i) for i, v in total.items()), reverse=True)[:2] + [(0.0, None)] * 2
        (a, who), (b, _) = best[:2]
        return who if a >= SAME and (a - b >= AHEAD or a > 0.999 >= b) else None


def renumbered(rows, renumber):
    """Rows of an earlier sheet with the new export's numbers -> (rows, how many numbers changed). A number that fits
    no single object is emptied, and the row's notes keep it."""
    out, changed = [], 0
    for r in rows:
        r = dict(r)
        first, last = _number(r.get("first_frame")), _number(r.get("last_frame"))
        for c, what in (("track", "object"), ("occluder_id", "occluder")):
            n = _number(r.get(c))
            if n is None:                      # empty, 'scene', 'unknown'
                continue
            new = renumber(n, first, last)
            changed += new is not None and new != n
            r[c] = "" if new is None else str(new)
            if new is None:
                r["notes"] = "; ".join(x for x in (_cell(r, "notes"), f"{what} was {n} in the previous export") if x)
        out.append(r)
    return out, changed


def _translate(path, copy, code, seq):
    """The answered and added rows of the sheet at `path` in the numbers of the new export (`code`, `seq`) -> (rows,
    numbers changed). Stops, before any file is touched, when it cannot know which export the old numbers mean."""
    rows = read_sheet(path)
    old = [r for r in rows if _answered(r) or _by_hand(r)]
    if not old:
        return [], 0
    named = {_cell(r, "export") for r in rows} - {""}
    have = export_code(copy) if os.path.exists(copy) else None
    if (named or {have}) == {code}:
        return old, 0
    way_out = "or start a blank sheet with another --out. Nothing was changed."
    if len(named) > 1:
        sys.exit(f"{path} holds rows from {len(named)} exports ({', '.join(sorted(named))}), so their track numbers "
                 f"cannot be told apart. Keep the rows of one export only, {way_out}")
    if have is None:
        sys.exit(f"{path} holds answers, but the export it was made from is missing: {copy}. Track numbers can change "
                 f"between exports, so the answers cannot be carried over without it. Put it back, {way_out}")
    if named and have not in named:
        sys.exit(f"{path} was made from export {named.pop()}, but {copy} is another one ({have}). Put the right export "
                 f"there, {way_out}")
    return renumbered(old, Renumber(CV.to_sequence(*CV.read_cvat_video(copy), seq.name, seq.fps), seq))


def merge_answers(events, old, code=""):
    """Carry answers from an earlier sheet to events with the same object and frames (numbers already translated).
    Returns (rows, carried, kept): kept = earlier rows that match no event and hold answers or were added by hand;
    they go at the end. So does a second answer for the same event, if it differs from the first."""
    answers = lambda r: [_cell(r, c) for c in ANSWERS]
    old_by_key = {}
    for r in old:
        old_by_key.setdefault(_key(r), r)
    used, carried, rows = {}, 0, []
    for e in events:
        r = {c: e.get(c, "") for c in COLUMNS}
        o = old_by_key.get(_key(r))
        if o is not None:
            used[_key(r)] = o
            r.update(zip(ANSWERS, answers(o)))
            carried += _answered(r)
        rows.append(r)
    kept = []
    for r in old:
        first = used.get(_key(r))
        if first is r or (first is not None and answers(first) == answers(r)) or not (_answered(r) or _by_hand(r)):
            continue
        k = {c: (r.get(c) or "") for c in COLUMNS}
        k["strip"] = ""                        # its picture was replaced
        if _cell(r, "export") or not _by_hand(r):
            k["export"] = code                 # its numbers are the new export's now
        kept.append(k)
    return rows + kept, carried, kept


def make_sheet(cvat_path, frames, clip, out, fps=10.0):
    read = FrameReader(frames)
    seq, meta = load_clip(cvat_path, clip, fps, read.size())
    events = find_events(seq)
    path, copy = os.path.join(out, f"{clip}_events.csv"), os.path.join(out, f"{clip}_events_export.zip")
    was = os.path.exists(path)
    old, changed = _translate(path, copy, meta["export"], seq) if was else ([], 0)

    sdir = os.path.join(out, f"{clip}_strips")                      # from here on files change
    os.makedirs(sdir, exist_ok=True)
    for p in glob.glob(os.path.join(sdir, "E[0-9]*.jpg")) + glob.glob(os.path.join(sdir, "frame_[0-9]*.jpg")):
        os.remove(p)                                                # only this tool's own pictures: their IDs may be old
    for i, e in enumerate(events, 1):
        e["event"], e["export"] = f"E{i:03d}", meta["export"]
        e["strip"] = f"{clip}_strips/{e['event']}.jpg"
        e["cvat_first"], e["cvat_last"] = cvat_frame(e["first_frame"], meta), cvat_frame(e["last_frame"], meta)
        draw_strip(seq, e, meta, read, os.path.join(out, e["strip"]))
    rows, carried, kept = merge_answers(events, old, meta["export"])
    part, copy_part = os.path.join(out, f"{clip}_events.part.csv"), os.path.join(out, f"{clip}_events_export.part.zip")
    with open(part, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader(); w.writerows(rows)
    shutil.copyfile(cvat_path, copy_part)
    if was:                                                         # the previous sheet with the export it belongs to
        shutil.copyfile(path, os.path.join(out, f"{clip}_events.prev.csv"))
        if os.path.exists(copy):
            shutil.copyfile(copy, os.path.join(out, f"{clip}_events_export.prev.zip"))
    os.replace(part, path)
    os.replace(copy_part, copy)
    unnamed = [r for r in rows if _cell(r, "verdict").lower() == "occlusion" and not _cell(r, "occluder_id")]
    return dict(path=path, events=len(events), carried=carried, kept=kept, renumbered=changed, unnamed=unnamed)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cvat", help="<clip>_cvat.zip (CVAT for video 1.1) or its annotations.xml")
    ap.add_argument("--frames", help="folder or zip of the frames the CVAT task was made from "
                                     "(default: frames.zip next to the export)")
    ap.add_argument("--clip", required=True, help="clip name, e.g. C01")
    ap.add_argument("--out", help="folder for <clip>_events.csv and <clip>_strips/ (default: the export's folder)")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--show", type=int, metavar="FRAME", help="make no sheet, only a picture of this CVAT frame with every ID")
    a = ap.parse_args(argv)
    here = os.path.dirname(a.cvat) or "."
    frames, out = a.frames or os.path.join(here, "frames.zip"), a.out or here
    if a.show is not None:
        read = FrameReader(frames)
        seq, meta = load_clip(a.cvat, a.clip, a.fps, read.size())
        p = os.path.join(out, f"{a.clip}_strips", f"frame_{a.show}.jpg")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        try:
            f = draw_frame(seq, meta, read, a.show, p)
        except FileNotFoundError as e:
            sys.exit(f"{a.clip}: CVAT frame {a.show} does not exist ({e})")
        return print(f"CVAT frame {a.show} is frame {f} on the sheet -> {p}")
    r = make_sheet(a.cvat, frames, a.clip, out, a.fps)
    say = lambda k: (f"  {k['event'] or '(added)'}: object {k['track'] or '?'}, "
                     f"frames {k['first_frame']}-{k['last_frame']}" + (f" ({k['notes']})" if k["notes"] else ""))
    print(f"{r['events']} proposed occlusions -> {r['path']} (pictures in {a.clip}_strips/)")
    if r["carried"]:
        print(f"carried over the answers of {r['carried']} events from the previous sheet")
    if r["renumbered"]:
        print("this export numbers its tracks differently; numbers on your rows changed to the same objects' new ones: "
              f"{r['renumbered']}")
    if r["unnamed"]:
        print("these rows say 'occlusion' but name no occluder; please fill in occluder_id:")
        print("\n".join(map(say, r["unnamed"])))
    if r["kept"]:
        print(f"{len(r['kept'])} earlier rows match no event now; kept at the end, please check them:")
        print("\n".join(map(say, r["kept"])))


if __name__ == "__main__":
    main()
