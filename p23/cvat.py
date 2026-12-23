"""p23/cvat.py - our own clips: CVAT exports in, a Sequence out (docs/v2_annotation_guide.md).

Two CVAT exports are read:
  - "CVAT for video 1.1" (XML, in a zip or bare): every box of every track, with the Outside and
    Occluded flags and our `scene_hidden` tick box. This is the source the analysis uses.
  - "MOT 1.1" (gt/gt.txt and gt/labels.txt in a zip): only used to cross-check the XML (Step 0).
CVAT numbers frames from 0; our sequences number them from 1.
"""
import io, re, zipfile
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from p23.core import Sequence, GT_COLS, load_mot_txt

# The guide's 12 labels plus ignore_region, in this order (class id = position + 1)
LABELS = ["pedestrian", "cycle", "two-wheeler", "auto-rickshaw", "e-rickshaw", "car", "lcv", "mini-bus", "bus",
          "truck", "animal", "other", "ignore_region"]
ATTRIBUTE = "scene_hidden"


def _read_member(path, pattern):
    """Bytes of the one file in a zip whose name matches pattern, or of path itself if it is not a zip."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if re.search(pattern, n)]
            if len(names) != 1:
                raise ValueError(f"{path}: expected one file matching {pattern}, found {names}")
            return z.read(names[0])
    with open(path, "rb") as f:
        return f.read()


def read_cvat_video(path):
    """Parse a 'CVAT for video 1.1' export.

    Returns (boxes, meta):
    boxes  one row per <box>: track, label, frame (CVAT's, from 0), x, y, w, h, outside, occluded,
           keyframe, scene_hidden (True/False, or None if the box has no such attribute)
    meta   labels (name -> list of attribute names), size, width, height, start_frame, stop_frame,
           frame_filter, mode
    """
    root = ET.fromstring(_read_member(path, r"(^|/)annotations\.xml$"))
    if root.tag != "annotations":
        raise ValueError(f"{path}: not a CVAT annotations file (root <{root.tag}>)")
    task = root.find("meta/task")                   # Element truth values are unreliable: test for None
    if task is None:
        task = root.find("meta/job")
    if task is None:
        task = ET.Element("task")
    txt = lambda tag, d=None: (task.findtext(tag) or d)
    labels = {}
    for lab in task.iter("label"):
        name = lab.findtext("name")
        if name is not None:
            labels[name] = [a.findtext("name") for a in lab.iter("attribute")]
    meta = dict(labels=labels, size=int(txt("size", 0)), mode=txt("mode"),
                width=int(task.findtext("original_size/width") or 0),
                height=int(task.findtext("original_size/height") or 0),
                start_frame=int(txt("start_frame", 0)), stop_frame=int(txt("stop_frame", 0)),
                frame_filter=txt("frame_filter", ""), version=root.findtext("version"))
    rows = []
    for tr in root.iter("track"):
        tid, lab = int(tr.get("id")), tr.get("label")
        for b in tr.iter("box"):
            att = {a.get("name"): (a.text or "").strip().lower() for a in b.iter("attribute")}
            sh = att.get(ATTRIBUTE)
            x1, y1, x2, y2 = (float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr"))
            rows.append((tid, lab, int(b.get("frame")), x1, y1, x2 - x1, y2 - y1, b.get("outside") == "1",
                         b.get("occluded") == "1", b.get("keyframe") == "1",
                         None if sh is None else sh in ("true", "1", "yes")))
    boxes = pd.DataFrame(rows, columns=["track", "label", "frame", "x", "y", "w", "h", "outside", "occluded",
                                        "keyframe", "scene_hidden"])
    return boxes, meta


def read_mot(path):
    """gt/gt.txt and gt/labels.txt of a CVAT 'MOT 1.1' export (zip). Frames from 1."""
    gt = load_mot_txt(io.BytesIO(_read_member(path, r"(^|/)gt/gt\.txt$")))
    try:
        labels = _read_member(path, r"(^|/)gt/labels\.txt$").decode().split()
    except ValueError:
        labels = []
    return gt, labels


def frame_step(meta):
    """CVAT's frame step from a frame filter such as 'step=3' (1 when there is none)."""
    m = re.search(r"step\s*=\s*(\d+)", meta.get("frame_filter") or "")
    return int(m.group(1)) if m else 1


def to_sequence(boxes, meta, name, fps, labels=LABELS, n_frames=None, img_dir=None):
    """Boxes of a 'CVAT for video' export -> Sequence (frames from 1, track IDs from 1).

    - Boxes marked Outside are dropped: Outside only means 'left the picture'.
    - Boxes kept while hidden stay in, as the guide asks.
    - ignore_region boxes become seq.ignore and are not objects.
    - scene_hidden becomes a column of gt and gt_all (False where the box has no attribute).
    A label not in `labels` stops the load, so a misspelt label cannot vanish silently.
    """
    unknown = sorted(set(boxes.label) - set(labels))
    if unknown:
        raise ValueError(f"{name}: labels not in the guide's list: {unknown}")
    step = frame_step(meta)
    b = boxes[~boxes.outside].copy()
    b["frame"] = (b.frame - meta.get("start_frame", 0)) // step + 1
    cls = {n: i + 1 for i, n in enumerate(labels)}
    ign = b[b.label == "ignore_region"]
    obj = b[b.label != "ignore_region"]
    g = pd.DataFrame({"frame": obj.frame.astype(int), "id": obj.track.astype(int) + 1, "x": obj.x, "y": obj.y,
                      "w": obj.w, "h": obj.h, "flag": 1, "cls": obj.label.map(cls).astype(int), "vis": 1.0})[GT_COLS]
    g["scene_hidden"] = obj.scene_hidden.fillna(False).astype(bool).values
    g = g.sort_values(["frame", "id"]).reset_index(drop=True)
    n = int(n_frames or meta.get("size") or (g.frame.max() if len(g) else 0))
    seq = Sequence(name, g, g.copy(), n, float(fps), int(meta.get("width") or 1920), int(meta.get("height") or 1080),
                   img_dir, "{:06d}.jpg", {i + 1: x for i, x in enumerate(labels) if x != "ignore_region"}, False, 0,
                   ign[["frame", "x", "y", "w", "h"]].reset_index(drop=True))
    return seq


def scene_hidden_as_hidden(seq):
    """Count the scene_hidden tick as hidden when occlusion events are made from our clips.

    Sets vis to 0 where scene_hidden is ticked and to 1 elsewhere, in seq.gt and seq.gt_all, so that
    p23.core.extract_events(seq, use_visibility=True) treats ticked frames as hidden at any threshold.
    vis is then a flag, not a visibility estimate: the tick only says "at least half hidden by something
    without a box". The occluder sheet (tools/occluder_sheet.py) and the occlusion events used to score
    tracking on our clips must both call this, so that the sheet labels exactly the events that are scored.
    The detection study does not call it: its hidden share is Eq. 1 from the boxes (core.add_occlusion,
    which never reads vis), as pre-registered; see docs/v2_detection_own_clips.md, Section 5.
    """
    for g in (seq.gt, seq.gt_all):
        g["vis"] = np.where(g["scene_hidden"].to_numpy(bool), 0.0, 1.0)
    return seq


def fill_size(meta, size=None):
    """meta with the picture size filled in from size = (width, height) of the frames.

    CVAT writes a picture size only for tasks made from a video file. Ours are made from pictures (frames.zip), so
    their exports have none and read_cvat_video returns 0 x 0 (seen in the source of CVAT v2.87.0, meta_for_task).
    An export that does give a size must agree with the frames."""
    have = (int(meta.get("width") or 0), int(meta.get("height") or 0))
    if size and all(have) and tuple(size) != have:
        raise ValueError(f"the export says the pictures are {have[0]}x{have[1]}, but the frames are {size[0]}x{size[1]}")
    return dict(meta, width=int(size[0]), height=int(size[1])) if size and not all(have) else meta


def export_problems(path):
    """What has to be put right in CVAT before a 'CVAT for video 1.1' export may be used: a list, empty if all is well.

    read_cvat_video would misread both of these without a word (seen in the source of CVAT v2.87.0):
      - a box turned with its round handle: the export gives the corners from before the turn, plus an angle;
      - a frame deleted in CVAT: its boxes are left out, and nothing says so. But a track that is not Outside has a box
        on every frame to the end of the clip, so a missing one gives the frame away.
    Frames are numbered as in CVAT, from 0."""
    meta = read_cvat_video(path)[1]
    step = frame_step(meta)
    last = meta["start_frame"] + (meta["size"] - 1) * step if meta["size"] else meta["stop_frame"]
    out, gone = [], set()
    for tr in ET.fromstring(_read_member(path, r"(^|/)annotations\.xml$")).iter("track"):
        box = sorted((int(b.get("frame")), b) for b in tr.iter("box"))
        turned = [(f, b) for f, b in box if float(b.get("rotation") or 0) % 360 and b.get("outside") != "1"]
        if turned:
            f, b = turned[0]
            x, y = ((float(b.get(p)) + float(b.get(q))) / 2 for p, q in (("xtl", "xbr"), ("ytl", "ybr")))
            out.append(f"the {tr.get('label')} at x {x:.0f}, y {y:.0f} on frame {f} has a turned box "
                       f"({len(turned)} frames). Set its angle back to 0")
        for (f, b), nxt in zip(box, [k for k, _ in box[1:]] + [last + step]):
            if b.get("outside") != "1":
                gone |= set(range(f + step, nxt, step))
    if gone:
        out.append(f"tracks have no box on frames {', '.join(map(str, sorted(gone)[:10]))}{' ...' if len(gone) > 10 else ''}, "
                   "though they are not Outside there. Restore the frames if they were deleted in CVAT. If a box was "
                   "drawn as a Shape, draw it again as a Track")
    return out


# ----------------------------------------------------------------------------
# The other way: what the kit (tools/pre_annotate.py) gives to CVAT
# ----------------------------------------------------------------------------
def label_list():
    """The label list to paste into CVAT's Raw tab: the guide's labels, each object with the scene_hidden tick box."""
    tick = dict(name=ATTRIBUTE, input_type="checkbox", mutable=True, values=["false"], default_value="false")
    return [dict(name=n, type="rectangle", attributes=[] if n == "ignore_region" else [dict(tick)]) for n in LABELS]


def write_cvat_video(path, tracks, n_frames):
    """Write tracks as a zip to upload into a CVAT task (Upload annotations, format "CVAT 1.1").

    tracks: a list of (label, {frame: (x, y, w, h)}), frames from 1, keyframes only. CVAT fills the frames between two
    keyframes along a straight line, so correcting one keyframe also corrects its neighbours. (An uploaded "MOT 1.1"
    file makes every frame a keyframe and marks every gap in a track as Outside.)
    A track that ends before the clip gets an Outside box on the next frame. Without it, CVAT would keep its last box
    until the end of the clip."""
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    for i, (label, boxes) in enumerate(tracks):
        if label not in LABELS:
            raise ValueError(f"{label!r} is not one of the guide's labels")
        tr = ET.SubElement(root, "track", id=str(i), label=label, source="file")
        frames = sorted(boxes)
        for f, out in [(f, 0) for f in frames] + ([(frames[-1] + 1, 1)] if frames[-1] < n_frames else []):
            x, y, w, h = boxes[min(f, frames[-1])]
            ET.SubElement(tr, "box", frame=str(f - 1), keyframe="1", outside=str(out), occluded="0", xtl=f"{x:.2f}",
                          ytl=f"{y:.2f}", xbr=f"{x + w:.2f}", ybr=f"{y + h:.2f}", z_order="0")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("annotations.xml", ET.tostring(root, encoding="utf-8", xml_declaration=True))
    return path
