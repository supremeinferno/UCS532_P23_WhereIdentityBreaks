"""
tools/pre_annotate.py - turn a filmed clip into a labelling task, with first boxes already drawn.

    python tools/pre_annotate.py VIDEO.mp4 --clip C01 --start 125 --duration 45

Writes into annotate_kit/C01/, which is never committed:
  frames.zip           the frames to make the CVAT task from: 10 a second, at most 1920 pixels wide
  prelabels_cvat.zip   first boxes and IDs to upload into that task (format "CVAT 1.1")
  clip.json            how the frames were cut, the video's sha256, and whether pre-labels were made

--no-prelabels draws no boxes: for labelling from scratch, and for the blind second annotation.
What to do with the files is in docs/v2_annotation_guide.md, "Making the labelling task".

The boxes come from RT-DETR-L (COCO) + ByteTrack, i.e. NOT from a detector under evaluation
(v2 compares YOLO11-X with COCO weights and with UVH-26 weights): if one of them seeded the
ground truth, objects it misses would tend to be missing from the ground truth too, and it
would look better than it is. RT-DETR-L shares COCO's training data with one of them, so
clip.json records whether pre-labels were made ("prelabels"), and the detection study reports
clips with and without them apart (docs/v2_detection_own_clips.md).
For the same reason this tool never says how many occlusions it found: a clip must be chosen by
eye, not by what a detector trained on COCO sees in it (guide, Step 2).

These boxes are only a starting point: every track must be checked by a person. Classes are a
guess; auto-rickshaws, e-rickshaws, LCVs, mini-buses and animals are never drawn (COCO has no such
classes). COCO boxes a rider apart from the two-wheeler or cycle; the guide puts riders inside the
vehicle's box, so person boxes that ride one (the rule in p23/detstudy.join_riders) are folded into
the vehicle box before tracking.

Only some frames of a track are written, as keyframes, and CVAT draws straight lines between them.
So one correction also moves the frames around it, and a box stays on an object the tracker lost
for a while, as the guide asks. An object that is lost for good ends where it was last seen.
"""
import os, re, sys, glob, json, argparse, zipfile
from collections import Counter
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from p23 import core as C, cvat as CV, data as D, detstudy as DS     # noqa: E402

RIDDEN = {1, 3}      # COCO bicycle, motorcycle
PERSON = 0
WEIGHTS = "rtdetr-l.pt"
WEIGHTS_SHA256 = "6de60b10d4bc566f00cda0f5b4d64afe4b66d48dc9695d2171effb7859d8e73f"
MAX_STEP = 10        # frames between two keyframes (1 s), as the guide asks of people
MIN_IOU = 0.85       # the straight line must overlap every box it replaces by this much
MIN_LIFE = 5         # frames: shorter tracks are noise
MIN_HEIGHT = 20      # pixels: the guide's size limit (Step 4)


def fold_riders(b, s, c):
    """Fold COCO person boxes that ride a bicycle or motorcycle into that vehicle's box.
    b: (n, 4) xyxy, s: scores, c: COCO class ids. Returns the kept boxes, scores and classes."""
    b = np.asarray(b, float).reshape(-1, 4); c = np.asarray(c, int); s = np.asarray(s, float)
    veh, per = np.flatnonzero(np.isin(c, list(RIDDEN))), np.flatnonzero(c == PERSON)
    if not len(veh) or not len(per):
        return b, s, c
    joined = DS.join_riders(b[veh], b[per])
    out = b.copy(); out[veh] = joined
    rides = np.zeros(len(b), bool)
    for j in per:      # a rider's top is above the vehicle's (rule 3), so riding always changes the box
        rides[j] = bool((DS.join_riders(b[veh], b[[j]]) != b[veh]).any())
    keep = ~rides
    return out[keep], s[keep], c[keep]


def between(boxes, a, b, f):
    """CVAT's box at frame f between keyframes a and b: a straight line."""
    k = (f - a) / (b - a)
    return tuple(p + (q - p) * k for p, q in zip(boxes[a], boxes[b]))


def keyframes(boxes, max_step=MAX_STEP, min_iou=MIN_IOU):
    """The frames of a track to keep as keyframes. boxes: {frame: (x, y, w, h)}.

    From each kept frame, go on to the furthest frame, at most max_step later, for which the straight line still
    overlaps every box in between by min_iou. Both sides of a gap are kept: the last frame before the object was lost
    and the first one after."""
    fr = sorted(boxes)

    def fits(i, j):
        line = [between(boxes, fr[i], fr[j], fr[k]) for k in range(i + 1, j)]
        real = [boxes[fr[k]] for k in range(i + 1, j)]
        return (np.diag(C.iou_matrix(C.to_xyxy(line), C.to_xyxy(real))) >= min_iou).all()

    keep, i = [fr[0]], 0
    while i < len(fr) - 1:
        j = i + 1
        while (fr[j] - fr[i] < max_step and j + 1 < len(fr) and fr[j + 1] - fr[j] == 1 and fr[j] - fr[i] == j - i
               and fits(i, j + 1)):
            j += 1
        keep.append(fr[j]); i = j
    return keep


def make_tracks(trk, cls_of_box, width, height):
    """ByteTrack's rows (frame, id, x, y, w, h, score) -> [(label, {keyframe: box})] for CV.write_cvat_video.

    A track's label is the most frequent class of the detections it covered. Boxes are cut at the picture's edge."""
    votes, per = {}, {}
    for r in trk:
        f, t = int(r[0]), int(r[1])
        b, c = cls_of_box.get(f, (np.empty((0, 4)), []))
        if len(b):
            iou = C.iou_matrix(C.to_xyxy([r[2:6]]), b)[0]
            if iou.max() > 0.5:
                votes.setdefault(t, Counter())[D.COCO_TO_OWN[int(c[iou.argmax()])]] += 1
        x0, y0 = max(0.0, r[2]), max(0.0, r[3])
        x1, y1 = min(float(width), r[2] + r[4]), min(float(height), r[3] + r[5])
        if x1 - x0 >= 1 and y1 - y0 >= 1:
            per.setdefault(t, {})[f] = (x0, y0, x1 - x0, y1 - y0)
    out = []
    for t in sorted(per, key=lambda t: (min(per[t]), t)):
        boxes = per[t]
        if len(boxes) < MIN_LIFE or max(b[3] for b in boxes.values()) < MIN_HEIGHT:
            continue
        label = votes.get(t, Counter({"car": 1})).most_common(1)[0][0]
        out.append((label, {f: boxes[f] for f in keyframes(boxes)}))
    return out


def detect(paths, weights, conf):
    """RT-DETR-L's boxes on each frame: yields (path, boxes xyxy, scores, COCO classes)."""
    from ultralytics import RTDETR
    from ultralytics.utils.downloads import attempt_download_asset
    weights = str(attempt_download_asset(weights))
    D.check_sha256(weights, WEIGHTS_SHA256, "RT-DETR-L weights")       # before the file is opened: loading it runs code
    model = RTDETR(weights)
    for i in range(0, len(paths), 16):
        for p, r in zip(paths[i:i + 16], model.predict(paths[i:i + 16], conf=conf, classes=sorted(D.COCO_TO_OWN), verbose=False)):
            yield p, r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)


def prelabels(paths, meta, weights, conf, ext):
    dets, cls_of_box = {}, {}
    for p, b, s, c in detect(paths, weights, conf):
        f = int(os.path.splitext(os.path.basename(p))[0])
        b, s, c = fold_riders(b, s, c)
        dets[f] = np.c_[b, s] if len(b) else np.empty((0, 5))
        cls_of_box[f] = (b, c)
    C.setup_public_code(ext)
    trk = C.run_byte(dets, 1, meta["n_frames"], meta["fps"], track_buffer=30 * 30.0 / meta["fps"] * 2,
                     size=(meta["height"], meta["width"]))
    return make_tracks(trk, cls_of_box, meta["width"], meta["height"])


def main(argv=None):
    ap = argparse.ArgumentParser(description="Turn a filmed clip into a labelling task, with first boxes already drawn.")
    ap.add_argument("video")
    ap.add_argument("--clip", required=True, help="the clip's name, for example C01: letters, digits, - and _")
    ap.add_argument("--start", type=float, default=0.0, help="seconds to skip at the start")
    ap.add_argument("--duration", type=float, default=30.0, help="seconds to keep (the guide: 30-60)")
    ap.add_argument("--fps", type=float, default=10.0, help="frames per second to keep (the guide: 10)")
    ap.add_argument("--no-prelabels", action="store_true", help="draw no boxes")
    ap.add_argument("--out", help="folder to write into (default annotate_kit/<clip>)")
    ap.add_argument("--weights", default=WEIGHTS)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--ext", default=os.path.join(ROOT, "data", "ext"))
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", a.clip):
        sys.exit(f"--clip {a.clip!r}: use letters, digits, - and _ only, because it names files and folders")
    out = a.out or os.path.join(ROOT, "annotate_kit", a.clip)
    if os.path.isdir(out) and os.listdir(out):
        sys.exit(f"{out} is not empty. Give this clip another name, or move that folder away first: frames of two clips "
                 "must not mix.")

    fdir = os.path.join(out, "frames")
    print(f"cutting {a.duration:g} s from {a.video}, {a.fps:g} frames a second ...", flush=True)
    meta = D.extract_frames(a.video, fdir, a.start, a.duration, a.fps)
    if not meta["n_frames"]:
        sys.exit(f"no frames after {a.start:g} s: is the video that long?")
    meta.update(name=a.clip, video_file=os.path.basename(a.video), video_sha256=D.sha256(a.video),
                prelabels=not a.no_prelabels)
    paths = sorted(glob.glob(os.path.join(fdir, "*.jpg")))
    with zipfile.ZipFile(os.path.join(out, "frames.zip"), "w", zipfile.ZIP_STORED) as z:
        for p in paths:
            z.write(p, os.path.basename(p))
    print(f"{len(paths)} frames of {meta['width']}x{meta['height']}")
    if (meta["width"], meta["height"]) != (1920, 1080):
        print("note: the guide asks for landscape video of at least 1080p, which gives 1920x1080")
    if len(paths) < round(a.duration * a.fps):
        print(f"note: the video ended early, so the clip has {len(paths) / a.fps:g} s instead of {a.duration:g} s")
    if not a.no_prelabels:
        print("drawing first boxes ...", flush=True)
        tracks = prelabels(paths, meta, a.weights, a.conf, a.ext)
        CV.write_cvat_video(os.path.join(out, "prelabels_cvat.zip"), tracks, meta["n_frames"])
        meta["prelabel_weights_sha256"] = WEIGHTS_SHA256
        print("first boxes drawn. If you do not upload them, change \"prelabels\" to false in clip.json")
    with open(os.path.join(out, "clip.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"written: {out}\nnext: docs/v2_annotation_guide.md, \"Making the labelling task\"")
    return meta


if __name__ == "__main__":
    main()
