"""
tools/pre_annotate.py - give the annotators a head start on our own clip.

  python tools/pre_annotate.py VIDEO.mp4 --start 5 --duration 30

Writes
  annotate_kit/frames.zip              the exact frames to create the CVAT task from
  annotate_kit/preannotations_mot.zip  boxes + track ids to upload into that task ("MOT 1.1")
  data_annotations/own_clip.json       how the frames were cut (+ the video's sha256)

The boxes come from RT-DETR-L (COCO) + ByteTrack, i.e. NOT from a detector under evaluation
(v2 compares YOLO11-X with COCO weights and with UVH-26 weights): if one of them seeded the
ground truth, objects it misses would tend to be missing from the ground truth too, and it
would look better than it is. RT-DETR-L shares COCO's training data with one of them, so
data/own/<clip>/clip.json records whether these pre-labels were used ("prelabels"), and the
detection study reports clips with and without them apart (docs/v2_detection_own_clips.md).
These boxes are only a starting point: every track must be checked by a person
(see docs/v2_annotation_guide.md). Auto-assigned classes are a guess; auto-rickshaws,
e-rickshaws, LCVs, mini-buses and animals are never auto-labelled (COCO has no such classes).
COCO boxes a rider apart from the two-wheeler or cycle; the guide puts riders inside the
vehicle's box, so person boxes that ride one (the rule in p23/detstudy.join_riders) are
folded into the vehicle box before tracking.
"""
import os, sys, json, argparse, zipfile, glob
from collections import Counter
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from p23 import core as C, data as D, detstudy as DS

RIDDEN = {1, 3}      # COCO bicycle, motorcycle
PERSON = 0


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--start", type=float, default=0.0, help="seconds to skip at the start")
    ap.add_argument("--duration", type=float, default=30.0, help="seconds to keep")
    ap.add_argument("--fps", type=float, default=10.0, help="frames per second to keep (the guide: 10)")
    ap.add_argument("--out", default="annotate_kit")
    ap.add_argument("--meta", default="data_annotations/own_clip.json")
    ap.add_argument("--name", default="OWN-CLIP-01")
    ap.add_argument("--weights", default="rtdetr-l.pt")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--video-url", default="", help="share link of the video (Google Drive 'anyone with the link')")
    ap.add_argument("--ext", default="data/ext")
    a = ap.parse_args()

    fdir = os.path.join(a.out, "frames")
    print(f"extracting {a.duration:.0f} s at {a.fps:g} fps from {a.video} ...")
    meta = D.extract_frames(a.video, fdir, a.start, a.duration, a.fps)
    meta.update(name=a.name, video_sha256=D.sha256(a.video), video_url=a.video_url, max_side=1920,
                labels=D.OWN_LABELS, video_file=os.path.basename(a.video))
    os.makedirs(os.path.dirname(a.meta) or ".", exist_ok=True)
    json.dump(meta, open(a.meta, "w"), indent=2)
    print(f"{meta['n_frames']} frames, {meta['width']}x{meta['height']}; wrote {a.meta}")

    with zipfile.ZipFile(os.path.join(a.out, "frames.zip"), "w", zipfile.ZIP_STORED) as z:
        for p in sorted(glob.glob(f"{fdir}/*.jpg")):
            z.write(p, os.path.basename(p))

    from ultralytics import YOLO, RTDETR
    model = RTDETR(a.weights) if "rtdetr" in a.weights else YOLO(a.weights)
    paths = sorted(glob.glob(f"{fdir}/*.jpg"))
    dets, cls_of_box = {}, {}
    for i in range(0, len(paths), 16):
        res = model.predict(paths[i:i + 16], conf=a.conf, classes=sorted(D.COCO_TO_OWN), verbose=False)
        for p, r in zip(paths[i:i + 16], res):
            f = int(os.path.splitext(os.path.basename(p))[0])
            b = r.boxes.xyxy.cpu().numpy(); s = r.boxes.conf.cpu().numpy(); c = r.boxes.cls.cpu().numpy().astype(int)
            b, s, c = fold_riders(b, s, c)
            dets[f] = np.c_[b, s] if len(b) else np.empty((0, 5))
            cls_of_box[f] = (b, c)

    C.setup_public_code(a.ext)
    trk = C.run_byte(dets, 1, meta["n_frames"], meta["fps"], track_buffer=30 * 30.0 / meta["fps"] * 2,
                     size=(meta["height"], meta["width"]))
    # class of each track = most frequent class of the detections it covered
    votes = {}
    for r in trk:
        b, c = cls_of_box.get(int(r[0]), (np.empty((0, 4)), []))
        if len(b):
            iou = C.iou_matrix(C.to_xyxy([r[2:6]]), b)[0]
            if iou.max() > 0.5:
                votes.setdefault(int(r[1]), Counter())[D.COCO_TO_OWN[int(c[iou.argmax()])]] += 1
    life = Counter(int(t) for t in trk[:, 1])
    lab_id = {n: i + 1 for i, n in enumerate(D.OWN_LABELS)}
    rows = [(int(r[0]), int(r[1]), *r[2:6], lab_id[votes.get(int(r[1]), Counter({"car": 1})).most_common(1)[0][0]])
            for r in trk if life[int(r[1])] >= 5]
    D.write_cvat_mot(os.path.join(a.out, "preannotations_mot.zip"), rows)
    print(f"pre-annotations: {len(set(r[1] for r in rows))} tracks, {len(rows)} boxes -> {a.out}/preannotations_mot.zip")
    # rough check of Gate 1 (>= 50 occlusion events) BEFORE anyone spends an evening annotating
    try:
        import pandas as pd
        g = pd.DataFrame([(f, t, x, y, w, h, 1, c, 1.0) for f, t, x, y, w, h, c in rows], columns=C.GT_COLS)
        s = C.Sequence("pre", g, g.copy(), meta["n_frames"], meta["fps"], meta["width"], meta["height"])
        C.add_occlusion(s)
        n_ev = len(C.extract_events(s))
        print(f"rough count of occlusion events in the pre-annotations: {n_ev} "
              f"({'fine' if n_ev >= 50 else 'LOW - consider a busier 30 s (another --start)'}; "
              f"the corrected annotations usually have more)")
    except Exception as e:
        print(f"(could not count occlusion events: {e!r})")
    print("next: follow docs/v2_annotation_guide.md (create the CVAT task from frames.zip, upload the pre-annotations, correct).")


if __name__ == "__main__":
    main()
