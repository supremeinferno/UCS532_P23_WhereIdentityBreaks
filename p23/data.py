"""
p23/data.py - loading videos.

  * FastTracker-MOT (Hashempoor et al., 2025): 12 dense traffic-camera videos with public ground truth. The version is
    pinned: a ground-truth file with another sha256 stops the run. tools/get_data.py downloads the videos.
  * Our own clips: cutting a video into the frames that are labelled (tools/pre_annotate.py).
"""
import os, io, zipfile, hashlib

from .core import load_mot_sequence

# Labels used for our own clips (and pre-loaded into CVAT). Order = class id 1..13.
OWN_LABELS = ["pedestrian", "cycle", "two-wheeler", "auto-rickshaw", "e-rickshaw", "car", "lcv", "mini-bus", "bus",
              "truck", "animal", "other", "ignore_region"]   # v2 guide, Step 3 (same list as p23/cvat.py)
# COCO -> our labels, used only to pre-draw boxes for the annotators.
COCO_TO_OWN = {0: "pedestrian", 1: "cycle", 2: "car", 3: "two-wheeler", 5: "bus", 7: "truck"}


def check_traffic_gt(dirs, expected, log):
    """Stop unless every video's gt/gt.txt is the pinned 2026 release.

    The October 2025 release differs in 8 of the 12 files, and scores on the two
    cannot be compared. dirs maps video name -> folder; expected maps name -> sha256.
    """
    bad = []
    for name, d in sorted(dirs.items()):
        got = sha256(os.path.join(d, "gt", "gt.txt"))
        if expected.get(name) != got:
            bad.append(f"{name} (expected {expected.get(name, 'no hash listed')}, found {got})")
    if bad:
        raise RuntimeError("traffic ground truth is not the pinned release: " + "; ".join(bad) +
                           ". Delete these videos and run again to download the pinned revision.")
    log.info(f"traffic benchmark: all {len(dirs)} ground-truth files match the pinned release")


# FastTracker-MOT's gt/labels.txt (class id = line number); used only if a video lacks the file.
FASTTRACKER_LABELS = ["person", "bus_small", "bus_big", "truck_small", "truck_big", "car", "bike", "motorbike",
                      "ignore_region", "tractor", "trailor", "wheelchair", "heavy_equipment", "pm", "umbrella"]


def load_traffic_sequence(seq_dir, log=None):
    """One FastTracker-MOT video, with its own class names and its ignore region set aside.

    v2 fixes: (1) class names come from the video's labels.txt (v1 printed 'class 9');
    (2) the 'ignore_region' box is not an object: v1 kept it as a GT object in every
    frame, as a possible occluder in Eq. 1 and as an oracle detection. It is now
    removed from the GT and kept in seq.ignore, so TrackEval can skip what lies inside it.
    """
    q = load_mot_sequence(seq_dir)
    lab = next((p for p in (f"{seq_dir}/gt/labels.txt", f"{seq_dir}/labels.txt") if os.path.exists(p)), None)
    labels = open(lab).read().split() if lab else FASTTRACKER_LABELS
    if lab is None and log:
        log.info(f"  {os.path.basename(seq_dir)}: no labels.txt, using the published FastTracker class list")
    names = {i + 1: n for i, n in enumerate(labels)}
    ign = [c for c, n in names.items() if n == "ignore_region"]
    q.ignore = q.gt_all[q.gt_all.cls.isin(ign)][["frame", "x", "y", "w", "h"]].reset_index(drop=True)
    q.gt_all = q.gt_all[~q.gt_all.cls.isin(ign)].copy()
    q.gt = q.gt[~q.gt.cls.isin(ign)].copy()
    q.class_names = {c: n for c, n in names.items() if c not in ign}
    return q


# ----------------------------------------------------------------------------
# Our own clip
# ----------------------------------------------------------------------------
def frame_indices(src_fps, n_src, start_s, duration_s, out_fps):
    """Source-frame indices kept for the clip. Shared by the annotation tool and the pipeline."""
    first = int(round(start_s * src_fps))
    count = int(round(duration_s * out_fps))
    idx = [first + int(round(j * src_fps / out_fps)) for j in range(count)]
    return [i for i in idx if i < n_src]


def extract_frames(video, out_dir, start_s, duration_s, out_fps, max_side=1920):
    """Write the clip's frames as 000001.jpg, 000002.jpg, ... and return their meta-data."""
    import cv2
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video {video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    keep = frame_indices(src_fps, n_src, start_s, duration_s, out_fps)
    keep_set = {k: j + 1 for j, k in enumerate(keep)}
    os.makedirs(out_dir, exist_ok=True)
    i, written, size = 0, 0, None
    while written < len(keep):
        ok, fr = cap.read()
        if not ok:
            break
        if i in keep_set:
            h, w = fr.shape[:2]
            s = min(1.0, max_side / max(h, w))
            if s < 1.0:
                fr = cv2.resize(fr, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
            size = fr.shape[1], fr.shape[0]
            cv2.imwrite(os.path.join(out_dir, f"{keep_set[i]:06d}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            written += 1
        i += 1
    cap.release()
    return dict(src_fps=float(src_fps), n_src_frames=n_src, start_s=start_s, duration_s=duration_s,
                fps=float(out_fps), n_frames=written, width=size[0] if size else 0,
                height=size[1] if size else 0)


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def write_cvat_mot(path, rows, labels=OWN_LABELS):
    """rows: iterable of (frame, track_id, x, y, w, h, class_id). Writes a CVAT-importable zip."""
    buf = io.StringIO()
    for f, t, x, y, w, h, c in rows:
        buf.write(f"{int(f)},{int(t)},{x:.2f},{y:.2f},{w:.2f},{h:.2f},1,{int(c)},1.0\n")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("gt/gt.txt", buf.getvalue())
        z.writestr("gt/labels.txt", "\n".join(labels) + "\n")


def _norm(name):
    return str(name).lower().replace(" ", "").replace(".", "").replace("-", "").replace("_", "")


def check_sha256(path, expected, what):
    """Stop if a downloaded file is not the pinned one."""
    if not expected:
        raise RuntimeError(f"{what}: no sha256 listed in the config, so {path} cannot be checked")
    got = sha256(path)
    if got != expected:
        raise RuntimeError(f"{what}: {path} has sha256 {got}, expected {expected}. "
                           "Delete the file and run again to download the pinned version.")
