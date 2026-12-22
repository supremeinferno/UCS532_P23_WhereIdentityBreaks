"""
p23/data.py - getting the three data sources onto disk, the same way on every machine.

  1. DanceTrack (CVPR 2022), validation split, public ground truth. A fixed subset
     (the first N sequences in name order) is used; the list is written to the log.
  1b. FastTracker-MOT (Hashempoor & Hwang 2025): 12 dense urban-traffic CCTV videos with
     public ground truth (track IDs, 9 traffic classes), our dense-traffic evaluation set.
  2. Our own Indian intersection clip: a video plus the CVAT "MOT 1.1" export of
     its annotations. Frames are extracted by extract_frames(), which the
     annotation tool (tools/pre_annotate.py) also uses, so frame numbers match.
  3. UVH-26 (IISc 2025, Bengaluru CCTV): only the validation annotation file is
     downloaded (no images), for occlusion statistics; optionally its released
     YOLO11-X detector weights, for the Indian-detector comparison.

Datasets are never committed to the repository; they are downloaded into data/.
"""
import os, re, io, json, glob, shutil, zipfile, tarfile, hashlib
import pandas as pd

from .core import Sequence, load_mot_txt, load_mot_sequence, GT_COLS

# Labels used for our own clip (and pre-loaded into CVAT). Order = class id 1..6.
OWN_LABELS = ["pedestrian", "cycle", "two-wheeler", "auto-rickshaw", "e-rickshaw", "car", "lcv", "mini-bus", "bus",
              "truck", "animal", "other", "ignore_region"]   # v2 guide, Step 3 (same list as p23/cvat.py)
# COCO -> our labels, used only to pre-draw boxes for the annotators.
COCO_TO_OWN = {0: "pedestrian", 1: "cycle", 2: "car", 3: "two-wheeler", 5: "bus", 7: "truck"}


# ----------------------------------------------------------------------------
# DanceTrack
# ----------------------------------------------------------------------------
def _seq_names(names):
    return sorted({m.group(0) for n in names for m in [re.search(r"dancetrack\d{4}", n)] if m})


def get_dancetrack(cfg, log):
    """Return the chosen DanceTrack validation sequences as Sequence objects."""
    root = cfg.get("local_dir") or os.path.join(cfg["_data_dir"], "dancetrack")
    n = int(cfg["n_seqs"])

    def found():
        out = []
        for g in sorted(glob.glob(f"{root}/**/gt/gt.txt", recursive=True)):
            d = os.path.dirname(os.path.dirname(g))
            if os.path.isdir(f"{d}/img1") and os.path.exists(f"{d}/seqinfo.ini"):
                out.append(d)
        val = [d for d in out if f"{os.sep}{cfg['split']}{os.sep}" in d] or out
        return sorted(val, key=os.path.basename)[:n]

    if len(found()) < n and not (cfg.get("local_dir") and found()):
        from huggingface_hub import list_repo_files, hf_hub_download
        repo = cfg["hf_repo"]
        files = list_repo_files(repo, repo_type="dataset")
        log.info(f"DanceTrack repository {repo}: {len(files)} files, e.g. {files[:12]}")
        split = cfg["split"]
        arch = [f for f in files if f.lower().endswith((".zip", ".tar", ".tar.gz", ".tgz"))
                and re.search(rf"(^|[/_-]){split}([._/-]|$)", f.lower())]
        os.makedirs(root, exist_ok=True)
        if arch:
            for f in arch:
                log.info(f"downloading {repo}/{f} (several GB; a few minutes) ...")
                p = hf_hub_download(repo, f, repo_type="dataset", local_dir=os.path.join(cfg["_data_dir"], "hf"))
                _extract_subset(p, root, n, split, log)
                os.remove(p)
        else:
            seqs = _seq_names([f for f in files if f"/{split}/" in "/" + f])[:n]
            if not seqs:
                raise RuntimeError(f"No '{split}' archive or folder found in {repo}. Files: {files[:50]}")
            from huggingface_hub import snapshot_download
            log.info(f"downloading folders {seqs}")
            snapshot_download(repo, repo_type="dataset", local_dir=root,
                              allow_patterns=[f"*{s}/*" for s in seqs] + [f"*{s}/**" for s in seqs])
    dirs = found()
    if not dirs:
        raise RuntimeError(f"DanceTrack sequences not found under {root}")
    log.info(f"DanceTrack subset used ({len(dirs)} sequences): {[os.path.basename(d) for d in dirs]}")
    return [load_mot_sequence(d) for d in dirs]


def get_traffic(cfg, log):
    """FastTracker-MOT dense-traffic benchmark (2025): MOT layout <seq>/gt/gt.txt, img1/, seqinfo.ini."""
    root = cfg.get("local_dir") or os.path.join(cfg["_data_dir"], "traffic")
    wanted = list(cfg.get("sequences") or [])

    def found():
        out = {}
        for g in sorted(glob.glob(f"{root}/**/gt/gt.txt", recursive=True)):
            d = os.path.dirname(os.path.dirname(g))
            if os.path.isdir(f"{d}/img1"):
                out[os.path.basename(d)] = d
        return out

    have = found()
    missing = [s for s in wanted if s not in have] if wanted else ([] if have else ["*"])
    if missing and not (cfg.get("local_dir") and have):
        from huggingface_hub import snapshot_download
        sub = cfg["subdir"].strip("/")
        pats = [f"{sub}/{s}/*" for s in missing] if wanted else [f"{sub}/*"]
        log.info(f"downloading {cfg['hf_repo']} {missing} (about 1 GB per video) ...")
        snapshot_download(cfg["hf_repo"], repo_type="dataset", local_dir=root, allow_patterns=pats,
                          revision=cfg.get("revision"))
        have = found()
    names = [s for s in wanted if s in have] if wanted else sorted(have)
    if not names:
        raise RuntimeError(f"traffic sequences not found under {root}")
    if cfg.get("verify_gt", True):
        check_traffic_gt({s: have[s] for s in names}, cfg.get("gt_sha256") or {}, log)
    log.info(f"traffic benchmark: {len(names)} videos used: {names}")
    seqs = []
    for s in names:
        q = load_traffic_sequence(have[s], log)
        log.info(f"  {s}: {q.n_frames} frames, {q.fps:g} fps, {q.width}x{q.height}, "
                 f"{q.gt['id'].nunique()} tracks, {len(q.gt)} boxes, "
                 f"classes {q.gt.cls.map(q.class_names).value_counts().to_dict()}")
        seqs.append(q)
    return seqs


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


def _extract_subset(path, root, n, split, log):
    """Extract only the first n sequences (name order) of the split from a zip or tar."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            keep = _seq_names(names)[:n]
            members = [m for m in names if any(f"{k}/" in m for k in keep)]
            log.info(f"extracting {keep} ({len(members)} files)")
            z.extractall(root, members)
    else:
        with tarfile.open(path) as t:
            members = t.getmembers()
            keep = _seq_names([m.name for m in members])[:n]
            sel = [m for m in members if any(f"{k}/" in m.name for k in keep)]
            log.info(f"extracting {keep} ({len(sel)} files)")
            t.extractall(root, sel)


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


def _download_video(url, dst, log):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if "drive.google.com" in url or "docs.google.com" in url:
        import gdown
        gdown.download(url, dst, quiet=False, fuzzy=True)
    else:
        import urllib.request
        urllib.request.urlretrieve(url, dst)
    log.info(f"downloaded the clip to {dst}")


def get_own_clip(cfg, log):
    """Our annotated Indian intersection clip, or None if it is not in the repository yet."""
    meta_p, ann_p = cfg["meta"], cfg["annotations"]
    if not (os.path.exists(meta_p) and os.path.exists(ann_p)):
        log.info(f"own clip: {meta_p} or {ann_p} not found -> skipped")
        return None
    meta = json.load(open(meta_p))
    video = cfg.get("video_path") or "data/own_clip/video.mp4"
    if not os.path.exists(video):
        url = meta.get("video_url") or cfg.get("video_url")
        if not url:
            raise RuntimeError("own clip: no video at data/own_clip/video.mp4 and no video_url in "
                               f"{meta_p}. Put the video there or add its share link.")
        _download_video(url, video, log)
    if meta.get("video_sha256") and sha256(video) != meta["video_sha256"]:
        raise RuntimeError("own clip: the video differs from the one that was annotated (sha256 mismatch)")
    fdir = os.path.join(cfg["_data_dir"], "own_clip", "img1")
    if len(glob.glob(f"{fdir}/*.jpg")) != meta["n_frames"]:
        shutil.rmtree(fdir, ignore_errors=True)
        got = extract_frames(video, fdir, meta["start_s"], meta["duration_s"], meta["fps"], meta.get("max_side", 1920))
        if got["n_frames"] != meta["n_frames"]:
            raise RuntimeError(f"own clip: extracted {got['n_frames']} frames, annotations expect {meta['n_frames']}")
    gt, labels = _read_cvat_mot(ann_p)
    names = {i + 1: n for i, n in enumerate(labels)}
    gt = gt[(gt.flag != 0) & (gt.frame >= 1) & (gt.frame <= meta["n_frames"])].copy()
    seq = Sequence(meta.get("name", "OWN-INTERSECTION"), gt, gt.copy(), meta["n_frames"], meta["fps"],
                   meta["width"], meta["height"], fdir, "{:06d}.jpg", names, False)
    log.info(f"own clip: {seq.n_frames} frames at {seq.fps} fps, {gt['id'].nunique()} tracks, "
             f"{len(gt)} boxes, classes {gt.cls.map(names).value_counts().to_dict()}")
    return seq


def _read_cvat_mot(path):
    """Read gt/gt.txt and gt/labels.txt from a CVAT MOT 1.1 export (zip or folder)."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            gtn = [n for n in z.namelist() if n.endswith("gt/gt.txt")][0]
            labn = [n for n in z.namelist() if n.endswith("gt/labels.txt")]
            gt = load_mot_txt(io.BytesIO(z.read(gtn)))
            labels = z.read(labn[0]).decode().split() if labn else OWN_LABELS
    else:
        gt = load_mot_txt(os.path.join(path, "gt", "gt.txt"))
        lp = os.path.join(path, "gt", "labels.txt")
        labels = open(lp).read().split() if os.path.exists(lp) else OWN_LABELS
    return gt, labels


def write_cvat_mot(path, rows, labels=OWN_LABELS):
    """rows: iterable of (frame, track_id, x, y, w, h, class_id). Writes a CVAT-importable zip."""
    buf = io.StringIO()
    for f, t, x, y, w, h, c in rows:
        buf.write(f"{int(f)},{int(t)},{x:.2f},{y:.2f},{w:.2f},{h:.2f},1,{int(c)},1.0\n")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("gt/gt.txt", buf.getvalue())
        z.writestr("gt/labels.txt", "\n".join(labels) + "\n")


def vehicles_only(seq, exclude=("pedestrian",)):
    """The same clip with pedestrians removed from the ground truth (for vehicle-only detectors)."""
    keep = [c for c, n in seq.class_names.items() if n not in exclude]
    g = seq.gt_all[seq.gt_all.cls.isin(keep)].copy()
    out = Sequence(seq.name + "-vehicles", g, g.copy(), seq.n_frames, seq.fps, seq.width, seq.height,
                   seq.img_dir, seq.img_pattern, {c: seq.class_names[c] for c in keep}, False, seq.img_offset)
    return out


# ----------------------------------------------------------------------------
# UVH-26
# ----------------------------------------------------------------------------
# UVH-26's 14 classes (v1.0: Hatchback, Sedan, SUV, MUV, Bus, Truck, Three-wheeler, Two-wheeler, LCV,
# Mini-bus, Tempo-traveller, Bicycle, Van, Others) grouped into our labels. v2 fix: v1 listed
# '2-Wheeler', '3-Wheeler' and 'Cycle', which are not UVH-26's names, so 30,211 two-wheelers,
# 10,467 three-wheelers and 681 bicycles of the validation set silently became 'other'.
UVH_GROUPS = {"Two-wheeler": "two-wheeler", "Three-wheeler": "three-wheeler", "Bicycle": "cycle",
              "Hatchback": "car", "Sedan": "car", "SUV": "car", "MUV": "car", "Van": "car",
              "Bus": "bus-truck", "Mini-bus": "bus-truck", "Tempo-traveller": "bus-truck",
              "Truck": "bus-truck", "LCV": "bus-truck", "Others": "other",
              # v1's spellings, kept as aliases so either form maps the same way
              "2-Wheeler": "two-wheeler", "3-Wheeler": "three-wheeler", "Cycle": "cycle",
              "M. Bus": "bus-truck", "T. Traveller": "bus-truck", "Other": "other"}


def _norm(name):
    return str(name).lower().replace(" ", "").replace(".", "").replace("-", "").replace("_", "")


def _uvh_group(name):
    """Our label for one UVH-26 class name. An unknown name stops the run (v1 guessed, and guessed wrong)."""
    if name in UVH_GROUPS:
        return UVH_GROUPS[name]
    for k, v in UVH_GROUPS.items():
        if _norm(k) == _norm(name):
            return v
    raise ValueError(f"UVH-26 class '{name}' is not in UVH_GROUPS; add it there. Known: {sorted(UVH_GROUPS)}")


def uvh26_sequence(coco, log=None):
    """UVH-26 COCO annotations -> one Sequence with one 'frame' per image, classes grouped by UVH_GROUPS."""
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    grp = {k: _uvh_group(n) for k, n in cats.items()}
    groups = sorted(set(grp.values()))
    gid = {g: i + 1 for i, g in enumerate(groups)}
    img = {im["id"]: (im.get("width", 1920), im.get("height", 1080)) for im in coco["images"]}
    order = {iid: k + 1 for k, iid in enumerate(sorted(img))}
    rows = [[order[a["image_id"]], k + 1, *a["bbox"], 1, gid[grp[a["category_id"]]], 1.0]
            for k, a in enumerate(coco["annotations"]) if a["image_id"] in order]
    g = pd.DataFrame(rows, columns=GT_COLS)
    g = g[(g.w > 1) & (g.h > 1)]
    if log:
        log.info(f"UVH-26 validation: {len(img)} images, {len(g)} boxes, class groups "
                 f"{ {n: grp[k] for k, n in cats.items()} }")
    return Sequence("UVH-26-val", g, g.copy(), len(img), 1.0, 1920, 1080, None, "",
                    {v: k for k, v in gid.items()}, False)


def check_sha256(path, expected, what):
    """Stop if a downloaded file is not the pinned one."""
    if not expected:
        raise RuntimeError(f"{what}: no sha256 listed in the config, so {path} cannot be checked")
    got = sha256(path)
    if got != expected:
        raise RuntimeError(f"{what}: {path} has sha256 {got}, expected {expected}. "
                           "Delete the file and run again to download the pinned version.")


def get_uvh26_annotations(cfg, log):
    """Download only the UVH-26 validation COCO file at the pinned dataset commit, check its hash, and
    return it as one Sequence. v2 fix: v1 fell back to the newest files when its revision failed."""
    from huggingface_hub import list_repo_files, hf_hub_download
    repo, rev = cfg["hf_repo"], cfg["revision"]
    files = list_repo_files(repo, repo_type="dataset", revision=rev)
    js = [f for f in files if f.endswith(".json") and cfg["ann_pattern"].lower() in f.lower()]
    if len(js) != 1:
        raise RuntimeError(f"UVH-26: {len(js)} files match '{cfg['ann_pattern']}' in {repo}@{rev}, need exactly 1: {js[:10]}")
    p = hf_hub_download(repo, js[0], repo_type="dataset", revision=rev,
                        local_dir=os.path.join(cfg["_data_dir"], "uvh26"))
    check_sha256(p, cfg.get("ann_sha256"), "UVH-26 annotations")
    log.info(f"UVH-26: using {js[0]} (dataset commit {rev[:8]}, sha256 checked)")
    with open(p) as f:
        coco = json.load(f)
    return uvh26_sequence(coco, log), js[0], rev


def get_uvh26_detector(cfg, log):
    """Path to UVH-26's released YOLO11-X weights (Bengaluru CCTV, 14 vehicle classes) at the pinned
    model-repository commit, or None if they cannot be downloaded. Downloaded bytes that are not the
    pinned file stop the run. v2 fix: v1 looked in the wrong folder and never found the weights."""
    from huggingface_hub import hf_hub_download
    rev = cfg["detector_revision"]
    try:
        p = hf_hub_download(cfg["hf_repo"], cfg["detector_weights"], repo_type="model", revision=rev,
                            local_dir=os.path.join(cfg["_data_dir"], "uvh26"))
    except Exception as e:
        log.info(f"UVH-26 detector not available -> Indian-detector comparison skipped: {repr(e)[:200]}")
        return None
    check_sha256(p, cfg.get("detector_sha256"), "UVH-26 detector weights")
    log.info(f"UVH-26 detector: {p} (model commit {rev[:8]}, sha256 checked)")
    return p
