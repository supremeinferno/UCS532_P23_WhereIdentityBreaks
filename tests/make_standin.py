"""
tests/make_standin.py - tiny stand-in data with a KNOWN answer, for `bash run_all.sh --smoke`.

Builds, from the two sample photos shipped inside Ultralytics, a few short videos in
which people and a bus cross the frame at different depths (so they occlude each other):
  data_smoke/dancetrack/val/dancetrack00XX/   DanceTrack layout (img1/, gt/gt.txt, seqinfo.ini)
  data_smoke/traffic/.../train/task_*/        traffic-benchmark layout (0-based images, 2 classes)
  data_smoke/video.mp4 + own_clip.json + own_clip_mot.zip   our-clip layout (CVAT export)
These are NOT results. They only prove that every stage runs from a fresh clone.
"""
import os, sys, json, shutil
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from p23 import data as D


def sprites():
    import ultralytics
    from ultralytics import YOLO
    d = os.path.join(os.path.dirname(ultralytics.__file__), "assets")
    m = YOLO("yolov8n.pt")
    out = []
    for f in ("bus.jpg", "zidane.jpg"):
        im = cv2.imread(os.path.join(d, f))
        r = m.predict(im, conf=0.5, classes=[0, 5], verbose=False)[0]
        for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.cpu().numpy().astype(int), r.boxes.cls.cpu().numpy().astype(int)):
            crop = im[y1:y2, x1:x2]
            h = 230 if c == 0 else 300
            out.append((cv2.resize(crop, (int(crop.shape[1] * h / crop.shape[0]), h)), int(c)))
    return out


def scene(sp, n, seed, W=1280, H=720):
    rng = np.random.default_rng(seed)
    bg = np.full((H, W, 3), (118, 124, 118), np.uint8)
    bg = (bg + rng.integers(0, 12, bg.shape)).astype(np.uint8)
    objs = []
    for i, (s, c) in enumerate(sp[:6]):
        y = 120 + 55 * i
        v = rng.uniform(4, 8) * (1 if i % 2 == 0 else -1)
        x0 = rng.uniform(-200, 200) if v > 0 else rng.uniform(W - 500, W)
        objs.append((s, c, y, v, x0))
    frames, gt = [], []
    for f in range(n):
        im = bg.copy()
        for i in np.argsort([o[2] + o[0].shape[0] for o in objs]):      # far (higher) objects first
            s, c, y, v, x0 = objs[i]
            h, w = s.shape[:2]
            x = int(x0 + v * f + 12 * np.sin(f / 6 + i))
            xa, xb = max(0, x), min(W, x + w)
            if xb - xa < 20 or y + h > H:
                continue
            im[y:y + h, xa:xb] = s[:, xa - x:xb - x]
            gt.append((f, i + 1, xa, y, xb - xa, h, c))
        frames.append(im)
    return frames, gt


def main(root="data_smoke"):
    shutil.rmtree(root, ignore_errors=True)
    sp = sprites()
    # DanceTrack layout: two sequences at 20 fps, 8-digit file names, 1-based frames
    for k, seed in ((4, 1), (5, 2)):
        frames, gt = scene(sp, 160, seed)
        d = f"{root}/dancetrack/val/dancetrack{k:04d}"
        os.makedirs(f"{d}/img1"); os.makedirs(f"{d}/gt")
        for f, im in enumerate(frames):
            cv2.imwrite(f"{d}/img1/{f + 1:08d}.jpg", im)
        open(f"{d}/gt/gt.txt", "w").write("".join(f"{f + 1},{i},{x},{y},{w},{h},1,1,1\n" for f, i, x, y, w, h, c in gt))
        open(f"{d}/seqinfo.ini", "w").write(f"[Sequence]\nname=dancetrack{k:04d}\nimDir=img1\nframeRate=20\n"
                                            f"seqLength={len(frames)}\nimWidth=1280\nimHeight=720\nimExt=.jpg\n")
    # traffic-benchmark layout: 0-based file names, several classes, a seqinfo.ini with only the frame rate
    for k, seed in (("task_day_occlusion", 4), ("task_night_occlusion", 5)):
        frames, gt = scene(sp, 150, seed)
        d = f"{root}/traffic/FastTracker-Benchmark-MOT/train/{k}"
        os.makedirs(f"{d}/img1"); os.makedirs(f"{d}/gt")
        for f, im in enumerate(frames):
            cv2.imwrite(f"{d}/img1/{f:06d}.jpg", im)
        open(f"{d}/gt/gt.txt", "w").write("".join(f"{f + 1},{i},{x},{y},{w},{h},1,{3 if c == 5 else 1},1.0\n"
                                                  for f, i, x, y, w, h, c in gt))
        open(f"{d}/seqinfo.ini", "w").write("[Sequence]\nframeRate=25\n")
    # our-clip layout: a 30 fps video; we keep 8 s at 15 fps -> source frames 0, 2, 4, ...
    frames, gt = scene(sp, 260, 3)
    vw = cv2.VideoWriter(f"{root}/video.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720))
    for im in frames:
        vw.write(im)
    vw.release()
    meta = D.extract_frames(f"{root}/video.mp4", f"{root}/_check", 0, 8, 15)
    shutil.rmtree(f"{root}/_check")
    meta.update(name="OWN-STANDIN", video_sha256=D.sha256(f"{root}/video.mp4"), video_url="", max_side=1920,
                labels=D.OWN_LABELS)
    json.dump(meta, open(f"{root}/own_clip.json", "w"), indent=2)
    keep = {src: j + 1 for j, src in enumerate(D.frame_indices(30, 260, 0, 8, 15))}
    lab = {0: 1, 5: 5}                                  # person -> pedestrian, bus -> bus-truck
    D.write_cvat_mot(f"{root}/own_clip_mot.zip",
                     [(keep[f], i, x, y, w, h, lab[c]) for f, i, x, y, w, h, c in gt if f in keep])
    # a "second annotator" for frames 20-60: same boxes, jittered by 3 px, one identity swapped
    rng = np.random.default_rng(7)
    sec = [(keep[f] - 19, i if not (i in (1, 2) and keep[f] >= 40) else 3 - i, x + rng.normal(0, 3), y + rng.normal(0, 3), w, h,
            lab[c]) for f, i, x, y, w, h, c in gt if f in keep and 20 <= keep[f] <= 60]
    D.write_cvat_mot(f"{root}/own_clip_reannot_mot.zip", [(f + 19, *r) for f, *r in sec])
    print(f"stand-in data written to {root}/ ({meta['n_frames']} clip frames)")


if __name__ == "__main__":
    main()
