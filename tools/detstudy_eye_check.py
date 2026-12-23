"""
tools/detstudy_eye_check.py - draws ground-truth boxes for the by-eye frame check
(docs/v2_detection_preregistration.md, Section 4; docs/v2_detection_deviations.md, deviation 1).
No detector is run.

For each study video that failed the alignment check, 3 segments the check flagged are taken (one that
scored higher away from shift 0 first, then the largest claimed shift). In each, the frame where a
ground-truth object moves fastest is used, since fast objects show a time shift best. Only objects that
can be judged count: visible (hidden share under 0.25 by Eq. 1, p23.core.add_occlusion) and fully
inside the picture. The two fastest are cropped at full resolution with three boxes drawn:
    green   = ground truth at this frame
    magenta = ground truth 3 frames earlier
    cyan    = ground truth 3 frames later
If the vehicle fills the green box, frames and ground truth line up; a misalignment of 3 frames or
more would put the vehicle in the magenta or cyan box instead.

    python tools/detstudy_eye_check.py data/fasttracker runs/v2/detstudy/eye_check
"""
import sys, os, json
import numpy as np
from PIL import Image, ImageDraw

sys.modules["huggingface_hub"] = None
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from p23 import core as C                     # noqa: E402
from p23 import data as D                     # noqa: E402
from p23.util import load_config              # noqa: E402

SHIFT, MIN_H, MIN_SPEED, MAX_SPEED, MAX_OCC, EDGE = 3, 40, 2.0, 80.0, 0.25, 5
GREEN, MAGENTA, CYAN = (0, 200, 0), (220, 0, 220), (0, 200, 220)


class _Log:
    def info(self, m):
        print(m)


def frame_boxes(g):
    return {int(f): {int(i): (float(a), float(b), float(a + c), float(b + d)) for i, a, b, c, d in
                     zip(x.id, x.x, x.y, x.w, x.h)} for f, x in g.groupby("frame")}


def judgeable(g, W, H):
    """(frame, id) of boxes that are visible and fully inside the picture."""
    ok = (g.occ < MAX_OCC) & (g.x >= EDGE) & (g.y >= EDGE) & (g.x + g.w <= W - EDGE) & (g.y + g.h <= H - EDGE)
    return set(zip(g.frame[ok].astype(int), g.id[ok].astype(int)))


def centre(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def pick_frame(B, J, first, last):
    """The frame in [first, last] whose fastest moving object moves fastest (ties: more moving objects).
    Speeds over 1 and over 3 frames must agree within a factor of 2, which skips identity jumps."""
    best = None
    for f in range(first, last + 1):
        b0, bm, bp, b1, b2 = (B.get(f + k, {}) for k in (0, -SHIFT, SHIFT, -1, 1))
        mov = []
        for i, b in b0.items():
            if i in bm and i in bp and i in b1 and i in b2 and b[3] - b[1] >= MIN_H and (f, i) in J:
                v1 = float(np.linalg.norm(centre(b2[i]) - centre(b1[i])) / 2)
                v3 = float(np.linalg.norm(centre(bp[i]) - centre(bm[i])) / (2 * SHIFT))
                if MIN_SPEED <= v1 <= MAX_SPEED and 0.5 <= v3 / v1 <= 2:
                    mov.append((v1, i))
        mov.sort(reverse=True)
        key = (mov[0][0] if mov else 0.0, len(mov))
        if best is None or key > best[0]:
            best = (key, f, mov)
    return best[1], best[2]


def crop(img, boxes, size=360):
    x0 = min(b[0] for b in boxes); y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes); y1 = max(b[3] for b in boxes)
    m = 0.4 * max(x1 - x0, y1 - y0)
    x0, y0 = max(0, x0 - m), max(0, y0 - m)
    x1, y1 = min(img.width, x1 + m), min(img.height, y1 + m)
    c = img.crop((int(x0), int(y0), int(x1), int(y1)))
    s = min(size / c.width, size / c.height, 3.0)
    return c.resize((max(1, int(c.width * s)), max(1, int(c.height * s)))), (x0, y0, s)


def main(frames_root, out):
    cfg = load_config(os.path.join(ROOT, "configs", "default.yaml"))
    S = cfg["detection_study"]; A = S["alignment"]
    F = json.load(open(os.path.join(ROOT, "runs", "v2", "detstudy", "frames.json")))
    os.makedirs(out, exist_ok=True)
    record = {}
    for task in S["videos"]:
        if F[task]["verdict"] == "pass":
            continue
        q = D.load_traffic_sequence(os.path.join(frames_root, task))
        D.check_traffic_gt({task: os.path.join(frames_root, task)}, cfg["traffic"]["gt_sha256"], _Log())
        C.add_occlusion(q)
        g = q.gt_all
        B, J = frame_boxes(g), judgeable(g, q.width, q.height)
        fr = np.unique(np.linspace(1 + A["margin"], q.n_frames - A["margin"],
                                   A["segments"] * A["per_segment"]).round().astype(int))
        segs = list(zip(np.array_split(fr, A["segments"]), F[task]["segments"]))
        flagged = [(sg, s) for sg, s in segs
                   if s["best_shift"] is not None and abs(s["best_shift"]) > A["max_segment_shift"]]
        flagged.sort(key=lambda t: (-(t[1]["best_score"] > t[1]["score_at_0"]), -abs(t[1]["best_shift"])))
        chosen = flagged[:3]
        rest = [t for t in segs if all(t[1] is not c[1] for c in chosen)]
        while len(chosen) < 3 and rest:
            chosen.append(rest.pop(len(rest) // 2))
        rows, rec = [], []
        for sg, s in chosen:
            f, mov = pick_frame(B, J, int(s["first"]), int(s["last"]))
            img = Image.open(q.frame_path(f)).convert("RGB")
            b0, bm, bp = B.get(f, {}), B.get(f - SHIFT, {}), B.get(f + SHIFT, {})
            full = img.copy(); d = ImageDraw.Draw(full)
            for b in b0.values():
                d.rectangle(b, outline=GREEN, width=3)
            sc = 640 / full.width
            full = full.resize((640, int(full.height * sc)))
            tiles, objs = [full], []
            for v, i in mov[:2]:
                c, (ox, oy, k) = crop(img, [b0[i], bm[i], bp[i]])
                d = ImageDraw.Draw(c)
                for b, col, w in ((bm[i], MAGENTA, 1), (bp[i], CYAN, 1), (b0[i], GREEN, 2)):
                    d.rectangle([(b[0] - ox) * k, (b[1] - oy) * k, (b[2] - ox) * k, (b[3] - oy) * k],
                                outline=col, width=w)
                tiles.append(c)
                iou_m = float(C.iou_matrix(np.array([b0[i]]), np.array([bm[i]]))[0, 0])
                iou_p = float(C.iou_matrix(np.array([b0[i]]), np.array([bp[i]]))[0, 0])
                objs.append(dict(id=i, cls=q.class_names.get(int(g[(g.frame == f) & (g.id == i)].cls.iloc[0])),
                                 speed_px=round(v, 1), iou_with_minus3=round(iou_m, 3), iou_with_plus3=round(iou_p, 3)))
            hgt = max(t.height for t in tiles) + 24
            row = Image.new("RGB", (sum(t.width for t in tiles) + 10 * len(tiles), hgt), (255, 255, 255))
            x = 0
            for t in tiles:
                row.paste(t, (x, 24)); x += t.width + 10
            ImageDraw.Draw(row).text((4, 4), f"{task} frame {f} (segment {s['first']}-{s['last']}, "
                                             f"check said {s['best_shift']:+d})", fill=(0, 0, 0))
            rows.append(row)
            rec.append(dict(frame=f, segment=[s["first"], s["last"]], check_said=s["best_shift"],
                            moving_objects=len(mov), shown=objs))
        W = max(r.width for r in rows)
        sheet = Image.new("RGB", (W, sum(r.height for r in rows)), (255, 255, 255))
        y = 0
        for r in rows:
            sheet.paste(r, (0, y)); y += r.height
        sheet.save(os.path.join(out, f"{task}.png"))
        record[task] = rec
        print(task, json.dumps(rec))
    json.dump(record, open(os.path.join(out, "eye_check_frames.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
