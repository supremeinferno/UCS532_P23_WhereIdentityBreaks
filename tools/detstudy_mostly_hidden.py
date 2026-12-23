"""
tools/detstudy_mostly_hidden.py - the check planned in docs/v2_detection_deviations.md ("Planned before the
analysis ran: if the mostly-hidden check trips"), written before the stamped analysis first ran.

The pre-registration (Section 7) says: if recall on mostly hidden boxes is above 0.3, look for an alignment
or matching error before reporting anything else. If either detector's recall on mostly hidden two-wheeler
boxes is above 0.3 (results.json, check_mostly_hidden: image size 640, score 0.25), this draws a seeded
sample of the mostly hidden boxes that either detector matched, so that each can be put in one category.

    python tools/detstudy_mostly_hidden.py          # after tools/detstudy_run.py analyse

Writes runs/v2/detstudy/mostly_hidden/:
  sample.csv       the sample, with empty category and note columns to fill in (committed)
  sheet_N.png      the pictures: dataset frames, so local only, like the eye-check sheets
In the pictures: green = the two-wheeler (ground truth), red = its Eq. 1 occluder, grey = other ground-truth
boxes, cyan = COCO two-wheeler and person detections, magenta = UVH-26 two-wheeler detections (score >= 0.25).
"""
import os, sys, json, argparse
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from p23 import core as C, data as D, detstudy as DS    # noqa: E402
from p23.util import load_config                         # noqa: E402

N_SAMPLE, SEED, LIMIT = 30, 0, 0.3
GREEN, RED, GREY, CYAN, MAGENTA = (0, 210, 0), (235, 0, 0), (170, 170, 170), (0, 200, 235), (235, 0, 235)


def tripped(R):
    """True if either detector's recall on mostly hidden boxes is above LIMIT."""
    m = R.get("check_mostly_hidden") or []
    return bool(m) and max(m[0]["recall_COCO"], m[0]["recall_UVH-26"]) > LIMIT


def sample(B, t):
    """Mostly hidden boxes in evaluated frames that either detector matched at score t: N_SAMPLE of them
    drawn at random with seed SEED, or all if fewer, in (video, frame, id) order."""
    m = B[(B.vis == "mostly") & B.ev.astype(bool) & ((B["hit_UVH-26"] >= t) | (B["hit_COCO"] >= t))]
    m = m.sort_values(["video", "frame", "id"]).reset_index(drop=True)
    if len(m) > N_SAMPLE:
        m = m.iloc[np.sort(np.random.default_rng(SEED).choice(len(m), N_SAMPLE, replace=False))]
    return m.reset_index(drop=True)


def crop(img, boxes, size=300):
    x0 = min(b[0] for b in boxes); y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes); y1 = max(b[3] for b in boxes)
    m = 0.5 * max(x1 - x0, y1 - y0, 40)
    x0, y0 = max(0, x0 - m), max(0, y0 - m)
    x1, y1 = min(img.width, x1 + m), min(img.height, y1 + m)
    c = img.crop((int(x0), int(y0), int(x1), int(y1)))
    s = min(size / c.width, size / c.height, 4.0)
    return c.resize((max(1, int(c.width * s)), max(1, int(c.height * s)))), (int(x0), int(y0), s)


def xyxy(r):
    return [float(r.x), float(r.y), float(r.x + r.w), float(r.y + r.h)]


def main(root, out):
    cfg = load_config(os.path.join(ROOT, "configs", "default.yaml"))
    S = cfg["detection_study"]
    R = json.load(open(os.path.join(out, "results.json")))
    if not tripped(R):
        print(f"recall on mostly hidden boxes is at most {LIMIT} for both detectors: the check does not trip")
        return
    t, z = S["conf"], S["imgsz"]
    smp = sample(pd.read_csv(os.path.join(out, f"boxes_{z}.csv.gz"), dtype={"video": str}), t)
    dst = os.path.join(out, "mostly_hidden")
    os.makedirs(dst, exist_ok=True)
    rows, tiles = [], []
    for video, g in smp.groupby("video", sort=True):
        q = D.load_traffic_sequence(os.path.join(root, video))
        C.add_occlusion(q)
        gt = q.gt_all
        names = q.class_names
        dets = {n: pd.read_csv(os.path.join(out, "dets", f"{n}_{z}", f"{video}.csv.gz")) for n in S["detectors"]}
        for _, r in g.iterrows():
            f, i = int(r.frame), int(r.id)
            fr = gt[gt.frame == f]
            me = fr[fr.id == i].iloc[0]
            occ = fr[fr.id == int(me.occluder)]
            show = [xyxy(me)] + ([xyxy(occ.iloc[0])] if len(occ) else [])
            img = Image.open(q.frame_path(f)).convert("RGB")
            c, (ox, oy, k) = crop(img, show)
            d = ImageDraw.Draw(c)
            rect = lambda b, col, w: d.rectangle([(b[0] - ox) * k, (b[1] - oy) * k, (b[2] - ox) * k, (b[3] - oy) * k],
                                                 outline=col, width=w)
            for _, o in fr[(fr.id != i) & (fr.id != int(me.occluder))].iterrows():
                rect(xyxy(o), GREY, 1)
            if len(occ):
                rect(xyxy(occ.iloc[0]), RED, 3)
            for n, col in (("COCO", CYAN), ("UVH-26", MAGENTA)):
                want = {DS._norm(x) for x in S["detectors"][n]["tw"] + S["detectors"][n]["person"]}
                dd = dets[n]
                dd = dd[(dd.frame == f) & (dd.conf >= t) & dd.cls.map(DS._norm).isin(want)]
                for _, o in dd.iterrows():
                    rect(xyxy(o), col, 2)
            rect(xyxy(me), GREEN, 3)
            k_ = len(rows) + 1
            cap = (f"#{k_} {video[5:]} f{f} id{i} hidden {me.occ:.2f}; "
                   f"COCO {r.hit_COCO if r.hit_COCO == r.hit_COCO else '-'} UVH {r['hit_UVH-26'] if r['hit_UVH-26'] == r['hit_UVH-26'] else '-'}")
            tiles.append((c, cap))
            rows.append(dict(sample=k_, video=video, frame=f, id=i, cls=names.get(int(me.cls)), hidden_share=round(float(me.occ), 3),
                             occluder_id=int(me.occluder),
                             occluder_cls=names.get(int(occ.iloc[0].cls)) if len(occ) else "",
                             hit_COCO=r.hit_COCO, hit_UVH26=r["hit_UVH-26"], category="", note=""))
    pd.DataFrame(rows).to_csv(os.path.join(dst, "sample.csv"), index=False)
    for s in range(0, len(tiles), 10):
        part = tiles[s:s + 10]
        w, h = 310, max(t_.height for t_, _ in part) + 22
        sheet = Image.new("RGB", (5 * w, h * ((len(part) + 4) // 5)), (255, 255, 255))
        for j, (im, cap) in enumerate(part):
            x, y = (j % 5) * w, (j // 5) * h
            sheet.paste(im, (x, y + 20))
            ImageDraw.Draw(sheet).text((x + 2, y + 4), cap, fill=(0, 0, 0))
        sheet.save(os.path.join(dst, f"sheet_{s // 10 + 1}.png"))
    print(f"{len(rows)} boxes drawn into {dst}; sort each into a category in sample.csv "
          "(depth-order error, alignment error, matching or code error, other)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.join(ROOT, "data/fasttracker"))
    ap.add_argument("--out", default=os.path.join(ROOT, "runs/v2/detstudy"))
    a = ap.parse_args()
    main(a.root, a.out)
