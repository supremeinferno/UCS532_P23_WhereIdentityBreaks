"""
tools/detstudy_align_diag.py - exploratory frame-alignment diagnostic (NOT pre-registered; see
docs/v2_detection_deviations.md). Car, bus and truck boxes only: no two-wheeler box is produced.

For each FastTracker video: COCO YOLO11-X on 120 frames; for time shifts -10..10, detections are
matched one-to-one (Hungarian) to ground-truth cars, buses and trucks at frame f + shift, and the
mean IoU is taken over ground-truth boxes that move at least 2 px per frame (only moving objects
carry timing information). The best shift is bootstrapped over frames (1,000 resamples).

    python tools/detstudy_align_diag.py . runs/v2/detstudy/align_diag

One segment of one video (writes align_segment_<video>_<A>-<B>_n<N>.json):

    python tools/detstudy_align_diag.py . runs/v2/detstudy/align_diag --video V --range 487-670 --n 60
"""
import sys, os, json, argparse, numpy as np
sys.modules["huggingface_hub"] = None
ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("out")
ap.add_argument("--video", help="one video only (default: all 12)")
ap.add_argument("--range", help="sample frames only within A-B (default: 41 to the last frame - 40)")
ap.add_argument("--n", type=int, default=120, help="number of frames to sample")
args = ap.parse_args()
ROOT, OUT = os.path.abspath(args.root), args.out; sys.path.insert(0, ROOT)
os.makedirs(OUT, exist_ok=True)
from scipy.optimize import linear_sum_assignment
from p23.util import load_config
from p23 import core as C, data as D, detstudy as DS
cfg = load_config(f"{ROOT}/configs/default.yaml"); S = cfg["detection_study"]; A = S["alignment"]
from ultralytics import YOLO
model = YOLO(f"{ROOT}/{S['detectors']['COCO']['weights']}")
cls = sorted(DS.ids_for(model.names, A["det"]))
res = {}
for v in ([args.video] if args.video else sorted(S["frames"]["zip_sha256"])):
    q = D.load_traffic_sequence(f"{ROOT}/data/fasttracker/{v}")
    g = q.gt_all[q.gt_all.cls.isin(DS.ids_for(q.class_names, A["gt"]))].copy()
    g["cx"] = g.x + g.w / 2; g["cy"] = g.y + g.h / 2
    g = g.sort_values(["id", "frame"])
    sp = np.hypot(g.groupby("id").cx.diff(), g.groupby("id").cy.diff())
    g["speed"] = sp.fillna(0).values
    gb = {int(f): (C.to_xyxy(x[["x", "y", "w", "h"]].values), x.speed.values) for f, x in g.groupby("frame")}
    lo, hi = (int(x) for x in args.range.split("-")) if args.range else (41, q.n_frames - 40)
    fr = np.unique(np.linspace(lo, hi, args.n).round().astype(int))
    tag = f"{v}_{lo}-{hi}_n{args.n}" if args.range else v
    cache = f"{OUT}/dets_{tag}.npz"
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True); dets = z["dets"].item()
    else:
        dets = {}
        for i in range(0, len(fr), 8):
            ch = fr[i:i + 8]
            rr = model.predict([q.frame_path(int(f)) for f in ch], imgsz=640, conf=0.25, iou=0.7, classes=cls, device="mps", verbose=False)
            for f, r in zip(ch, rr): dets[int(f)] = r.boxes.xyxy.cpu().numpy()
        np.savez(cache, dets=np.array(dets, dtype=object))
    shifts = list(range(-10, 11))
    per = np.full((len(fr), len(shifts), 2), np.nan)        # per frame: sum IoU, count (moving GT only)
    for a, f in enumerate(fr):
        d = dets[int(f)]
        for b, s in enumerate(shifts):
            t, spd = gb.get(int(f) + s, (np.zeros((0, 4)), np.zeros(0)))
            if not len(d) or not len(t): continue
            iou = C.iou_matrix(d, t); r, c = linear_sum_assignment(-iou)
            keep = (iou[r, c] >= 0.3) & (spd[c] >= 2.0)
            per[a, b] = (iou[r, c][keep].sum(), keep.sum())
    tot = np.nansum(per, 0); curve = tot[:, 0] / np.maximum(tot[:, 1], 1)
    rng = np.random.default_rng(0); arg = []
    for _ in range(1000):
        k = rng.integers(0, len(fr), len(fr)); t2 = np.nansum(per[k], 0)
        arg.append(shifts[int(np.argmax(t2[:, 0] / np.maximum(t2[:, 1], 1)))])
    best = shifts[int(np.argmax(curve))]
    res[tag] = dict(best_shift=best, boot_2_5=float(np.percentile(arg, 2.5)), boot_97_5=float(np.percentile(arg, 97.5)),
                  share_boot_at_best=float(np.mean(np.array(arg) == best)), moving_pairs_at_0=int(tot[10, 1]),
                  curve={s: round(float(c), 4) for s, c in zip(shifts, curve)})
    c = res[tag]["curve"]
    print(f"{tag:44s} best {best:+d} boot95 [{res[tag]['boot_2_5']:+.0f},{res[tag]['boot_97_5']:+.0f}] "
          f"pairs {res[tag]['moving_pairs_at_0']:4d} | mIoU s=-3..3: " + " ".join(f"{c[s]:.3f}" for s in range(-3, 4)), flush=True)
name = f"align_segment_{tag}.json" if args.range else ("align_diag.json" if not args.video else f"align_diag_{args.video}.json")
json.dump(res, open(f"{OUT}/{name}", "w"), indent=1)
