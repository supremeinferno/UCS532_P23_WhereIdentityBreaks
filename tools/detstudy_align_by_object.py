"""
tools/detstudy_align_by_object.py - which ground-truth objects drive a segment's alignment curve
(exploratory; docs/v2_detection_deviations.md). Reads the car/bus/truck detections cached by
tools/detstudy_align_diag.py --range, so run that first. No detector runs here.

    python tools/detstudy_align_by_object.py . task_night_right_turn_pedestrian_occlusion 487 670 60
"""
import sys, os, numpy as np
sys.modules["huggingface_hub"] = None
ROOT, V, LO, HI, N = os.path.abspath(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
sys.path.insert(0, ROOT)
from scipy.optimize import linear_sum_assignment
from p23.util import load_config
from p23 import core as C, data as D, detstudy as DS
S = load_config(f"{ROOT}/configs/default.yaml")["detection_study"]; A = S["alignment"]
q = D.load_traffic_sequence(f"{ROOT}/data/fasttracker/{V}")
g = q.gt_all[q.gt_all.cls.isin(DS.ids_for(q.class_names, A["gt"]))].copy()
g["cx"] = g.x + g.w / 2; g["cy"] = g.y + g.h / 2
g = g.sort_values(["id", "frame"])
g["speed"] = np.hypot(g.groupby("id").cx.diff(), g.groupby("id").cy.diff()).fillna(0).values
gb = {int(f): (C.to_xyxy(x[["x", "y", "w", "h"]].values), x.speed.values, x.id.values, x.cls.values) for f, x in g.groupby("frame")}
tag = f"{V}_{LO}-{HI}_n{N}"
dets = np.load(f"{ROOT}/runs/v2/detstudy/align_diag/dets_{tag}.npz", allow_pickle=True)["dets"].item()
shifts = list(range(-4, 5)); acc = {}
for f, d in dets.items():
    for s in shifts:
        t, spd, ids, cls = gb.get(int(f) + s, (np.zeros((0, 4)), np.zeros(0), np.zeros(0), np.zeros(0)))
        if not len(d) or not len(t): continue
        iou = C.iou_matrix(d, t); r, c = linear_sum_assignment(-iou)
        for a, b in zip(r, c):
            if iou[a, b] >= 0.3 and spd[b] >= 2.0:
                k = (int(ids[b]), q.class_names.get(int(cls[b])))
                acc.setdefault(k, {}).setdefault(s, []).append(iou[a, b])
for (i, cn), d in sorted(acc.items(), key=lambda kv: -len(kv[1].get(0, []))):
    n0 = len(d.get(0, []))
    if n0 < 3: continue
    cur = {s: np.mean(d[s]) if s in d else float("nan") for s in shifts}
    sp = g[(g.id == i) & (g.frame >= LO) & (g.frame <= HI)].speed
    print(f"id {i:3d} {cn:10s} pairs@0 {n0:3d} speed {sp.median():5.1f} px/f | best {max(cur, key=lambda s: cur[s]):+d} | "
          + " ".join(f"{s:+d}:{cur[s]:.3f}" for s in shifts))
