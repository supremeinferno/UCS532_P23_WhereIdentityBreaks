"""Synthetic scene with a known answer, used only by the smoke test (tests/)."""
import math
import numpy as np
import pandas as pd
from .core import Sequence, GT_COLS, to_xyxy


def synthetic_sequence(n_obj=24, n_frames=400, seed=0, name="SYNTH-01"):
    """Boxes crossing an intersection at different depths, so they occlude each other."""
    rng = np.random.default_rng(seed)
    W, H = 1920, 1080
    rows = []
    for i in range(1, n_obj + 1):
        cls = int(rng.choice([1, 2, 3, 4, 5], p=[.2, .35, .15, .2, .1]))
        w, h = {1: (40, 100), 2: (60, 90), 3: (110, 120), 4: (150, 110), 5: (300, 220)}[cls]
        y = rng.uniform(250, H - h - 20)
        v = rng.uniform(2.5, 7) * rng.choice([-1, 1]) * (0.6 if cls == 5 else 1)
        t0 = int(rng.integers(1, n_frames // 2))
        x0 = -w if v > 0 else W
        for f in range(t0, n_frames + 1):
            x = x0 + v * (f - t0) + 6 * math.sin(f / 9.0 + i)
            if x + w < 0 or x > W:
                if f > t0 + 5:
                    break
                continue
            rows.append([f, i, x, y + 3 * math.sin(f / 7.0 + i), w, h, 1, cls, 1.0])
    g = pd.DataFrame(rows, columns=GT_COLS)
    names = {1: "pedestrian", 2: "two-wheeler", 3: "three-wheeler", 4: "car", 5: "bus/truck"}
    return Sequence(name, g, g.copy(), n_frames, 30.0, W, H, None, "{:06d}.jpg", names, False)


def synthetic_detections(seq, seed=0, miss=0.03):
    """A stand-in detector: jittered boxes whose score falls as the object is hidden."""
    rng = np.random.default_rng(seed)
    out = {}
    for f, d in seq.gt.groupby("frame"):
        keep = (d.occ.values < 0.85) & (rng.random(len(d)) > miss)
        b = to_xyxy(d[["x", "y", "w", "h"]].values)[keep] + rng.normal(0, 2.0, (keep.sum(), 4))
        s = np.clip(0.9 - 0.9 * d.occ.values[keep] + rng.normal(0, 0.05, keep.sum()), 0.11, 0.99)
        out[int(f)] = np.c_[b, s]
    return out
