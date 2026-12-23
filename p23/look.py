"""
p23/look.py - how a road user looks: features of the detector we already use, and colours.

The features are those of layer 6 of YOLO11-X (Ultralytics, 2024), averaged over four strips from top to
bottom. They are computed only when an ID has vanished or a new one has appeared, not for every box.
"""
import numpy as np

SHAPE = {0: (128, 256), 1: (192, 192)}          # width, height of the cut-out: small road users / vehicles
WEIGHTS = "data/weights_coco/yolo11x.pt"
LAYER = 6


def cut(image, box, group):
    """Cut a box out of an image (BGR), at the fixed size of its group. None if nothing is left of it."""
    import cv2
    h, w = image.shape[:2]
    x1, y1, x2, y2 = np.round(box).astype(int)
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return cv2.resize(image[y1:y2, x1:x2], SHAPE[group], interpolation=cv2.INTER_AREA)


def colour(c):
    """Colours in four strips from top to bottom (hue-saturation and brightness histograms), length 1."""
    import cv2
    h = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    w = h.shape[1]
    out = []
    for a in np.array_split(h[:, w // 6: w - w // 6], 4, axis=0):
        x = np.r_[cv2.calcHist([a], [0, 1], None, [12, 4], [0, 180, 0, 256]).ravel(),
                  2 * cv2.calcHist([a], [2], None, [8], [0, 256]).ravel()]
        out.append(np.sqrt(x / x.sum()))
    return np.concatenate(out) / 2


class DetectorFeatures:
    def __init__(self, weights=WEIGHTS, device=None):
        import torch
        from ultralytics import YOLO
        self.torch = torch
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        self.layers = YOLO(weights).model.model[:LAYER + 1].to(self.device).eval().float()

    def __call__(self, cuts):
        """Cut-outs of one size -> one row of length 1 per cut-out."""
        torch = self.torch
        x = torch.from_numpy(np.stack(cuts)[:, :, :, ::-1].copy()).to(self.device).permute(0, 3, 1, 2).float() / 255
        with torch.no_grad():
            for m in self.layers:
                x = m(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x.cpu(), (4, 1)).flatten(1).numpy()
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


class Looks:
    """Look of single boxes of one video, computed when asked for and then remembered. image(frame) -> BGR picture."""

    def __init__(self, image, features):
        self.image, self.features, self.done = image, features, {}

    def __call__(self, boxes, group):
        """boxes: [(frame, box)]. Returns (features, colours) of the boxes that can be cut out, or None."""
        keys = [(f, *np.round(b).astype(int).tolist(), group) for f, b in boxes]
        new, last = {}, (None, None)
        for k in sorted(set(keys) - set(self.done)):
            if last[0] != k[0]:
                last = (k[0], self.image(k[0]))
            new[k] = cut(last[1], k[1:5], group)
        for k in [k for k, c in new.items() if c is None]:
            self.done[k] = None; del new[k]
        if new:
            for (k, c), f in zip(new.items(), self.features(list(new.values()))):
                self.done[k] = (f, colour(c))
        r = [self.done[k] for k in keys if self.done[k] is not None]
        return (np.stack([a for a, _ in r]), np.stack([b for _, b in r])) if r else None
