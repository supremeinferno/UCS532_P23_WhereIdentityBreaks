"""
p23/ridealong.py - v2 prototype: a lost track rides along with the object that hides it.

The trackers are the official SORT and OC-SORT code (pubcode/), used as published.
Ride-along adds one step after each tracker update. A track that has just been lost
is attached to a larger, nearer track that covers it. While the track stays hidden,
its Kalman state is moved with that occluder. The occluder is found from the
tracker's own boxes only: no ground truth (occlusion, occluder, class) is read.

The settings are fixed in docs/v2_ridealong_preregistration.md:
  attach   occluder matched in this frame (and before), bottom edge lower,
           area >= 2.0 x, covering >= 30% of the lost track's predicted box,
           tried only while the track has been lost for 1-3 frames
  modes    ride    offset d follows the relative velocity u; when the centre reaches the
                   occluder's edge on its way out, it waits at that edge (moving with the occluder)
           locked  fixed offset (u = 0), no edge rule: the idea of Huang & Essa (CVPR 2005)
           free    like ride, without the edge rule
  end      the track is matched again, its occluder is deleted, or the tracker deletes it

Kalman state of both hosts: x = [cx, cy, s, r, vcx, vcy, vs], s = area, r = w / h.
In OC-SORT, re-matching a hidden track restores the state saved when it was lost
(its 'ORU' re-update), so the edits made here only change which detection the track
can match. OC-SORT's last-observation round (OCR) is left as published.
"""
import numpy as np

MODES = ("ride", "locked", "free")
SETTINGS = dict(min_cover=0.3, min_area_ratio=2.0, window=3)      # pre-registered


def state_box(x):
    """Kalman state -> [x1, y1, x2, y2], or None if the box has no positive size."""
    s, r = float(x[2, 0]), float(x[3, 0])
    if not (s > 0 and r > 0):
        return None
    w = np.sqrt(s * r); h = s / w
    cx, cy = float(x[0, 0]), float(x[1, 0])
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


class RideAlong:
    """Runs after every tracker update: ends, makes and applies attachments."""

    def __init__(self, mode="ride", min_cover=0.3, min_area_ratio=2.0, window=3):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode, self.min_cover, self.ratio, self.window = mode, min_cover, min_area_ratio, window
        self.att = {}       # hidden track id -> dict(occ=occluder id, d=offset, u=relative velocity)
        self.log = []       # one row per attachment, completed when it ends

    def _end(self, hid, frame, why):
        a = self.att.pop(hid)
        self.log[a["row"]].update(end=frame, why=why)

    def step(self, trackers, frame):
        alive = {t.id: t for t in trackers}
        # 1. end attachments
        for hid in list(self.att):
            h = alive.get(hid)
            if h is None:
                self._end(hid, frame, "track deleted")
            elif h.time_since_update == 0:
                self._end(hid, frame, "matched again")
            elif self.att[hid]["occ"] not in alive:
                self._end(hid, frame, "occluder deleted")

        # 2. new attachments
        occl = [(t, state_box(t.kf.x)) for t in trackers if t.time_since_update == 0 and t.hits >= 1]
        occl = [(t, b) for t, b in occl if b is not None]
        if occl:
            ob = np.array([b for _, b in occl])
            oarea = (ob[:, 2] - ob[:, 0]) * (ob[:, 3] - ob[:, 1])
            for h in trackers:
                if h.id in self.att or not (1 <= h.time_since_update <= self.window):
                    continue
                hb = state_box(h.kf.x)
                if hb is None:
                    continue
                ah = (hb[2] - hb[0]) * (hb[3] - hb[1])
                iw = np.minimum(ob[:, 2], hb[2]) - np.maximum(ob[:, 0], hb[0])
                ih = np.minimum(ob[:, 3], hb[3]) - np.maximum(ob[:, 1], hb[1])
                cover = np.clip(iw, 0, None) * np.clip(ih, 0, None) / ah
                ok = (ob[:, 3] > hb[3]) & (oarea >= self.ratio * ah) & (cover >= self.min_cover)
                if not ok.any():
                    continue
                k = int(np.flatnonzero(ok)[np.argmax(cover[ok])])
                o = occl[k][0]
                d = (h.kf.x[0:2, 0] - o.kf.x[0:2, 0]).astype(float)
                u = np.zeros(2) if self.mode == "locked" else (h.kf.x[4:6, 0] - o.kf.x[4:6, 0]).astype(float)
                self.att[h.id] = dict(occ=o.id, d=d, u=u, new=True, row=len(self.log))
                self.log.append(dict(frame=frame, track=h.id + 1, occluder=o.id + 1, lost_for=h.time_since_update,
                                     cover=round(float(cover[k]), 3), area_ratio=round(float(oarea[k] / ah), 2),
                                     end=None, why=None))

        # 3. move the attached tracks; an occluder that is itself attached is moved first
        def depth(hid, n=0):
            o = self.att[hid]["occ"]
            return depth(o, n + 1) if (o in self.att and n < 10) else n
        for hid in sorted(self.att, key=depth):
            a = self.att[hid]
            h, o = alive[hid], alive[a["occ"]]
            if not a.pop("new", False):
                a["d"] = a["d"] + a["u"]                 # one more frame of the object's own motion
            if self.mode == "ride":
                b = state_box(o.kf.x)
                if b is not None:
                    # Per axis: once the centre is at or past the occluder's edge AND still moving
                    # outwards, it stops at that edge and moves with the occluder: it waits where it
                    # must come out. A centre that is outside but moving inwards (an object that is
                    # just going behind) is left alone.
                    half = np.array([(b[2] - b[0]) / 2, (b[3] - b[1]) / 2])
                    stop = (np.abs(a["d"]) >= half) & (np.sign(a["u"]) == np.sign(a["d"])) & (a["u"] != 0)
                    a["d"][stop] = np.sign(a["d"][stop]) * half[stop]
                    a["u"][stop] = 0.0
            x, xo = h.kf.x, o.kf.x
            x[0, 0] = xo[0, 0] + a["d"][0]; x[1, 0] = xo[1, 0] + a["d"][1]
            x[4, 0] = xo[4, 0] + a["u"][0]; x[5, 0] = xo[5, 0] + a["u"][1]
            x[6, 0] = 0.0                                # box size frozen while hidden

    def close(self, frame):
        for hid in list(self.att):
            self._end(hid, frame, "end of video")
        return self.log


# ----------------------------------------------------------------------------
# the two hosts, exactly as core.run_sort / core.run_ocsort, plus the step
# ----------------------------------------------------------------------------
def run_sort_ra(dets, f0, f1, max_age, mode=None, min_hits=3, iou_threshold=0.3, high=0.5, **ra_kw):
    """Official SORT (+ ride-along if mode is given). Returns (tracks, attachment log)."""
    from pubcode import sort_official as S
    S.KalmanBoxTracker.count = 0
    trk = S.Sort(max_age=max_age, min_hits=min_hits, iou_threshold=iou_threshold)
    ra = RideAlong(mode, **{**SETTINGS, **ra_kw}) if mode else None
    rows = []
    for f in range(f0, f1 + 1):
        d = dets.get(f)
        d = d[d[:, 4] >= high] if d is not None and len(d) else np.empty((0, 5))
        for x1, y1, x2, y2, tid in trk.update(d):
            rows.append([f, int(tid), x1, y1, x2 - x1, y2 - y1, 1.0])
        if ra:
            ra.step(trk.trackers, f)
    return np.array(rows, float).reshape(-1, 7), (ra.close(f1) if ra else [])


def run_ocsort_ra(dets, f0, f1, max_age, mode=None, det_thresh=0.5, inertia=0.2, delta_t=3,
                  min_hits=3, iou_threshold=0.3, size=(1080, 1920), **ra_kw):
    """Official OC-SORT (+ ride-along if mode is given). Returns (tracks, attachment log)."""
    from pubcode.ocsort import ocsort as O
    O.KalmanBoxTracker.count = 0
    trk = O.OCSort(det_thresh=det_thresh, max_age=max_age, min_hits=min_hits,
                   iou_threshold=iou_threshold, delta_t=delta_t, inertia=inertia, use_byte=False)
    ra = RideAlong(mode, **{**SETTINGS, **ra_kw}) if mode else None
    rows = []
    for f in range(f0, f1 + 1):
        d = dets.get(f)
        d = d if d is not None and len(d) else np.empty((0, 5))
        for x1, y1, x2, y2, tid in trk.update(d.copy(), size, size):
            rows.append([f, int(tid), x1, y1, x2 - x1, y2 - y1, 1.0])
        if ra:
            ra.step(trk.trackers, f)
    return np.array(rows, float).reshape(-1, 7), (ra.close(f1) if ra else [])
