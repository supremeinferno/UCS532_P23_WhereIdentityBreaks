"""
p23/waiting.py - our tracker: a waiting list that gives a returning road user the old ID back.

WaitingList works on top of any tracker. It reads that tracker's boxes and IDs frame by frame:
  1. waiting list   an ID that is no longer shown waits for up to 10 seconds, with its last place, speed,
                    size and look.
  2. re-match       a new ID is compared with everyone who waits. A small rule (logistic regression on place,
                    size, time and look) gives the chance that both are the same road user. Above 50% the new
                    one takes the waiting ID; otherwise it keeps a new one.

WaitingListTracker puts it on the official OC-SORT code (pubcode/), used as published with its option for
low-score boxes on, and adds one more thing: the host stays silent for min_hits frames each time a known track
comes back; here a track that was confirmed once is shown again as soon as it is matched.

Both work online: no future frame and no ground truth is read. The rule is learned from other videos
(tools/waiting_test.py).
"""
import numpy as np

SMALL, VEHICLE = 0, 1
GROUP = {0: SMALL, 1: SMALL, 3: SMALL, 2: VEHICLE, 5: VEHICLE, 7: VEHICLE}     # COCO: person, bicycle, motorcycle; car, bus, truck
WAIT, FAR, RESIZED = 10.0, 6.0, 4.0        # not compared at all beyond: seconds, distance in box sizes, size ratio
FEATURES = ("log_dist", "dist", "log_gap", "gap", "size", "size_max", "look", "colour")


class Known:
    """What we remember about one track."""

    def __init__(self):
        self.id, self.votes, self.seen = None, np.zeros(2), []

    def add(self, frame, box, group, score):
        self.seen.append((frame, box, score)); self.votes[group] += score
        if len(self.seen) > 90:
            del self.seen[:30]

    @property
    def group(self):
        return int(np.argmax(self.votes))

    def motion(self, fps):
        """Speed (pixels per frame) and usual size over the last second."""
        f1 = self.seen[-1][0]
        r = [(f, b) for f, b, _ in self.seen if f1 - f <= fps]
        b = np.array([x[1] for x in r]); f = np.array([x[0] for x in r], float)
        size = np.median(b[:, 2:] - b[:, :2], axis=0)
        if len(r) < 4:
            return np.zeros(2), size
        c = (b[:, :2] + b[:, 2:]) / 2
        t = f - f.mean()
        return (t[:, None] * (c - c.mean(0))).sum(0) / (t ** 2).sum(), size

    def best(self, last=None, n=5):
        """Up to n good boxes (highest detector scores), spread over the time."""
        s = self.seen if last is None else self.seen[-last:]
        s = sorted(sorted(s, key=lambda x: -x[2])[:2 * n], key=lambda x: x[0])
        i = np.unique(np.linspace(0, len(s) - 1, min(n, len(s))).round().astype(int))
        return [s[j][:2] for j in i]


def compare(old, new, fps):
    """Place, size and time of a new track against a waiting one. None if they are too far apart."""
    last, b, _ = old.seen[-1]
    first, box, _ = new.seen[0]
    gap = first - last
    if gap > WAIT * fps:
        return None
    v, size = old.motion(fps)
    d = np.inf
    for a in (0.0, 0.5, 1.0):                             # top, middle, bottom: the lower half is often hidden
        p = np.array([(b[0] + b[2]) / 2, b[1] + a * (b[3] - b[1])])
        q = np.array([(box[0] + box[2]) / 2, box[1] + a * (box[3] - box[1])])
        s = v * gap                                       # anywhere between "stood still" and "kept its speed"
        t = np.clip(np.dot(q - p, s) / max(np.dot(s, s), 1e-9), 0, 1)
        d = min(d, float(np.linalg.norm(q - p - t * s)))
    d /= max(size.max(), 1)
    r = np.abs(np.log(np.maximum(box[2:] - box[:2], 1) / np.maximum(size, 1)))
    if d > FAR or r.max() > np.log(RESIZED):
        return None
    g = gap / fps
    return [np.log(d + 0.1), d, np.log(g + 0.1), g, r.min(), r.max()]


def chance(x, rule):
    """Chance that two tracks are the same road user. rule: names, mean, sd, weights, bias, default."""
    x = np.array([rule["default"][i] if v is None else v for i, v in enumerate(x)], float)
    z = float(np.dot((x - rule["mean"]) / rule["sd"], rule["weights"]) + rule["bias"])
    return 1 / (1 + np.exp(-z))


class WaitingList:
    def __init__(self, fps, rule=None, looks=None, log=None):
        """rule: {"small": ..., "vehicle": ...} (None: nobody is re-matched). looks: p23.look.Looks of this video.
        log: a list that receives every compared pair (used to learn the rule)."""
        self.fps, self.rule, self.looks, self.log = fps, rule, looks, log
        self.now, self.known, self.n, self.links = {}, {}, 0, []      # now: the tracker's ID -> Known; known: our ID -> Known

    def update(self, frame, boxes, before=None):
        """boxes: [(the tracker's ID, box, group, score)] of this frame. before: {ID: [(frame, box, group, score)]}, what
        the tracker saw of a new track before it first showed it. Returns our IDs, and the tracker's IDs that are void:
        their road user has a new track now, so the tracker should forget them."""
        fresh = []
        for t, box, group, score in boxes:
            k = self.now.get(t)
            if k is None:
                k = self.now[t] = Known()
                for old in (before or {}).get(t, ()):
                    k.add(*old)
                fresh.append(k)
            k.add(frame, np.array(box, float), group, score)
        void = self._name(fresh, frame) if fresh else []
        ids = [self.now[t].id for t, *_ in boxes]
        gone = {i for i, k in self.known.items() if frame - k.seen[-1][0] > WAIT * self.fps}
        for i in gone:
            del self.known[i]
        self.now = {t: k for t, k in self.now.items() if k.id not in gone}
        return ids, void

    def _look(self, old, new):
        """Likeness of the looks (features, colours) of two tracks: the mean over all pairs of their boxes."""
        if self.looks is None:
            return None, None
        a = self.looks(new.best(), new.group)
        b = self.looks(old.best(int(2 * self.fps)), new.group)
        return (None, None) if a is None or b is None else tuple(float((p @ q.T).mean()) for p, q in zip(a, b))

    def _name(self, fresh, frame):
        """Give every new track the ID of a waiting one that fits, or a new ID."""
        found = []
        for i, new in enumerate(fresh):
            for old in self.known.values() if self.rule or self.log is not None else ():
                if old.group != new.group or old.seen[-1][0] >= new.seen[0][0] - 1:
                    continue                              # still seen when the new track began: someone else
                x = compare(old, new, self.fps)
                if x is None:
                    continue
                x += self._look(old, new)
                if self.log is not None:
                    self.log.append(dict(zip(FEATURES, x), group=new.group, new=self.n + 1 + i, old=old.id, frame=frame,
                                         first=new.seen[0][0], last=old.seen[-1][0]))
                if self.rule:
                    p = chance(x, self.rule["vehicle" if new.group else "small"])
                    if p > 0.5:
                        found.append((p, i, old))
        taken, used, void = {}, set(), []
        for p, i, old in sorted(found, key=lambda z: -z[0]):
            if i not in taken and old.id not in used:
                taken[i] = old; used.add(old.id)
        for i, new in enumerate(fresh):
            self.n += 1
            new.id = self.n
            if i in taken:
                old = taken[i]
                new.id = old.id; new.votes += old.votes
                self.links.append((frame, old.id, old.seen[-1][0], new.seen[0][0]))
                void += [t for t, k in self.now.items() if k is old]
            self.known[new.id] = new
        for t in void:                                    # if the tracker shows it again, it is someone new
            del self.now[t]
        return void


class WaitingListTracker:
    def __init__(self, fps, life=90, det_thresh=0.5, low_boxes=True, at_once=True, min_hits=3, **kw):
        """life, det_thresh, min_hits: OC-SORT's own settings. kw: rule, looks and log of the waiting list."""
        from pubcode.ocsort import ocsort as O
        self.host = O.OCSort(det_thresh=det_thresh, max_age=life, min_hits=min_hits, iou_threshold=0.3,
                             delta_t=3, inertia=0.2, use_byte=low_boxes)
        self.list, self.at_once, self.min_hits, self.before, self.shown = WaitingList(fps, **kw), at_once, min_hits, {}, set()

    @property
    def links(self):
        return self.list.links

    def update(self, frame, dets, size):
        """dets: rows of x1, y1, x2, y2, score, COCO class. Returns rows of frame, id, x, y, w, h, 1."""
        dets = np.asarray(dets, float).reshape(-1, 6)
        self.host.update(dets[:, :5].copy(), size, size)
        group = {tuple(d[:4]): (GROUP.get(int(d[5]), VEHICLE), d[4]) for d in dets}
        start = self.host.frame_count <= self.min_hits
        boxes, show = [], []
        for t in self.host.trackers:
            seen = t.last_observation.sum() >= 0
            if t.time_since_update or not (seen or start):
                continue
            box = t.last_observation[:4] if seen else t.get_state()[0]
            streak = start or t.hit_streak >= self.min_hits
            row = (box.copy(), *group.get(tuple(box), (SMALL, 0.0)))
            if t.id in self.shown or streak:
                self.shown.add(t.id)
                boxes.append((t.id, *row)); show.append(streak or self.at_once)
            else:
                self.before.setdefault(t.id, []).append((frame, *row))
        ids, void = self.list.update(frame, boxes, self.before)
        if void:                                          # the old track must not come back
            self.host.trackers[:] = [t for t in self.host.trackers if t.id not in void]
        alive = {t.id for t in self.host.trackers}
        self.shown &= alive
        self.before = {i: b for i, b in self.before.items() if i in alive - self.shown}
        return [[frame, i, b[0], b[1], b[2] - b[0], b[3] - b[1], 1.0] for i, (_, b, _, _), s in zip(ids, boxes, show) if s]


def run(dets, f0, f1, fps, size, **kw):
    """Track frames f0..f1. dets: {frame: rows of x1, y1, x2, y2, score, class}. Returns (rows, tracker)."""
    t = WaitingListTracker(fps, **kw)
    rows = []
    for f in range(f0, f1 + 1):
        rows += t.update(f, dets.get(f, np.empty((0, 6))), size)
    return np.array(rows, float).reshape(-1, 7), t


def on_top(tracks, dets, fps, **kw):
    """The waiting list on the finished output of any tracker, read in time order. tracks: rows of frame, id, x, y, w, h,
    score. A track's kind (small road user or vehicle) and score come from the box it overlaps most. Returns (rows, list)."""
    from p23.core import iou_matrix
    w, out = WaitingList(fps, **kw), np.array(tracks, float)
    for f in np.unique(out[:, 0]):
        i = np.flatnonzero(out[:, 0] == f)
        b = np.c_[out[i, 2:4], out[i, 2:4] + out[i, 4:6]]
        d = dets.get(int(f), np.empty((0, 6)))
        best = iou_matrix(b, d[:, :4]).argmax(1) if len(d) else None
        out[i, 1] = w.update(int(f), [(int(out[r, 1]), b[k], *((GROUP.get(int(d[best[k], 5]), VEHICLE), d[best[k], 4]) if len(d) else (SMALL, 0.0)))
                                      for k, r in enumerate(i)])[0]
    return out, w
