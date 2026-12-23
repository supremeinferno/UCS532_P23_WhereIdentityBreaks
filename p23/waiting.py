"""
p23/waiting.py - our tracker: OC-SORT plus a waiting list that gives a returning road user the old ID back.

The host is the official OC-SORT code (pubcode/), used as published, with its option for low-score boxes on.
Ours is what happens after every host update:
  1. show at once   the host stays silent for min_hits frames each time a known track comes back.
                    A track that was confirmed once is shown again as soon as it is matched.
  2. waiting list   an ID that is no longer matched waits for up to 10 seconds, with its last place,
                    speed, size and look.
  3. re-match       a newly confirmed track is compared with everyone who waits. A small rule (logistic
                    regression on place, size, time and look) gives the chance that both are the same road
                    user. Above 50% the new track takes the waiting ID; otherwise it gets a new one.

It works frame by frame (online): no future frame and no ground truth is read. The rule is learned from
other videos (tools/waiting_test.py).
"""
import numpy as np

SMALL, VEHICLE = 0, 1
GROUP = {0: SMALL, 1: SMALL, 3: SMALL, 2: VEHICLE, 5: VEHICLE, 7: VEHICLE}     # COCO: person, bicycle, motorcycle; car, bus, truck
WAIT, FAR, RESIZED = 10.0, 6.0, 4.0        # not compared at all beyond: seconds, distance in box sizes, size ratio
FEATURES = ("log_dist", "dist", "log_gap", "gap", "size", "size_max", "look", "colour")


class Known:
    """What we remember about one track."""

    def __init__(self, track):
        self.id, self.track, self.votes, self.seen = None, track, np.zeros(2), []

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


class WaitingListTracker:
    def __init__(self, fps, life=90, det_thresh=0.5, low_boxes=True, rule=None, looks=None, at_once=True, min_hits=3,
                 log=None):
        """rule: {"small": ..., "vehicle": ...} (None: no re-match). looks: p23.look.Looks of this video.
        log: a list that receives every compared pair (used to learn the rule)."""
        from pubcode.ocsort import ocsort as O
        self.host = O.OCSort(det_thresh=det_thresh, max_age=life, min_hits=min_hits, iou_threshold=0.3,
                             delta_t=3, inertia=0.2, use_byte=low_boxes)
        self.fps, self.rule, self.looks, self.at_once, self.min_hits, self.log = fps, rule, looks, at_once, min_hits, log
        self.known, self.n, self.links = {}, 0, []

    def update(self, frame, dets, size):
        """dets: rows of x1, y1, x2, y2, score, COCO class. Returns rows of frame, id, x, y, w, h, 1."""
        dets = np.asarray(dets, float).reshape(-1, 6)
        self.host.update(dets[:, :5].copy(), size, size)
        group = {tuple(d[:4]): (GROUP.get(int(d[5]), VEHICLE), d[4]) for d in dets}
        start = self.host.frame_count <= self.min_hits
        fresh, rows = [], []
        for t in self.host.trackers:
            seen = t.last_observation.sum() >= 0
            if t.time_since_update or not (seen or start):
                continue
            box = t.last_observation[:4] if seen else t.get_state()[0]
            k = getattr(t, "known", None)
            if k is None:
                k = t.known = Known(t)
            k.add(frame, box.copy(), *group.get(tuple(box), (k.group, 0.0)))
            streak = start or t.hit_streak >= self.min_hits
            if k.id is None and streak:
                fresh.append(k)
            elif k.id is not None and (streak or self.at_once):
                rows.append((k, box))
        if fresh:
            self._name(fresh, frame)
            rows += [(k, k.seen[-1][1]) for k in fresh]
        for i in [i for i, k in self.known.items()
                  if frame - k.seen[-1][0] > WAIT * self.fps and not any(k.track is t for t in self.host.trackers)]:
            del self.known[i]
        return [[frame, k.id, b[0], b[1], b[2] - b[0], b[3] - b[1], 1.0] for k, b in rows]

    def _look(self, old, new):
        """Likeness of the looks (features, colours) of two tracks: the mean over all pairs of their boxes."""
        if self.looks is None:
            return None, None
        a = self.looks(new.best(), new.group)
        b = self.looks(old.best(int(2 * self.fps)), new.group)
        return (None, None) if a is None or b is None else tuple(float((p @ q.T).mean()) for p, q in zip(a, b))

    def _name(self, fresh, frame):
        """Give every newly confirmed track the ID of a waiting one that fits, or a new ID."""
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
        taken, used = {}, set()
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
                self.host.trackers[:] = [t for t in self.host.trackers if t is not old.track]   # the old track must not come back
            self.known[new.id] = new


def run(dets, f0, f1, fps, size, **kw):
    """Track frames f0..f1. dets: {frame: rows of x1, y1, x2, y2, score, class}. Returns (rows, tracker)."""
    t = WaitingListTracker(fps, **kw)
    rows = []
    for f in range(f0, f1 + 1):
        rows += t.update(f, dets.get(f, np.empty((0, 6))), size)
    return np.array(rows, float).reshape(-1, 7), t
