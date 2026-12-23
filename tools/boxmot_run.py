"""
tools/boxmot_run.py - run BoxMOT trackers on boxes that tools/boxmot_job.py prepared (docs/v2_boxmot_pin.md).

    <BoxMOT environment>/bin/python -I tools/boxmot_run.py JOB_FOLDER

It runs in BoxMOT's own environment (docs/v2_boxmot_lock.txt) and imports nothing from this project.
JOB_FOLDER holds job.json and inputs/<input>.npy (rows: frame, x1, y1, x2, y2, score). job.json says:

  clip, n_frames, width, height, threads
  frames   null, or {"zip": file or null, "names": one per frame, "sha256": expected hash}; without a zip, names are paths
  inputs   {input: sha256 of its .npy file}
  reid     null, or {"path": file, "sha256": expected hash}
  runs     [{"name", "input", "tracker", "life", "options"}], life in frames

All trackers go through the frames together, once and in order. They share one ReID model, and the boxes of a
frame go through it once per input. Written: tracks/<name>.txt (frame, id, x, y, w, h, score; IDs from 1) and, last
of all, done.json with the settings, versions and file hashes, and how far each tracker's camera-motion step believed
the camera moved. The network is blocked, so nothing is downloaded.
"""
import os, sys, io, json, time, socket, hashlib, logging, zipfile
from importlib.metadata import version

BOXMOT = "26.0.0"
LIFETIME = {"ocsort": ("max_age",), "deepocsort": ("max_age",), "strongsort": ("max_age",), "hybridsort": ("max_age",),
            "boosttrack": ("max_age",), "bytetrack": ("max_lost_frames", "max_age")}      # the note, Section 4
# BoxMOT's own profile of this ReID model. It finds the profile by the file's name, so it is spelled out here.
REID = dict(device="cpu", precision="fp32", preprocessing="resize", image_size=(256, 128), allow_download=False)


def stop(msg):
    sys.exit(f"boxmot_run: {msg}")


def _blocked(*a, **k):
    raise RuntimeError("the network is blocked during a run")


os.environ.update(HF_HUB_OFFLINE="1", NO_ALBUMENTATIONS_UPDATE="1")
socket.socket.connect = socket.socket.connect_ex = socket.create_connection = _blocked
sys.modules["gdown"] = None                     # BoxMOT's Google Drive downloader
logging.disable(logging.WARNING)                # one line per tracker, and one per frame without camera motion

import numpy as np                              # noqa: E402
import cv2                                      # noqa: E402
import torch                                    # noqa: E402
from boxmot.reid.factory import create_reid_encoder                       # noqa: E402
from boxmot.reid.specs import ReIDConfig                                  # noqa: E402
from boxmot.trackers import create_tracker                                # noqa: E402
from boxmot.trackers.common.registry import get_tracker_definition        # noqa: E402


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


class OncePerFrame:
    """One ReID model for all trackers: the boxes of a frame are encoded once per input. start() forgets the last
    result before each frame. BoxMOT calls every frame "tracker:frame", so a memory that relied on its label and
    on the boxes would hand a parked vehicle the features of an earlier frame."""

    def __init__(self, encoder):
        self.encoder, self.boxes, self.value, self.calls = encoder, None, None, 0

    @property
    def embedding_dim(self):
        return self.encoder.embedding_dim

    @property
    def requirements(self):
        return self.encoder.requirements

    def start(self):
        self.boxes = self.value = None

    def encode(self, frames, detections):
        boxes = b"".join(d.geometry.values.numpy().tobytes() for d in detections)
        if self.value is None or boxes != self.boxes:
            self.boxes, self.value, self.calls = boxes, self.encoder.encode(frames, detections), self.calls + 1
        return [v.clone() for v in self.value]


def load_reid(spec):
    """The model file is opened with torch.load(weights_only=False), which runs code hidden in it: check it first."""
    got = sha(open(spec["path"], "rb").read())
    if got != spec["sha256"]:
        stop(f"{spec['path']} has sha256 {got}, not the pinned {spec['sha256']}: not opened")
    enc = create_reid_encoder(ReIDConfig(model=os.path.abspath(spec["path"]), **REID))
    s = enc.spec
    if (s.artifact_sha256, s.device, s.precision, s.preprocessing, s.option_values().get("image_size")) != \
            (spec["sha256"], REID["device"], REID["precision"], REID["preprocessing"], REID["image_size"]):
        stop(f"the ReID model was set up differently: {s}")
    return OncePerFrame(enc)


def build(run, reid):
    """A tracker at BoxMOT's shipped settings, except the lifetime and the options the job names."""
    name = run["tracker"]
    want = dict(run["options"]) | {k: int(run["life"]) for k in LIFETIME[name]}
    accepts = get_tracker_definition(name).capabilities.accepts_embeddings
    t = create_tracker(name, **want, **({"reid": reid} if accepts and reid is not None else {}))
    got, shipped = t.config.to_dict(), type(t.config)().to_dict()
    odd = sorted(k for k in got if got[k] != want.get(k, shipped[k]))
    if odd or set(want) - set(got):
        stop(f"{run['name']}: settings differ from the shipped ones without being named in the job: {odd}")
    if t.requirements.embeddings and reid is None:
        stop(f"{run['name']} needs a ReID model and the job names none")
    return t, {"settings": got, "changed": {k: got[k] for k in got if got[k] != shipped[k]}}


def watch_camera(t, width, height):
    """Note, frame by frame, how far the tracker's camera-motion step believes the picture moved (pixels, at the corner
    that moves most). Our cameras are fixed, so any motion is false. Nothing is changed."""
    cmc = getattr(t, "cmc", None)
    if cmc is None:
        return None
    corners = np.array([[0, 0, 1], [width, 0, 1], [0, height, 1], [width, height, 1]], float).T
    seen, apply = [], cmc.apply

    def watched(*a, **k):
        w = apply(*a, **k)
        p = np.vstack([np.asarray(w, float)[:2], [0, 0, 1] if len(w) == 2 else w[2]]) @ corners
        seen.append(float(np.hypot(*(p[:2] / p[2] - corners[:2])).max()))
        return w

    cmc.apply = watched
    return seen


def load_boxes(path, want, n_frames):
    """One input -> ({frame: float32 rows x1, y1, x2, y2, score, class 0}, number of zero-size boxes left out)."""
    raw = open(path, "rb").read()
    if sha(raw) != want:
        stop(f"{path} is not the file the job describes")
    a = np.load(io.BytesIO(raw), allow_pickle=False)
    if len(a) and not (1 <= a[:, 0].min() and a[:, 0].max() <= n_frames):
        stop(f"{path} has boxes outside frames 1-{n_frames}")
    b = np.c_[a[:, 1:6], np.zeros(len(a))].astype(np.float32)
    ok = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])          # BoxMOT stops the whole run on a zero-size box
    f = a[ok, 0].astype(int)
    b = b[ok]
    order = np.argsort(f, kind="stable")
    f, b = f[order], b[order]
    at = np.flatnonzero(np.diff(f)) + 1
    return {int(k[0]): v for k, v in zip(np.split(f, at), np.split(b, at)) if len(k)}, int((~ok).sum())


class Frames:
    def __init__(self, spec, n_frames, width, height):
        self.names, self.size = spec["names"], (height, width, 3)
        self.zip = zipfile.ZipFile(spec["zip"]) if spec["zip"] else None
        if len(self.names) != n_frames:
            stop(f"{len(self.names)} frames for {n_frames} in the job")
        h = hashlib.sha256()                                # the same rule as frames_hash in tools/detstudy_own.py
        for i in range(n_frames):
            h.update(sha(self.raw(i)).encode())
        self.sha256 = h.hexdigest()
        if self.sha256 != spec["sha256"]:
            stop("the frames are not the ones the job describes")

    def raw(self, i):
        return self.zip.read(self.names[i]) if self.zip else open(self.names[i], "rb").read()

    def __call__(self, f):
        img = cv2.imdecode(np.frombuffer(self.raw(f - 1), np.uint8), cv2.IMREAD_COLOR)       # 8-bit BGR
        if img is None or img.shape != self.size:
            stop(f"frame {f} is {'unreadable' if img is None else img.shape}, not {self.size}")
        return img


def main(folder):
    if version("boxmot") != BOXMOT:
        stop(f"BoxMOT {version('boxmot')} is installed, not the pinned {BOXMOT}")
    raw = open(os.path.join(folder, "job.json"), "rb").read()
    job, t0 = json.loads(raw), time.time()
    done = os.path.join(folder, "done.json")
    if os.path.exists(done):
        stop(f"{done} exists: this job has run")
    torch.set_num_threads(int(job["threads"])); cv2.setNumThreads(1)
    n = int(job["n_frames"])
    reid = load_reid(job["reid"]) if job["reid"] else None
    boxes, dropped = {}, {}
    for name, want in job["inputs"].items():
        boxes[name], dropped[name] = load_boxes(os.path.join(folder, "inputs", f"{name}.npy"), want, n)
    names = [r["name"] for r in job["runs"]]
    if len(set(names)) != len(names) or any(os.path.basename(x) != x for x in names):
        stop("run names must be different and hold no slash")
    made = {r["name"]: build(r, reid) for r in job["runs"]}
    camera = {x: watch_camera(t, job["width"], job["height"]) for x, (t, _) in made.items()}
    frames = Frames(job["frames"], n, job["width"], job["height"]) if job["frames"] else None
    if frames is None and any(t.requirements.frame for t, _ in made.values()):
        stop("a tracker needs the video frames and the job has none")
    rows, none = {x: [] for x in names}, np.empty((0, 6), np.float32)
    for f in range(1, n + 1):
        img = frames(f) if frames else None
        for inp in boxes:
            if reid is not None:
                reid.start()
            for r in job["runs"]:
                if r["input"] == inp:
                    for x1, y1, x2, y2, i, s, _, _ in made[r["name"]][0].update(boxes[inp].get(f, none), img):
                        rows[r["name"]].append((f, int(i) + 1, x1, y1, x2 - x1, y2 - y1, s))      # BoxMOT counts from 0
    os.makedirs(os.path.join(folder, "tracks"), exist_ok=True)
    out = {}
    for x in names:
        p = os.path.join(folder, "tracks", f"{x}.txt")
        np.savetxt(p, np.array(rows[x], float).reshape(-1, 7), fmt="%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f")
        c = camera[x] and {"median": round(float(np.median(camera[x])), 2), "p95": round(float(np.percentile(camera[x], 95)), 2),
                           "max": round(max(camera[x]), 2)}
        out[x] = made[x][1] | {"rows": len(rows[x]), "sha256": sha(open(p, "rb").read()), "camera_shift_px": c or None}
    info = dict(clip=job["clip"], job_sha256=sha(raw), seconds=round(time.time() - t0, 1), runs=out,
                zero_size_boxes_left_out=dropped, frames_sha256=frames.sha256 if frames else None,
                reid_sha256=job["reid"]["sha256"] if reid else None, reid_batches=reid.calls if reid else 0,
                versions={"python": sys.version.split()[0]} | {p: version(p) for p in (
                    "boxmot", "torch", "torchvision", "numpy", "scipy", "opencv-python", "pandas")})
    with open(done + ".part", "w") as fh:
        json.dump(info, fh, indent=1)
    os.replace(done + ".part", done)
    print(f"{job['clip']}: {n} frames, {len(names)} runs, {info['seconds']:.0f} s")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        stop("usage: boxmot_run.py JOB_FOLDER")
    main(sys.argv[1])
