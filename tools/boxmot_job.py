"""
tools/boxmot_job.py - hand boxes to the BoxMOT trackers and read their tracks back (docs/v2_boxmot_pin.md).

BoxMOT needs other package versions than this project, so its trackers run in an environment of their own, in a
separate program (tools/boxmot_run.py). This file is our side of the hand-over. It holds the table of trackers and
settings, writes one job folder per clip, starts that program, and reads the tracks back only if every hash fits.

A job folder is named after its contents (boxes, frames, settings and the runner's code). The same job is therefore
reused, a changed one gets a new folder, and an interrupted one runs again.
"""
import os, json, hashlib, zipfile, subprocess
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUNNER = os.path.join(ROOT, "tools", "boxmot_run.py")
REID = {"path": os.path.join(ROOT, "data/weights_reid/osnet_x0_25_msmt17.pt"),
        "sha256": "6f57607fed9f502b9efed546108132ee715df5a5b6e6932c6269bacb47f59f99"}

# BoostTrack++ ships with a rule that deletes every box wider than 1.6 times its height. It is made for people and
# would delete one car in five, so it is switched off (the note, Section 3). BoxMOT accepts only a finite number.
WIDE, SHAPE_OFF = 1.6, 1e6
# Rows of the tables: BoxMOT's name of the tracker and the settings that differ from the shipped ones, besides the
# lifetime. `only`: the row exists at this lifetime alone (seconds).
TRACKERS = {
    "OC-SORT (BoxMOT)": dict(tracker="ocsort", options={}),
    "Deep OC-SORT": dict(tracker="deepocsort", options={}),
    "StrongSORT": dict(tracker="strongsort", options={}),
    "Hybrid-SORT": dict(tracker="hybridsort", options={}),
    "BoostTrack++": dict(tracker="boosttrack", options={"aspect_ratio_thresh": SHAPE_OFF}),
    "Deep OC-SORT (no ReID)": dict(tracker="deepocsort", options={"use_embeddings": False}, only=1.0),
    "Hybrid-SORT (no ReID)": dict(tracker="hybridsort", options={"use_embeddings": False}, only=1.0),
    "BoostTrack++ (no ReID)": dict(tracker="boosttrack", options={"aspect_ratio_thresh": SHAPE_OFF, "use_embeddings": False},
                                   only=1.0),
}
AS_SHIPPED = "BoostTrack++ (as shipped)"        # a check at 1 s: the BoostTrack++ row with the shape rule applied


class HandoverError(RuntimeError):
    """The BoxMOT side did not run, or its files are not the ones this job asked for."""


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def rows_at(life_s):
    """The tracker rows that exist at a lifetime of life_s seconds, without the derived AS_SHIPPED row."""
    return {k: v for k, v in TRACKERS.items() if v.get("only") in (None, life_s)}


def as_shipped(trk):
    """What BoostTrack++ would output with its shape rule on. The rule only filters the output, never the tracks."""
    return trk[trk[:, 4] <= WIDE * np.maximum(trk[:, 5], 1e-6)]


def zip_frames(path, n_frames):
    """The job's `frames` entry for a kit's frames.zip, hashed by the rule of tools/detstudy_own.py (frames_hash)."""
    names = [f"{f:06d}.jpg" for f in range(1, n_frames + 1)]
    h = hashlib.sha256()
    with zipfile.ZipFile(path) as z:
        miss = sorted(set(names) - set(z.namelist()))
        if miss:
            raise HandoverError(f"{path} lacks {len(miss)} of {n_frames} frames, first {miss[0]}")
        for x in names:
            h.update(_sha(z.read(x)).encode())
    return {"zip": os.path.abspath(path), "names": names, "sha256": h.hexdigest()}


def _pack(dets):
    """{frame: rows x1, y1, x2, y2, score} -> the bytes of one .npy file, frames in order, rows as given."""
    import io
    parts = [np.c_[np.full(len(d), f), np.asarray(d, float)[:, :5]] for f, d in sorted(dets.items()) if len(d)]
    b = io.BytesIO()
    np.save(b, np.concatenate(parts) if parts else np.empty((0, 6)))
    return b.getvalue()


def write_job(root, clip, inputs, runs, n_frames, width, height, frames=None, reid=None, threads=2):
    """Write a job folder under root and return its path.
    inputs: {name: {frame: rows}}; runs: dicts with name, input, tracker, life (frames) and options."""
    packed = {k: _pack(v) for k, v in inputs.items()}
    job = dict(clip=clip, n_frames=int(n_frames), width=int(width), height=int(height), threads=int(threads),
               inputs={k: _sha(v) for k, v in packed.items()}, runs=list(runs), frames=frames, reid=reid)
    # what decides the result: everything but the places the files lie in, plus the runner's code
    key = job | dict(frames=frames and frames["sha256"], reid=reid and reid["sha256"], runner=_sha(open(RUNNER, "rb").read()))
    folder = os.path.join(root, f"{clip}-{_sha(json.dumps(key, sort_keys=True).encode())[:12]}")
    os.makedirs(os.path.join(folder, "inputs"), exist_ok=True)
    if not os.path.exists(os.path.join(folder, "done.json")):
        for k, v in packed.items():
            with open(os.path.join(folder, "inputs", f"{k}.npy"), "wb") as f:
                f.write(v)
        with open(os.path.join(folder, "job.json"), "w") as f:
            json.dump(job, f, indent=1)
    return folder


def run(python, folder):
    """Start tools/boxmot_run.py on a job folder with BoxMOT's Python, unless the job is done already."""
    if os.path.exists(os.path.join(folder, "done.json")):
        return
    p = subprocess.run([python, "-I", RUNNER, os.path.abspath(folder)], capture_output=True, text=True)
    if p.returncode or not os.path.exists(os.path.join(folder, "done.json")):
        raise HandoverError(f"{folder}: the BoxMOT run failed\n{(p.stderr or p.stdout).strip()[-1500:]}")


def read(folder):
    """({run name: rows frame, id, x, y, w, h, score}, done.json) of a finished job, after checking its files."""
    done = os.path.join(folder, "done.json")
    if not os.path.exists(done):
        raise HandoverError(f"{folder}: not finished")
    raw = open(os.path.join(folder, "job.json"), "rb").read()
    job, info = json.loads(raw), json.load(open(done))
    if info["job_sha256"] != _sha(raw) or set(info["runs"]) != {r["name"] for r in job["runs"]}:
        raise HandoverError(f"{folder}: done.json belongs to another job")
    got = {}
    for r in job["runs"]:
        p = os.path.join(folder, "tracks", f"{r['name']}.txt")
        if not os.path.exists(p) or _sha(open(p, "rb").read()) != info["runs"][r["name"]]["sha256"]:
            raise HandoverError(f"{p} is missing or was changed after the run")
        got[r["name"]] = np.loadtxt(p, delimiter=",", ndmin=2).reshape(-1, 7) if os.path.getsize(p) else np.empty((0, 7))
    return got, info
