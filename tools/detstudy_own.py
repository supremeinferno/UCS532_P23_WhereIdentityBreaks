"""
tools/detstudy_own.py - the detection study's confirmatory test, on our own Indian clips.

Rules: docs/v2_detection_preregistration.md (Section 11) and docs/v2_detection_own_clips.md.
The analysis is the stamped one, called unchanged: detect, evaluate_all and analyse from
tools/detstudy_run.py run on our clips, given a copy of the config section whose video list is our
clips and whose ground-truth classes are the stamped `own` entry. Only the loading of a clip is new.

Each clip is a folder <clips>/<clip>/ (default data/own/) holding
  <clip>_cvat.zip  the final "CVAT for video 1.1" export (docs/v2_annotation_guide.md, Step 7)
  frames.zip       the kit's frames.zip that the CVAT task was made from (tools/pre_annotate.py)
  clip.json        the kit's clip record, with "prelabels": true or false added

Stages, in this order; each writes under runs/v2/detstudy_own/ (or --out):

  stamp     check that the FastTracker stamp still matches, then stamp it again together with this
            runner, its tests, its note and the CVAT reader (once, before any detector sees our clips)
  manifest  check every clip and fix the list of clips: labels, no frame step, frame count and image
            size; record the sha256 of every file; unpack the frames into <clip>/frames_detstudy/.
            Refused once detection has started.
  timing    device and k: the FastTracker timing if the software and platform are unchanged, else the
            stamped timing stage again; k from our clips' frame count, by the stamped rule
  detect    the stamped detect stage, on our clips
  analyse   the stamped analysis on our clips, then the exploratory checks of the note (Section 5)

Every stage but stamp refuses to start unless both stamps still match.

    python tools/detstudy_own.py stamp
    python tools/detstudy_own.py manifest
    python tools/detstudy_own.py timing
    python tools/detstudy_own.py detect --imgsz 640
    python tools/detstudy_own.py detect --imgsz 1280
    python tools/detstudy_own.py analyse
"""
import os, sys, re, json, copy, math, shutil, hashlib, inspect, zipfile, argparse, platform, contextlib
import importlib.util
import pandas as pd
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from p23 import core as C, data as D, cvat as CV, detstudy as DS     # noqa: E402
from p23.util import load_config                                     # noqa: E402

_spec = importlib.util.spec_from_file_location("detstudy_run", os.path.join(ROOT, "tools", "detstudy_run.py"))
R = importlib.util.module_from_spec(_spec)                           # the stamped FastTracker runner
_spec.loader.exec_module(R)

FT_OUT = os.path.join(ROOT, "runs/v2/detstudy")
OWN_STAMPED = ["docs/v2_detection_own_clips.md", "tools/detstudy_own.py", "tools/test_detstudy_own.py"]
OWN_FUNCS = [CV.read_cvat_video, CV._read_member, CV.frame_step, CV.to_sequence]
UNPACKED = "frames_detstudy"                  # written by this runner only
FRAME = re.compile(r"(\d{6})\.jpg")


# ----------------------------------------------------------------------------
# stamp
# ----------------------------------------------------------------------------
def own_hashes(S):
    """The FastTracker stamp's entries, computed on the original config section S, plus this stage's
    files, the source of the CVAT reader functions it uses, the label list and the column list."""
    h = R.current_hashes(S)
    for p in OWN_STAMPED:
        h[p] = D.sha256(os.path.join(ROOT, p))
    for fn in OWN_FUNCS:
        h[f"p23/cvat.py#{fn.__name__}"] = hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()
    h["p23/cvat.py#LABELS"] = hashlib.sha256(json.dumps(CV.LABELS).encode()).hexdigest()
    h["p23/cvat.py#ATTRIBUTE"] = hashlib.sha256(CV.ATTRIBUTE.encode()).hexdigest()
    h["p23/core.py#GT_COLS"] = hashlib.sha256(json.dumps(C.GT_COLS).encode()).hexdigest()
    return h


def _read_stamp(path):
    if not os.path.exists(path):
        sys.exit(f"no stamp at {path}: stamp, commit and merge it first")
    want = {}
    for line in open(path):
        h, p = line.split(None, 1)
        want[p.strip()] = h
    return want


def stamp(S, out, ft_out=FT_OUT):
    path = os.path.join(out, "prereg_hashes.txt")
    if os.path.exists(path):
        sys.exit(f"{path} exists: a stamp is written once and never replaced")
    R.check_stamp(S, ft_out)                  # detstudy.py, the FastTracker runner and every number unchanged
    h = own_hashes(S)
    if any(h.get(p) != v for p, v in _read_stamp(os.path.join(ft_out, "prereg_hashes.txt")).items()):
        sys.exit("the FastTracker stamp does not match")
    os.makedirs(out, exist_ok=True)
    with open(path, "w") as f:
        for p, v in h.items():
            f.write(f"{v}  {p}\n")
    print(open(path).read())


def check_stamps(S, out, ft_out=FT_OUT):
    R.check_stamp(S, ft_out)
    want, now = _read_stamp(os.path.join(out, "prereg_hashes.txt")), own_hashes(S)
    bad = sorted(p for p in set(want) | set(now) if want.get(p) != now.get(p))
    if bad:
        sys.exit(f"changed since the own-clip stamp: {bad}")


# ----------------------------------------------------------------------------
# manifest: check the clips and fix the list
# ----------------------------------------------------------------------------
def _frames_in_zip(z):
    """Frame number -> member name, for the members named 000001.jpg ... at the top of the zip."""
    nums = {}
    for n in z.namelist():
        m = FRAME.fullmatch(n)
        if m:
            nums[int(m.group(1))] = n
    return nums


def frames_hash(folder, n):
    """sha256 over the sha256 of 000001.jpg ... n in order; None if one is missing."""
    h = hashlib.sha256()
    for f in range(1, n + 1):
        p = os.path.join(folder, f"{f:06d}.jpg")
        if not os.path.isfile(p):
            return None
        h.update(D.sha256(p).encode())
    return h.hexdigest()


def check_clip(cdir, name):
    """The checks of the note's Section 3 on one clip folder -> (record, problems)."""
    exp, fz, cj = (os.path.join(cdir, x) for x in (f"{name}_cvat.zip", "frames.zip", "clip.json"))
    bad = [f"missing {os.path.basename(p)}" for p in (exp, fz, cj) if not os.path.exists(p)]
    if bad:
        return {}, bad
    try:
        info = json.load(open(cj))
    except ValueError as e:
        return {}, [f"clip.json is not valid JSON: {e}"]
    if not isinstance(info, dict):
        return {}, ["clip.json must hold one JSON object"]
    try:
        boxes, meta = CV.read_cvat_video(exp)
    except Exception as e:
        return {}, [f"cannot read {name}_cvat.zip: {e!r}"]
    if not zipfile.is_zipfile(fz):
        return {}, ["frames.zip is not a zip file"]
    if not isinstance(info.get("prelabels"), bool):
        bad.append('clip.json must say "prelabels": true or false')
    miss = [k for k in ("fps", "n_frames", "width", "height") if not info.get(k)]
    if miss:
        bad.append(f"clip.json lacks {miss}")
    fps = float(info.get("fps") or 10.0)
    if CV.frame_step(meta) != 1 or meta["start_frame"] != 0:
        bad.append(f"the CVAT task must use the whole frames.zip: frame filter '{meta['frame_filter']}', "
                   f"start frame {meta['start_frame']}")
    try:
        q = CV.to_sequence(boxes, meta, name, fps)
    except Exception as e:
        q = None
        bad.append(str(e))
    with zipfile.ZipFile(fz) as z:
        nums = _frames_in_zip(z)
        n = len(nums)
        if sorted(nums) != list(range(1, n + 1)):
            bad.append("frames.zip must hold 000001.jpg, 000002.jpg, ... without gaps")
        sizes = set()
        for k in sorted({1, n} & set(nums)):
            with z.open(nums[k]) as f:
                sizes.add(Image.open(f).size)
    if not n == meta["size"] == meta["stop_frame"] + 1 == info.get("n_frames"):
        bad.append(f"frame counts differ: frames.zip {n}, CVAT task {meta['size']} (frames 0-{meta['stop_frame']}), "
                   f"clip.json {info.get('n_frames')}")
    if len(sizes | {(meta["width"], meta["height"]), (info.get("width"), info.get("height"))}) != 1:
        bad.append(f"image sizes differ: frames {sorted(sizes)}, CVAT task {meta['width']}x{meta['height']}, "
                   f"clip.json {info.get('width')}x{info.get('height')}")
    if q is not None and len(q.gt_all) and int(q.gt_all.frame.max()) > n:
        bad.append(f"boxes on frame {int(q.gt_all.frame.max())}, after the last image ({n})")
    rec = dict(n_frames=n, fps=fps, width=meta["width"], height=meta["height"], prelabels=info.get("prelabels"),
               export_sha256=D.sha256(exp), frames_zip_sha256=D.sha256(fz), clip_json_sha256=D.sha256(cj),
               video_sha256=info.get("video_sha256"))
    if q is not None:
        rec.update(objects=int(q.gt_all.id.nunique()), boxes=int(len(q.gt_all)))
    return rec, bad


def unpack(fz, folder, n):
    """frames.zip -> folder/000001.jpg ... n. Returns frames_hash of the result. An existing folder is
    kept if it holds exactly these bytes; otherwise the stage stops and nothing is deleted."""
    with zipfile.ZipFile(fz) as z:
        nums = _frames_in_zip(z)
        h = hashlib.sha256()
        for f in range(1, n + 1):
            h.update(hashlib.sha256(z.read(nums[f])).hexdigest().encode())
        want = h.hexdigest()
        if os.path.exists(folder):
            if frames_hash(folder, n) != want:
                sys.exit(f"{folder} exists and differs from {fz}: delete it by hand and run again")
            return want
        part = folder + ".part"
        if os.path.exists(part):
            sys.exit(f"{part} is left from an interrupted run: delete it by hand and run again")
        os.makedirs(part)
        for f in range(1, n + 1):             # names come from FRAME, so nothing lands outside the folder
            with z.open(nums[f]) as src, open(os.path.join(part, f"{f:06d}.jpg"), "wb") as dst:
                shutil.copyfileobj(src, dst)
        os.replace(part, folder)
    return want


def manifest(out, clips):
    if os.path.isdir(os.path.join(out, "dets")):
        sys.exit(f"detection has started ({os.path.join(out, 'dets')} exists): the list of clips is fixed")
    names = sorted(d for d in os.listdir(clips) if os.path.isdir(os.path.join(clips, d)) and not d.startswith((".", "_")))
    if not names:
        sys.exit(f"no clip folders in {clips}")
    F = {}
    for name in names:
        cdir = os.path.join(clips, name)
        rec, bad = check_clip(cdir, name)
        if not bad:
            rec["frames_unpacked_sha256"] = unpack(os.path.join(cdir, "frames.zip"), os.path.join(cdir, UNPACKED),
                                                   rec["n_frames"])
        rec.update(verdict="fail" if bad else "pass", problems=bad)
        F[name] = rec
        print(f"{name}: {rec['verdict']}" + "".join(f"\n  - {b}" for b in bad))
    R._dump(F, out, "frames.json")


# ----------------------------------------------------------------------------
# our clips inside the stamped stages
# ----------------------------------------------------------------------------
def own_section(S, out):
    """The config section the stamped stages get: our clips as the videos, and the stamped `own` classes
    where those stages read the FastTracker ones. Nothing else differs."""
    F = json.load(open(os.path.join(out, "frames.json")))
    So = copy.deepcopy(S)
    So["videos"] = sorted(k for k in F if not k.startswith("_"))
    So["datasets"]["fasttracker"] = copy.deepcopy(S["datasets"]["own"])
    return So


def load_clip(out, clips, name):
    """One clip as a Sequence whose frame f is the image numbered f, after checking the export and the
    unpacked frames against frames.json. Our frame f is CVAT's frame f - 1, which is the kit's image f."""
    r = json.load(open(os.path.join(out, "frames.json")))[name]
    if r["verdict"] != "pass":
        raise ValueError(f"{name} failed the manifest checks: {r['problems']}")
    cdir = os.path.join(clips, name)
    exp, fdir = os.path.join(cdir, f"{name}_cvat.zip"), os.path.join(cdir, UNPACKED)
    D.check_sha256(exp, r["export_sha256"], f"{name} export")
    if frames_hash(fdir, r["n_frames"]) != r["frames_unpacked_sha256"]:
        raise RuntimeError(f"{fdir} differs from the frames recorded by the manifest stage")
    boxes, meta = CV.read_cvat_video(exp)
    return CV.to_sequence(boxes, meta, name, r["fps"], img_dir=fdir)


@contextlib.contextmanager
def hooked(out, clips):
    """Point the stamped runner's video loader at our clips for the length of a stage."""
    keep = R.load_video
    R.load_video = lambda root, name, cfg: load_clip(out, clips, name)
    try:
        yield
    finally:
        R.load_video = keep


# ----------------------------------------------------------------------------
# timing, detect, analyse
# ----------------------------------------------------------------------------
def timing(S, cfg, out, ft_root, ft_out=FT_OUT):
    import torch, ultralytics
    use, _ = R.usable_videos(own_section(S, out), out)
    T = json.load(open(os.path.join(ft_out, "timing.json")))
    now = dict(torch=torch.__version__, ultralytics=ultralytics.__version__, python=platform.python_version(),
               machine=platform.platform())
    if all(T.get(k) == v for k, v in now.items()):
        src = "the FastTracker timing (runs/v2/detstudy/timing.json)"
    else:
        print("software or platform differ from the FastTracker timing: the stamped timing stage runs again")
        R.timing(S, cfg, ft_root, os.path.join(out, "device_check"))
        T = json.load(open(os.path.join(out, "device_check", "timing.json")))
        src = "a fresh run of the stamped timing stage (device_check/timing.json)"
    F = json.load(open(os.path.join(out, "frames.json")))
    n = sum(F[v]["n_frames"] for v in use)
    hours = n * sum(T["seconds_per_frame"].values()) / 3600
    k = max(1, math.ceil(hours / S["time_budget_h"]))     # the stamped rule, on our clips' frames
    rec = dict(device=T["device"], mps_matches_cpu=T["mps_matches_cpu"], seconds_per_frame=T["seconds_per_frame"],
               timing_from=src, clips=use, study_frames=n, hours_at_k1=hours, k=k, **now)
    print(json.dumps(rec, indent=1))
    R._dump(rec, out, "timing.json")


def detect(S, cfg, out, clips, imgsz):
    So = own_section(S, out)
    T = json.load(open(os.path.join(out, "timing.json")))
    if T.get("clips") != R.usable_videos(So, out)[0]:
        sys.exit("the clips differ from those the timing stage counted: run the timing stage again")
    with hooked(out, clips):
        R.detect(So, cfg, None, out, imgsz)


def analyse(S, cfg, out, clips):
    So = own_section(S, out)
    with hooked(out, clips):
        R.analyse(So, cfg, None, out)
    exploratory(So, out, clips)


def exploratory(So, out, clips):
    """The exploratory checks of the note's Section 5, from the stamped analysis' table of boxes. No verdict."""
    use, _ = R.usable_videos(So, out)
    F = json.load(open(os.path.join(out, "frames.json")))
    B = pd.read_csv(os.path.join(out, f"boxes_{So['imgsz']}.csv.gz"), dtype={"video": str})
    tick = pd.concat([load_clip(out, clips, v).gt_all[["frame", "id", "scene_hidden"]].assign(video=v) for v in use],
                     ignore_index=True)
    B = B.merge(tick, on=["video", "frame", "id"], how="left", validate="m:1")
    if B.scene_hidden.isna().any():
        raise RuntimeError("a scored box has no row in its clip's ground truth")
    a, b, t, main = "UVH-26", "COCO", So["conf"], ["visible", "partly"]
    near = (B.near == "near").to_numpy()
    ticked = B.scene_hidden.astype(bool).to_numpy()
    in_main = B.vis.isin(main).to_numpy()
    E = dict(note="Exploratory checks planned in docs/v2_detection_own_clips.md (Section 5) before any clip "
                  "existed. No verdict.",
             ticked_boxes=dict(all=int(ticked.sum()), near_visible_or_partly=int((ticked & near & in_main).sum())))
    B1 = B.copy()
    B1.loc[ticked & (B1.vis == "visible").to_numpy(), "vis"] = "partly"
    E["ticked_counted_as_partly"] = {f"near_{v}": DS.paired(B1, a, b, near & (B1.vis == v).to_numpy(), t, So)
                                     for v in main}
    E["primary_without_ticked"] = DS.paired(B, a, b, near & in_main & ~ticked, t, So)
    for flag in (True, False):
        vids = [v for v in use if F[v]["prelabels"] is flag]
        m = near & in_main & B.video.isin(vids).to_numpy()
        E[f"primary_prelabels_{str(flag).lower()}"] = dict(clips=vids, **DS.paired(B, a, b, m, t, So))
    R._dump(E, out, "results_exploratory.json")
    print(f"exploratory: {E['ticked_boxes']['all']} ticked two-wheeler boxes; results_exploratory.json written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["stamp", "manifest", "timing", "detect", "analyse"])
    ap.add_argument("--clips", default=os.path.join(ROOT, "data/own"), help="one folder per clip")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs/v2/detstudy_own"))
    ap.add_argument("--ft-root", default=os.path.join(ROOT, "data/fasttracker"),
                    help="unpacked FastTracker videos, for a fresh device check (timing stage)")
    ap.add_argument("--imgsz", type=int, default=None)
    a = ap.parse_args()
    cfg = load_config(os.path.join(ROOT, "configs/default.yaml"))
    S = cfg["detection_study"]
    if a.stage == "stamp":
        stamp(S, a.out)
    else:
        check_stamps(S, a.out)
        if a.stage == "manifest":
            manifest(a.out, a.clips)
        elif a.stage == "timing":
            timing(S, cfg, a.out, a.ft_root)
        elif a.stage == "detect":
            detect(S, cfg, a.out, a.clips, a.imgsz or S["imgsz"])
        else:
            analyse(S, cfg, a.out, a.clips)
