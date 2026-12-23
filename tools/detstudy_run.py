"""
tools/detstudy_run.py - v2 detection study on FastTracker-MOT.

Rules: docs/v2_detection_preregistration.md. Numbers: configs/default.yaml -> detection_study.
Stages, in this order; each writes under runs/v2/detstudy/ (or --out):

  stamp    record the sha256 of the pre-registration files (once, before any detector runs)
  prepare  check the 12 official zips against their sha256 and unpack only frames and ground truth
  frames   count each video's frames and check they line up with its ground truth, using car, bus
           and truck boxes only (no two-wheeler box is produced)
  timing   time both detectors on the timing video (no two-wheelers) and fix the device and k
  detect   run both detectors on the study videos and cache every box
  analyse  the pre-registered analysis

frames, timing, detect and analyse refuse to start unless the stamped files are unchanged.

    python tools/detstudy_run.py stamp
    python tools/detstudy_run.py prepare --zips data/fasttracker_zips/train
    python tools/detstudy_run.py frames
    python tools/detstudy_run.py timing
    python tools/detstudy_run.py detect --imgsz 640
    python tools/detstudy_run.py detect --imgsz 1280
    python tools/detstudy_run.py analyse
"""
import os, sys, re, json, time, glob, math, hashlib, zipfile, argparse, platform, inspect
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from p23 import core as C, data as D, detstudy as DS
from p23.util import load_config

STAMPED = ["docs/v2_detection_preregistration.md", "p23/detstudy.py", "tools/detstudy_run.py", "tools/test_detstudy.py"]
# functions in shared files the analysis depends on: their source is stamped, not the whole file,
# so unrelated fixes elsewhere in core.py and data.py stay possible
STAMPED_FUNCS = [C.Sequence, C.in_ignore, C.load_mot_txt, C.load_mot_sequence, C.to_xyxy, C.iou_matrix,
                 C._union_area, C.add_occlusion, C.fast_cluster_boot, D.load_traffic_sequence, D.check_traffic_gt,
                 D.sha256, D.check_sha256]
KEEP = re.compile(r"^(task_[a-z_]+)/(img1/\d{6}\.jpg|gt/gt\.txt|gt/labels\.txt|seqinfo\.ini)$")


# ----------------------------------------------------------------------------
# config, stamp, weights
# ----------------------------------------------------------------------------
def section_hash(S):
    s = json.dumps({k: v for k, v in S.items() if not k.startswith("_")}, sort_keys=True)
    return hashlib.sha256(s.encode()).hexdigest()


def current_hashes(S):
    h = {p: D.sha256(os.path.join(ROOT, p)) for p in STAMPED}
    for fn in STAMPED_FUNCS:
        h[f"p23/{fn.__module__.split('.')[-1]}.py#{fn.__name__}"] = hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()
    h["configs/default.yaml#detection_study"] = section_hash(S)
    return h


def stamp(S, out):
    path = os.path.join(out, "prereg_hashes.txt")
    if os.path.exists(path):
        sys.exit(f"{path} exists: a stamp is written once and never replaced")
    hashes = current_hashes(S)                       # every file must exist before anything is written
    os.makedirs(out, exist_ok=True)
    with open(path, "w") as f:
        for p, h in hashes.items():
            f.write(f"{h}  {p}\n")
    print(open(path).read())


def check_stamp(S, out):
    path = os.path.join(out, "prereg_hashes.txt")
    if not os.path.exists(path):
        sys.exit(f"no pre-registration stamp at {path}: stamp, commit and merge it first")
    want = {}
    for line in open(path):
        h, p = line.split(None, 1)
        want[p.strip()] = h
    now = current_hashes(S)
    bad = [p for p in set(want) | set(now) if want.get(p) != now.get(p)]
    if bad:
        sys.exit(f"changed since the pre-registration stamp: {sorted(bad)}")


def weights(det):
    p = os.path.join(ROOT, det["weights"])
    if not os.path.exists(p):
        sys.exit(f"missing weights {p}" + (f"; download {det['url']}" if det.get("url") else ""))
    D.check_sha256(p, det["sha256"], f"weights {det['weights']}")
    return p


def load_video(root, name, cfg):
    q = D.load_traffic_sequence(os.path.join(root, name))
    D.check_traffic_gt({name: os.path.join(root, name)}, cfg["traffic"]["gt_sha256"], _Log())
    return q


class _Log:
    def info(self, m):
        print(m)


# ----------------------------------------------------------------------------
# prepare: official zips -> frames and ground truth
# ----------------------------------------------------------------------------
def prepare(S, zips, root, out):
    os.makedirs(root, exist_ok=True)
    real_root = os.path.realpath(root)
    rec = {}
    for task, want in sorted(S["frames"]["zip_sha256"].items()):
        z = os.path.join(zips, f"{task}.zip")
        D.check_sha256(z, want, f"official zip {task}")
        n = 0
        with zipfile.ZipFile(z) as zf:
            for info in zf.infolist():
                m = KEEP.match(info.filename)
                if info.is_dir() or not m:
                    continue
                if m.group(1) != task:
                    sys.exit(f"{z}: entry {info.filename} names another video")
                dst = os.path.join(root, info.filename)
                if not os.path.realpath(dst).startswith(real_root + os.sep):
                    sys.exit(f"{z}: entry {info.filename} would land outside {root}")
                n += 1
                if os.path.exists(dst) and os.path.getsize(dst) == info.file_size:
                    continue
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with zf.open(info) as src, open(dst + ".part", "wb") as f:
                    for b in iter(lambda: src.read(1 << 20), b""):
                        f.write(b)
                os.replace(dst + ".part", dst)
        rec[task] = dict(zip_sha256=want, files=n)
        print(f"{task}: zip checked, {n} files in place")
    _dump(rec, out, "prepare.json")


# ----------------------------------------------------------------------------
# frames: count and alignment with the ground truth
# ----------------------------------------------------------------------------
def _greedy_count(iou, thr):
    iou = iou.copy(); n = 0
    while iou.size and iou.max() >= thr:
        i, j = np.unravel_index(iou.argmax(), iou.shape)
        iou[i, :] = -1; iou[:, j] = -1; n += 1
    return n


def frames(S, cfg, root, out, device):
    from ultralytics import YOLO
    A = S["alignment"]
    model = YOLO(weights(S["detectors"]["COCO"]))
    cls = sorted(DS.ids_for(model.names, A["det"]))
    res = {}
    for task in sorted(S["frames"]["zip_sha256"]):
        q = load_video(root, task, cfg)
        n_img = len(glob.glob(os.path.join(root, task, "img1", "*.jpg")))
        g = q.gt_all[q.gt_all.cls.isin(DS.ids_for(q.class_names, A["gt"]))]
        gb = {int(f): C.to_xyxy(x[["x", "y", "w", "h"]].values) for f, x in g.groupby("frame")}
        fr = np.unique(np.linspace(1 + A["margin"], q.n_frames - A["margin"],
                                   A["segments"] * A["per_segment"]).round().astype(int))
        dets = {}
        for i in range(0, len(fr), S["batch"]):
            ch = fr[i:i + S["batch"]]
            rr = model.predict([q.frame_path(int(f)) for f in ch], imgsz=S["imgsz"], conf=S["conf"],
                               iou=S["nms_iou"], max_det=S["max_det"], classes=cls, device=device, verbose=False)
            for f, r in zip(ch, rr):
                dets[int(f)] = r.boxes.xyxy.cpu().numpy()
        shifts = list(range(-A["max_shift"], A["max_shift"] + 1))

        def score(fs, s):
            m = n = 0
            for f in fs:
                d = dets[int(f)]; t = gb.get(int(f) + s, np.zeros((0, 4)))
                n += len(d)
                if len(d) and len(t):
                    m += _greedy_count(C.iou_matrix(d, t), 0.5)
            return m / n if n else float("nan")

        def best_of(fs):
            sc = np.array([score(fs, s) for s in shifts])
            if np.all(np.isnan(sc)) or np.nanmax(sc) - np.nanmin(sc) < A["min_contrast"]:
                return None, sc
            return shifts[int(np.nanargmax(sc))], sc

        best, sc = best_of(fr)
        segs = []
        for sg in np.array_split(fr, A["segments"]):
            b, ss = best_of(sg)
            segs.append(dict(first=int(sg[0]), last=int(sg[-1]), best_shift=b,
                             score_at_0=float(ss[shifts.index(0)]), best_score=float(np.nanmax(ss)) if not np.all(np.isnan(ss)) else None))
        aligned = (best is not None and abs(best) <= 1
                   and all(x["best_shift"] is None or abs(x["best_shift"]) <= A["max_segment_shift"] for x in segs))
        res[task] = dict(images=n_img, seqLength=int(q.n_frames), count_ok=n_img == q.n_frames, best_shift=best,
                         score_at_0=float(sc[shifts.index(0)]), aligned=bool(aligned),
                         verdict="pass" if aligned and n_img == q.n_frames else ("no evidence: check by eye" if best is None else "fail"),
                         segments=segs)
        print(f"{task}: {n_img} images / seqLength {q.n_frames}; best shift {best}; {res[task]['verdict']}")
    _dump(res, out, "frames.json")


# ----------------------------------------------------------------------------
# timing: device and k
# ----------------------------------------------------------------------------
def timing(S, cfg, root, out):
    from ultralytics import YOLO
    import torch, ultralytics
    q = load_video(root, S["timing_video"], cfg)
    if len(q.gt_all[q.gt_all.cls.isin(DS.ids_for(q.class_names, S["datasets"]["fasttracker"]["tw"]))]):
        sys.exit(f"{S['timing_video']} has two-wheelers: it cannot be the timing video")
    paths = [q.frame_path(f) for f in range(101, 101 + 3 + 20)]
    sizes = [S["imgsz"], S["imgsz_secondary"]]
    eq, sec = {}, {}
    for name, det in S["detectors"].items():
        m = YOLO(weights(det))
        kw = dict(conf=S["conf"], iou=S["nms_iou"], max_det=S["max_det"], verbose=False)
        a = m.predict(paths[3:8], imgsz=S["imgsz"], device="mps", **kw)
        b = m.predict(paths[3:8], imgsz=S["imgsz"], device="cpu", **kw)
        eq[name] = all(_same_boxes(ra, rb) and _same_boxes(rb, ra) for ra, rb in zip(a, b))
    device = "mps" if all(eq.values()) else "cpu"
    for name, det in S["detectors"].items():
        m = YOLO(weights(det))
        for z in sizes:
            kw = dict(imgsz=z, conf=S["min_conf"], iou=S["nms_iou"], max_det=S["max_det"], device=device, verbose=False)
            m.predict(paths[:3], **kw)
            t0 = time.time()
            for i in range(3, 23, S["batch"]):
                m.predict(paths[i:min(i + S["batch"], 23)], **kw)
            sec[f"{name}@{z}"] = (time.time() - t0) / 20
    n = sum(int(re.search(r"seqLength\s*=\s*(\d+)", open(os.path.join(root, v, "seqinfo.ini")).read()).group(1))
            for v in S["videos"])
    hours = n * sum(sec.values()) / 3600
    k = max(1, math.ceil(hours / S["time_budget_h"]))
    rec = dict(device=device, mps_matches_cpu=eq, seconds_per_frame=sec, study_frames=n, hours_at_k1=hours, k=k,
               torch=torch.__version__, ultralytics=ultralytics.__version__, python=platform.python_version(),
               machine=platform.platform())
    print(json.dumps(rec, indent=1))
    _dump(rec, out, "timing.json")


# ----------------------------------------------------------------------------
# detect
# ----------------------------------------------------------------------------
def _same_boxes(ra, rb, firm=0.30):
    """Every box of ra scoring >= firm has a box in rb (any score >= the run's 0.25) of the same class,
    within 2 px and 0.02 in score. Boxes near the 0.25 cut-off are not compared, so a score of 0.249
    on one device and 0.251 on the other does not count as a difference."""
    xa, sa, ca = ra.boxes.xyxy.cpu().numpy(), ra.boxes.conf.cpu().numpy(), ra.boxes.cls.cpu().numpy()
    xb, sb, cb = rb.boxes.xyxy.cpu().numpy(), rb.boxes.conf.cpu().numpy(), rb.boxes.cls.cpu().numpy()
    for i in np.flatnonzero(sa >= firm):
        same = np.flatnonzero(cb == ca[i])
        if not len(same):
            return False
        j = same[np.abs(xb[same] - xa[i]).max(1).argmin()]
        if np.abs(xb[j] - xa[i]).max() > 2 or abs(sb[j] - sa[i]) > 0.02:
            return False
    return True


def usable_videos(S, out):
    F = json.load(open(os.path.join(out, "frames.json")))
    use = [v for v in S["videos"] if F[v]["verdict"] == "pass" or F[v].get("eye_check") == "pass"]
    return use, [v for v in S["videos"] if v not in use]


def detect(S, cfg, root, out, imgsz):
    from ultralytics import YOLO
    T = json.load(open(os.path.join(out, "timing.json")))
    use, left = usable_videos(S, out)
    if left:
        print(f"left out by the frame check: {left}")
    for name, det in S["detectors"].items():
        model = YOLO(weights(det))
        for task in use:
            cache = os.path.join(out, "dets", f"{name}_{imgsz}", f"{task}.csv.gz")
            if os.path.exists(cache):
                continue
            q = load_video(root, task, cfg)
            fr = list(range(1, q.n_frames + 1, T["k"]))
            rows, t0 = [], time.time()
            for i in range(0, len(fr), S["batch"]):
                ch = fr[i:i + S["batch"]]
                rr = model.predict([q.frame_path(f) for f in ch], imgsz=imgsz, conf=S["min_conf"], iou=S["nms_iou"],
                                   max_det=S["max_det"], device=T["device"], verbose=False)
                for f, r in zip(ch, rr):
                    b = r.boxes.xyxy.cpu().numpy(); s = r.boxes.conf.cpu().numpy(); c = r.boxes.cls.cpu().numpy().astype(int)
                    rows += [(f, round(float(x1), 2), round(float(y1), 2), round(float(x2 - x1), 2), round(float(y2 - y1), 2),
                              round(float(sc), 4), model.names[int(k)]) for (x1, y1, x2, y2), sc, k in zip(b, s, c)]
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            pd.DataFrame(rows, columns=["frame", "x", "y", "w", "h", "conf", "cls"]).to_csv(cache + ".part.gz", index=False)
            os.replace(cache + ".part.gz", cache)
            print(f"{name}@{imgsz} {task}: {len(fr)} frames, {len(rows)} boxes, {time.time() - t0:.0f} s")


# ----------------------------------------------------------------------------
# analyse
# ----------------------------------------------------------------------------
def evaluate_all(S, cfg, root, out, imgsz, use):
    T = json.load(open(os.path.join(out, "timing.json")))
    grp = S["datasets"]["fasttracker"]
    Bs, Ds = [], {n: [] for n in S["detectors"]}
    for task in use:
        q = load_video(root, task, cfg)
        C.add_occlusion(q)
        fr = list(range(1, q.n_frames + 1, T["k"]))
        G = None
        for name, det in S["detectors"].items():
            d = pd.read_csv(os.path.join(out, "dets", f"{name}_{imgsz}", f"{task}.csv.gz"))
            g, dd = DS.evaluate(q, d, grp, {"tw": det["tw"], "person": det["person"]}, S, frames=fr)
            g = g.rename(columns={"hit": f"hit_{name}"})
            G = g if G is None else G.merge(g[["frame", "id", f"hit_{name}"]], on=["frame", "id"], how="outer", validate="1:1")
            Ds[name].append(dd.assign(video=task))
        Bs.append(G.assign(video=task))
    B = DS.add_cells(pd.concat(Bs, ignore_index=True), S)
    return B, {n: pd.concat(v, ignore_index=True) for n, v in Ds.items()}


def analyse(S, cfg, root, out):
    use, left = usable_videos(S, out)
    a, b = "UVH-26", "COCO"
    t = S["conf"]
    main_vis = ["visible", "partly"]
    R = dict(videos_used=use, videos_left_out=left, operating_point=t)
    B, Dd = evaluate_all(S, cfg, root, out, S["imgsz"], use)
    B.to_csv(os.path.join(out, f"boxes_{S['imgsz']}.csv.gz"), index=False)
    prec = {n: DS.precision(x, t) for n, x in Dd.items()}
    R["precision"] = prec
    near = (B.near == "near").to_numpy()
    # primary: UVH-26 minus COCO recall on near, visible or partly hidden two-wheelers
    m = near & B.vis.isin(main_vis).to_numpy()
    R["primary"] = DS.paired(B, a, b, m, t, S)
    R["primary"]["verdict"] = DS.decide(R["primary"], prec[a], prec[b], S)
    # secondary
    R["secondary"] = sec = {}
    for v in main_vis:
        r = DS.paired(B, a, b, near & (B.vis == v).to_numpy(), t, S)
        r["verdict"] = DS.decide(r, prec[a], prec[b], S); sec[f"near_{v}"] = r
    r = DS.paired(B, a, b, ~near & B.vis.isin(main_vis).to_numpy(), t, S)
    r["verdict"] = DS.decide(r, prec[a], prec[b], S); sec["far"] = r
    for v in (main_vis, ["visible"], ["partly"]):
        sec["near_far_gap_" + "+".join(v)] = DS.near_far_gap(B, [b, a], v, t, S)
    target, th = DS.equal_precision_thresholds(Dd, S)
    B2 = B.copy()
    for n in Dd:
        B2[f"hit_{n}"] = B2[f"hit_{n}"].where(B2[f"hit_{n}"] >= th[n])
    sec["equal_precision"] = dict(precision=target, thresholds=th,
                                  near=DS.paired(B2, a, b, m, 0.0, S))
    bins = pd.cut(B.h, [0, 32, 64, np.inf], right=False, labels=["h<32", "32<=h<64", "h>=64"])
    sec["by_height"] = DS.recall_by(B.assign(height=bins)[B.vis.isin(main_vis)], [b, a], ["height", "near"], t).to_dict("records")
    sec["by_video"] = DS.recall_by(B, [b, a], ["video", "vis", "near"], t).to_dict("records")
    R["check_mostly_hidden"] = DS.recall_by(B[B.vis == "mostly"].assign(all="all"), [b, a], ["all"], t).to_dict("records")
    z = S["imgsz_secondary"]
    if all(os.path.exists(os.path.join(out, "dets", f"{n}_{z}", f"{v}.csv.gz")) for n in S["detectors"] for v in use):
        B3, D3 = evaluate_all(S, cfg, root, out, S["imgsz_secondary"], use)
        p3 = {n: DS.precision(x, t) for n, x in D3.items()}
        r = DS.paired(B3, a, b, ((B3.near == "near") & B3.vis.isin(main_vis)).to_numpy(), t, S)
        r["verdict"] = DS.decide(r, p3[a], p3[b], S)
        sec[f"imgsz_{S['imgsz_secondary']}"] = dict(precision=p3, near=r)
    _dump(R, out, "results.json")
    p = R["primary"]
    print(f"primary ({a} minus {b}, near, hidden share < {S['vis_edges'][1]}): {p['diff']:+.3f} "
          f"[{p['ci_videos'][0]:+.3f}, {p['ci_videos'][1]:+.3f}] over {p['videos']} videos, sign p = {p['sign_p']:.3f}; "
          f"precision {prec[a]:.3f} vs {prec[b]:.3f}; verdict: {p['verdict']}")


def _dump(obj, out, name):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, name), "w") as f:
        json.dump(obj, f, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["stamp", "prepare", "frames", "timing", "detect", "analyse"])
    ap.add_argument("--root", default=os.path.join(ROOT, "data/fasttracker"), help="unpacked videos")
    ap.add_argument("--zips", default=os.path.join(ROOT, "data/fasttracker_zips/train"))
    ap.add_argument("--out", default=os.path.join(ROOT, "runs/v2/detstudy"))
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--device", default="mps", help="frames stage only")
    a = ap.parse_args()
    cfg = load_config(os.path.join(ROOT, "configs/default.yaml"))
    S = cfg["detection_study"]
    if a.stage == "stamp":
        stamp(S, a.out)
    elif a.stage == "prepare":
        prepare(S, a.zips, a.root, a.out)
    else:
        check_stamp(S, a.out)
        if a.stage == "frames":
            frames(S, cfg, a.root, a.out, a.device)
        elif a.stage == "timing":
            timing(S, cfg, a.root, a.out)
        elif a.stage == "detect":
            detect(S, cfg, a.root, a.out, a.imgsz or S["imgsz"])
        else:
            analyse(S, cfg, a.root, a.out)
