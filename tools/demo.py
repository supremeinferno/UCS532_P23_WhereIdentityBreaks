"""
tools/demo.py - the viva demo. Runs OFFLINE once `bash run_all.sh` has run on the laptop
(the frames are then in data/ and the detections in results/detections/).

  python tools/demo.py                          # dense traffic, SORT (left) vs ByteTrack (right)
  python tools/demo.py --slice dancetrack --seq dancetrack0004
  python tools/demo.py --left a --right c       # the ablation: ByteTrack without its 2nd round

Writes demo/<slice>_<left>_vs_<right>.mp4. Each box shows its track id. When a tracker gives a
ground-truth object a NEW id (an identity switch) the box turns red for one second and the
counter in the corner goes up, so the audience can see where identity breaks.
Faces and number plates in our clip are pixelated, as in the report.
"""
import os, sys, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from p23 import core as C, data as D
from p23.util import load_config

ARMS = {"a": C.ARM_A, "ap": C.ARM_AP, "b": C.ARM_B, "c": C.ARM_C, "o": C.ARM_O}
LABEL = {"a": "SORT", "ap": "SORT, matched lifetime", "b": "ByteTrack", "c": "ByteTrack, no 2nd round", "o": "OC-SORT"}


def load_sequence(cfg, slice_, seq_name):
    if slice_ == "own_clip":
        s = D.get_own_clip(cfg["own_clip"], _Quiet())
        if s is None:
            sys.exit("our clip is not available: run `bash run_all.sh` once (it downloads the video).")
        return s, f"{cfg['results_dir']}/detections/own_clip/{s.name}_yolov8.txt.gz"
    root = cfg[slice_].get("local_dir") or os.path.join(cfg["data_dir"], slice_)
    hits = [os.path.join(dp, seq_name) for dp, dn, _ in os.walk(root) if seq_name in dn]
    if not hits:
        sys.exit(f"{seq_name} not found under {root}: run `bash run_all.sh` once.")
    s = C.load_mot_sequence(hits[0])
    return s, f"{cfg['results_dir']}/detections/{slice_}/{s.name}_yolov8.txt.gz"


class _Quiet:
    def info(self, *a, **k):
        pass


def switches_per_frame(seq, trk):
    """Frames at which a ground-truth object is matched to a different track id than before."""
    m = C.match_frames(seq.gt, trk)                     # {frame: {gt id: track id}}
    flag, last = {}, {}
    for f in sorted(m):
        for gid, tid in m[f].items():
            if gid in last and last[gid] != tid:
                flag.setdefault(f, set()).add(tid)
            last[gid] = tid
    return flag


def render(seq, trk, flags, title, anonymise, f):
    import cv2
    img = cv2.imread(seq.frame_path(f)) if seq.img_dir else None
    if img is None:
        img = np.full((seq.height, seq.width, 3), 40, np.uint8)
    if anonymise:
        img = C._pixelate(img)
    hot = set().union(*[flags.get(g, set()) for g in range(max(1, f - int(seq.fps)), f + 1)])
    n_sw = sum(len(v) for k, v in flags.items() if k <= f)
    for r in trk[trk[:, 0] == f]:
        tid = int(r[1])
        col = (40, 40, 230) if tid in hot else tuple(int(c) for c in np.random.default_rng(tid).integers(80, 255, 3))
        p, q = (int(r[2]), int(r[3])), (int(r[2] + r[4]), int(r[3] + r[5]))
        cv2.rectangle(img, p, q, col, 4 if tid in hot else 2)
        cv2.putText(img, str(tid), (p[0], max(22, p[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
    cv2.rectangle(img, (0, 0), (img.shape[1], 54), (20, 20, 20), -1)
    cv2.putText(img, f"{title}   identity switches so far: {n_sw}", (14, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                (255, 255, 255), 2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slice", default="traffic", choices=["traffic", "own_clip", "dancetrack"])
    ap.add_argument("--seq", default="task_day_occlusion", help="video name (traffic or dancetrack)")
    ap.add_argument("--left", default="a", choices=ARMS)
    ap.add_argument("--right", default="b", choices=ARMS)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--max-frames", type=int, default=600)
    ap.add_argument("--smoke", action="store_true", help="use the stand-in data of `bash run_all.sh --smoke`")
    a = ap.parse_args()

    import cv2
    over = {"results_dir": "results_smoke", "data_dir": "data_smoke", "dancetrack.local_dir": "data_smoke/dancetrack",
            "own_clip.meta": "data_smoke/own_clip.json", "own_clip.annotations": "data_smoke/own_clip_mot.zip",
            "own_clip.video_path": "data_smoke/video.mp4",
            "traffic.local_dir": "data_smoke/traffic"} if a.smoke else {}
    cfg = load_config(a.config, over)
    seq, det_path = load_sequence(cfg, a.slice, a.seq)
    if not os.path.exists(det_path):
        sys.exit(f"no cached detections at {det_path}: run `bash run_all.sh` once.")
    C.setup_public_code(os.path.join(cfg["data_dir"], "ext"))   # already cloned: no network needed
    dets = C.load_detections(det_path)
    arms = C.make_arms(seq.fps)
    n = min(seq.n_frames, a.max_frames)
    side = {}
    for k in (a.left, a.right):
        trk = arms[ARMS[k]](dets, 1, seq.n_frames)
        side[k] = (trk, switches_per_frame(seq, trk))
        print(f"{LABEL[k]:<26} {sum(len(v) for v in side[k][1].values())} identity switches")
    os.makedirs("demo", exist_ok=True)
    out = f"demo/{a.slice}_{a.left}_vs_{a.right}.mp4"
    scale = 960 / seq.width
    size = (2 * 960, int(seq.height * scale))
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), seq.fps, size)
    for f in range(1, n + 1):
        tiles = [cv2.resize(render(seq, side[k][0], side[k][1], LABEL[k], a.slice == "own_clip", f), (960, size[1]))
                 for k in (a.left, a.right)]
        vw.write(np.hstack(tiles))
    vw.release()
    print(f"wrote {out} ({n} frames). Open it with any video player.")


if __name__ == "__main__":
    main()
