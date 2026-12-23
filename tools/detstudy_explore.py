"""
tools/detstudy_explore.py - EXPLORATORY, not pre-registered: the detection study's comparisons on
FastTracker without frames 487-670 of task_night_right_turn_pedestrian_occlusion, the one stretch whose
frame timing could not be checked either way (docs/v2_detection_deviations.md, deviation 1).

Written and merged before the stamped analysis first ran. It uses the stamped evaluation
(tools/detstudy_run.py: evaluate_all) and statistics (p23/detstudy.py) unchanged, then drops the
ground-truth boxes and the detections of that stretch, so the stretch also leaves the minimum-size counts.
As a check of its own plumbing, the result with the stretch kept must equal the stamped results.json.

    python tools/detstudy_run.py analyse
    python tools/detstudy_explore.py        # writes runs/v2/detstudy/exploratory_without_487-670.json
"""
import os, sys, json, argparse, importlib.util

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from p23 import detstudy as DS                  # noqa: E402
from p23.util import load_config                # noqa: E402

_spec = importlib.util.spec_from_file_location("detstudy_run", os.path.join(ROOT, "tools", "detstudy_run.py"))
R = importlib.util.module_from_spec(_spec)      # the stamped FastTracker runner
_spec.loader.exec_module(R)

VIDEO, FIRST, LAST = "task_night_right_turn_pedestrian_occlusion", 487, 670


def without_stretch(B, Dd):
    """Boxes and detections without frames FIRST..LAST (inclusive) of VIDEO."""
    keep = lambda x: ~((x.video == VIDEO) & x.frame.between(FIRST, LAST))
    return B[keep(B)], {n: d[keep(d)] for n, d in Dd.items()}


def compare(B, Dd, S):
    """The primary comparison and the three other groups, with the pre-registered rule applied for
    comparison only (an exploratory subset has no verdict of its own)."""
    a, b, t, main = "UVH-26", "COCO", S["conf"], ["visible", "partly"]
    prec = {n: DS.precision(x, t) for n, x in Dd.items()}
    near = (B.near == "near").to_numpy()
    cells = {"primary": near & B.vis.isin(main).to_numpy(), "near_visible": near & (B.vis == "visible").to_numpy(),
             "near_partly": near & (B.vis == "partly").to_numpy(), "far": ~near & B.vis.isin(main).to_numpy()}
    out = dict(precision=prec)
    for k, m in cells.items():
        r = DS.paired(B, a, b, m, t, S)
        r["rule_applied_for_comparison"] = DS.decide(r, prec[a], prec[b], S)
        out[k] = r
    return out


def main(root, out):
    cfg = load_config(os.path.join(ROOT, "configs/default.yaml"))
    S = cfg["detection_study"]
    R.check_stamp(S, out)
    stamped = json.load(open(os.path.join(out, "results.json")))
    use, _ = R.usable_videos(S, out)
    res = dict(note="Exploratory, not pre-registered (docs/v2_detection_deviations.md, deviation 1). "
                    "No verdict: the pre-registered rule is applied for comparison only.",
               left_out=dict(video=VIDEO, frames=[FIRST, LAST]))
    for z in (S["imgsz"], S["imgsz_secondary"]):
        if not all(os.path.exists(os.path.join(out, "dets", f"{n}_{z}", f"{v}.csv.gz")) for n in S["detectors"] for v in use):
            print(f"no detections at image size {z}: skipped")
            continue
        B, Dd = R.evaluate_all(S, cfg, root, out, z, use)
        kept = compare(B, Dd, S)["primary"]
        ref = stamped["primary"] if z == S["imgsz"] else stamped["secondary"][f"imgsz_{z}"]["near"]
        if any(abs(kept[k] - ref[k]) > 1e-12 for k in ("recall_a", "recall_b")) or kept["boxes"] != ref["boxes"]:
            sys.exit(f"imgsz {z}: with the stretch kept, the result differs from the stamped results.json")
        B2, D2 = without_stretch(B, Dd)
        gone = B[~B.index.isin(B2.index)]
        res[f"imgsz_{z}"] = dict(boxes_left_out=int(len(gone)),
                                 near_boxes_left_out=int(((gone.near == "near") & gone.vis.isin(["visible", "partly"])).sum()),
                                 detections_left_out={n: int(len(Dd[n]) - len(D2[n])) for n in Dd},
                                 result=compare(B2, D2, S))
        p = res[f"imgsz_{z}"]["result"]["primary"]
        print(f"imgsz {z} without the stretch: UVH-26 minus COCO {p['diff']:+.3f} over {p['videos']} videos "
              f"(stamped, with it: {ref['diff']:+.3f} over {ref['videos']})")
    R._dump(res, out, f"exploratory_without_{FIRST}-{LAST}.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.join(ROOT, "data/fasttracker"))
    ap.add_argument("--out", default=os.path.join(ROOT, "runs/v2/detstudy"))
    a = ap.parse_args()
    main(a.root, a.out)
