"""
tools/pilot_rate.py - what the pilot clip says about the size of the dataset (docs/v2_annotation_guide.md,
Step 2, and the detection study's pre-registration, Section 11).

From the pilot's "CVAT for video 1.1" export, and its filled-in occluder sheet if there is one:

  R       small road users (pedestrian, cycle, two-wheeler) hidden behind a large vehicle (bus, truck,
          mini-bus), per minute of video, with a 95% Poisson interval, counted by tools/own_events.py. With a filled-in sheet, it counts the
          occlusions people confirmed, with the occluder they named. Without one, it counts the code's own
          events and Eq. 1 occluders, as a rough first look. Video needed for about 150 such events: 150 / R.
  near    two-wheeler and cycle boxes near a bus, truck or mini-bus and visible or partly hidden, per minute,
          by the detection study's stamped rules (p23/detstudy.py). A clip needs 50 of them to count in the
          confirmatory test, and the test needs at least 6 such clips (10 planned).
  hours   with --hours (person-hours spent on this clip, from the time log): person-hours per minute of
          video, and what the video needed for R would take.

    python tools/pilot_rate.py <clip>_cvat.zip --clip <clip> [--sheet <clip>_events.csv] [--hours 6.5] [--json out.json]

The Poisson interval treats events as independent. They are not quite (one junction, one stretch of
time), so read it as a rough guide.
"""
import os, sys, json, argparse
import pandas as pd
from scipy.stats import chi2

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from p23 import detstudy as DS                  # noqa: E402
from p23.util import load_config                # noqa: E402
import occluder_sheet as OS                     # noqa: E402
import own_events as OE                         # noqa: E402

EVENTS_NEEDED, NEAR_PER_CLIP, CLIPS_MIN, CLIPS_PLANNED = 150, 50, 6, 10


def poisson_ci(n, alpha=0.05):
    """Exact 95% interval of a Poisson count n."""
    return (chi2.ppf(alpha / 2, 2 * n) / 2 if n > 0 else 0.0), chi2.ppf(1 - alpha / 2, 2 * n + 2) / 2


def near_boxes(seq, S):
    """The detection study's table of ground-truth two-wheeler boxes (no detections), with its groups."""
    none = pd.DataFrame(columns=["frame", "x", "y", "w", "h", "conf", "cls"]).astype({"conf": float, "cls": str})
    G, _ = DS.evaluate(seq, none, S["datasets"]["own"], {"tw": [], "person": []}, S)
    return DS.add_cells(G, S)


def report(cvat, clip, fps=10.0, sheet=None, hours=None):
    S = load_config(os.path.join(ROOT, "configs", "default.yaml"))["detection_study"]
    seq, meta = OS.load_clip(cvat, clip, fps)
    minutes = seq.n_frames / fps / 60
    ev, counts = OE.occlusions(seq, sheet, meta["export"])
    if counts["other_export"]:                          # leaving them out would make R too small
        sys.exit(f"{clip}: {OE.problems(dict(other_export=counts['other_export']))[0]}. Nothing was counted.")
    n = int(ev.target.sum())
    lo, hi = poisson_ci(n)
    R = n / minutes
    G = near_boxes(seq, S)
    near = int(((G.near == "near") & G.vis.isin(["visible", "partly"])).sum())
    per_min = near / minutes
    out = dict(clip=clip, minutes=round(minutes, 3), frames=int(seq.n_frames), fps=fps,
               source="occluder sheet (people's answers)" if sheet else "code only (Eq. 1 events and occluders)",
               sheet_rows_without_verdict=counts["no_verdict"], sheet_rows_unreadable=counts["unreadable"],
               sheet_problems=OE.problems(counts),
               occlusions=int(len(ev)), target_occlusions=n,
               targets_by_occluder={k: int(v) for k, v in ev[ev.target].occluder_label.value_counts().items()},
               R_per_minute=round(R, 2), R_95=[round(lo / minutes, 2), round(hi / minutes, 2)],
               minutes_for_150=round(EVENTS_NEEDED / R, 1) if n else None,
               minutes_for_150_range=[round(EVENTS_NEEDED / (hi / minutes), 1), round(EVENTS_NEEDED / (lo / minutes), 1) if lo else None],
               near_boxes=near, near_boxes_per_minute=round(per_min, 1),
               minutes_per_clip_for_50_near=round(NEAR_PER_CLIP / per_min, 2) if near else None)
    if hours is not None:
        out["person_hours"] = hours
        out["person_hours_per_minute"] = round(hours / minutes, 1)
        out["person_hours_for_150"] = round(hours / minutes * EVENTS_NEEDED / R, 0) if n else None
    return out


def show(r):
    lines = [f"{r['clip']}: {r['minutes']} min of video ({r['frames']} frames at {r['fps']:g} fps); counts from the {r['source']}",
             f"  small road users hidden behind a bus, truck or mini-bus: {r['target_occlusions']} of {r['occlusions']} occlusions "
             f"{r['targets_by_occluder']}",
             f"  R = {r['R_per_minute']} a minute (95% {r['R_95'][0]}-{r['R_95'][1]}); video for about 150: "
             + (f"{r['minutes_for_150']} min ({r['minutes_for_150_range'][0]}-{r['minutes_for_150_range'][1]})"
                if r["minutes_for_150"] is not None else "cannot say: no such occlusion in this clip"),
             f"  near two-wheeler and cycle boxes (detection study): {r['near_boxes']}, {r['near_boxes_per_minute']} a minute; "
             + (f"a clip needs about {r['minutes_per_clip_for_50_near']} min to reach 50; the test needs at least "
                f"{CLIPS_MIN} such clips ({CLIPS_PLANNED} planned)" if r["minutes_per_clip_for_50_near"] else "none in this clip")]
    for p in r["sheet_problems"]:
        lines.append(f"  note, not counted: {p}")
    if "person_hours" in r:
        lines.append(f"  annotation: {r['person_hours_per_minute']} person-hours per minute of video"
                     + (f"; about {r['person_hours_for_150']:.0f} person-hours for the video R asks for"
                        if r["person_hours_for_150"] is not None else ""))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cvat", help="<clip>_cvat.zip (CVAT for video 1.1) or its annotations.xml")
    ap.add_argument("--clip", required=True)
    ap.add_argument("--sheet", help="<clip>_events.csv with the verdict and occluder_id columns filled in")
    ap.add_argument("--hours", type=float, help="person-hours spent annotating this clip (time log)")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--json", help="also write the numbers to this file")
    a = ap.parse_args(argv)
    r = report(a.cvat, a.clip, a.fps, a.sheet, a.hours)
    print(show(r))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(r, f, indent=1)
    return r


if __name__ == "__main__":
    main()
