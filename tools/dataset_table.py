"""
tools/dataset_table.py - the dataset table of our clips (the paper's Table 1; docs/v2_paper_skeleton.md).

    python tools/dataset_table.py [--clips data/own] [--out runs/v2/dataset] [--code-only]

Reads every clip folder (<clip>_cvat.zip, clip.json and the filled-in <clip>_events.csv, as for the
tracking evaluation) and counts, per clip and in total:
  minutes, frames, boxes and tracks per label, boxes ticked scene_hidden, ignore-region boxes;
  occlusions that count and targets (a small road user hidden by a large vehicle), by the shared rules
  of tools/own_events.py, so the table counts exactly what the tracking evaluation scores and what the
  pilot tool's R counts;
  R (targets per minute) and near two-wheeler and cycle boxes, by the detection study's stamped rules.

Writes dataset.csv (one row per clip, then the total), dataset.md and dataset.json to --out. An
unfinished sheet stops it, as it stops the tracking evaluation; --code-only counts the code's own events
with Eq. 1 occluders instead, for trying it out, and every output then says so.
"""
import os, sys, json, argparse
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from p23.util import load_config                # noqa: E402
import own_events as OE                         # noqa: E402
import pilot_rate as PR                         # noqa: E402
import track_own as T                           # noqa: E402

LABEL_ORDER = ["pedestrian", "cycle", "two-wheeler", "auto-rickshaw", "e-rickshaw", "car", "lcv", "mini-bus",
               "bus", "truck", "animal", "other"]


def one_clip(clips, name, S, code_only=False):
    seq, ev, counts = T.load(clips, name, code_only)
    lab = seq.gt_all.cls.map(seq.class_names)
    minutes = seq.n_frames / seq.fps / 60
    G = PR.near_boxes(seq, S)
    row = dict(clip=name, minutes=round(minutes, 3), frames=int(seq.n_frames), fps=seq.fps,
               boxes=int(len(seq.gt_all)), tracks=int(seq.gt_all.id.nunique()),
               scene_hidden_boxes=int(seq.gt_all.scene_hidden.sum()), ignore_boxes=int(len(seq.ignore)),
               occlusions=int(len(ev)), added_by_people=int((~ev.from_code).sum()),
               targets=int(ev.target.sum()),
               near_two_wheeler_boxes=int(((G.near == "near") & G.vis.isin(["visible", "partly"])).sum()))
    row["R_per_minute"] = round(row["targets"] / minutes, 2) if minutes else None
    for l in LABEL_ORDER:
        row[f"boxes_{l}"] = int((lab == l).sum())
        row[f"tracks_{l}"] = int(seq.gt_all[lab == l].id.nunique())
    t = ev[ev.target]
    row["targets_by_hidden"] = {k: int(v) for k, v in t.hidden.value_counts().items()}
    row["targets_by_occluder"] = {k: int(v) for k, v in t.occluder_label.value_counts().items()}
    return row


def total(rows):
    tot = {"clip": "total"}
    for k in rows[0]:
        if k == "clip" or k == "fps":
            continue
        v = [r[k] for r in rows]
        if isinstance(v[0], dict):
            tot[k] = {}
            for d in v:
                for a, b in d.items():
                    tot[k][a] = tot[k].get(a, 0) + b
        elif k != "R_per_minute":
            tot[k] = round(sum(v), 3) if isinstance(v[0], float) else sum(v)
    tot["fps"] = sorted({r["fps"] for r in rows})
    tot["R_per_minute"] = round(tot["targets"] / tot["minutes"], 2) if tot["minutes"] else None
    tot["clips_with_50_near"] = sum(r["near_two_wheeler_boxes"] >= 50 for r in rows)
    return tot


def markdown(rows, tot, note):
    head = ["Clip", "Minutes", "Frames", "Tracks", "Boxes", "Occlusions", "Targets", "R per minute",
            "Near two-wheeler and cycle boxes"]
    L = [f"Made by `tools/dataset_table.py`. Occlusions from {note}.", "",
         "| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    for r in rows + [tot]:
        L.append("| " + " | ".join(str(x) for x in (r["clip"], r["minutes"], r["frames"], r["tracks"], r["boxes"],
                                                     r["occlusions"], r["targets"], r["R_per_minute"],
                                                     r["near_two_wheeler_boxes"])) + " |")
    L += ["", f"Clips with at least 50 near two-wheeler and cycle boxes (the detection study's minimum): "
              f"{tot['clips_with_50_near']}.", "",
          "| Label | Tracks | Boxes |", "|---|---|---|"]
    L += [f"| {l} | {tot[f'tracks_{l}']} | {tot[f'boxes_{l}']} |" for l in LABEL_ORDER]
    say = lambda d: ", ".join(f"{k} {v}" for k, v in sorted(d.items())) or "none"
    L += ["", f"Targets by hidden object: {say(tot['targets_by_hidden'])}. By occluder: {say(tot['targets_by_occluder'])}."]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="The dataset table of our clips.")
    ap.add_argument("--clips", default=os.path.join(ROOT, "data/own"))
    ap.add_argument("--out", default=os.path.join(ROOT, "runs/v2/dataset"))
    ap.add_argument("--code-only", action="store_true", help="no sheets: the code's events and Eq. 1 occluders")
    a = ap.parse_args(argv)
    S = load_config(os.path.join(ROOT, "configs", "default.yaml"))["detection_study"]
    names = T.clip_names(a.clips)
    if not names:
        sys.exit(f"no clip folders in {a.clips}")
    rows = [one_clip(a.clips, n, S, a.code_only) for n in names]
    tot = total(rows)
    note = "the code only (Eq. 1 events and occluders), not people's answers" if a.code_only else "the filled-in occluder sheets"
    os.makedirs(a.out, exist_ok=True)
    flat = [{k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()} for r in rows + [tot]]
    pd.DataFrame(flat).to_csv(os.path.join(a.out, "dataset.csv"), index=False)
    open(os.path.join(a.out, "dataset.md"), "w").write(markdown(rows, tot, note))
    json.dump(dict(occlusions_from=note, clips=rows, total=tot,
                   rules=dict(small=list(OE.SMALL), large=list(OE.LARGE))),
              open(os.path.join(a.out, "dataset.json"), "w"), indent=1)
    print(markdown(rows, tot, note))
    return rows, tot


if __name__ == "__main__":
    main()
