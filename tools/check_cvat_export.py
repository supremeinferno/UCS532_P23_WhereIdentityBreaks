"""
tools/check_cvat_export.py - Step 0 of docs/v2_annotation_guide.md: do CVAT's exports keep what we need?

Export the 20-frame test task twice ("Save images" unticked) and give both files:

    python tools/check_cvat_export.py test_mot.zip test_cvat.zip

Checks:
  1. labels      the guide's 13 labels are present and spelt the same, each with the scene_hidden box
  2. tracks      both exports describe the same tracks (matched by their boxes, not their numbers)
  3. hidden      every box that is not Outside, including hidden ones, has a row in the MOT export
  4. outside     no MOT row after a track goes Outside, or the rows are flagged (flag or visibility 0)
  5. ticks       the frames with scene_hidden ticked, to compare with the frames on which you saw it ticked
  6. frames      how each export numbers its frames
  7. size        whether the export names the size of the pictures. CVAT leaves it out for tasks made from pictures,
                 like ours. The other tools then take the size from clip.json or from the frames themselves
  8. boxes       no turned box and no frame deleted in CVAT: our reader would misread both without a word
Real annotation starts only when 1-4 and 8 pass and the frames in 5 are the ones you saw ticked.
"""
import os, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from p23 import cvat as CV

TOL = 0.6       # pixels: both exports round coordinates to 2 decimals


def _match(xb, gt, d):
    """XML boxes (not Outside) joined to MOT rows at frame + d with the same box (within TOL)."""
    m = xb.assign(mframe=xb.frame + d).merge(gt, left_on="mframe", right_on="frame", suffixes=("", "_m"))
    close = ((m.x - m.x_m).abs() <= TOL) & ((m.y - m.y_m).abs() <= TOL) & \
            ((m.w - m.w_m).abs() <= TOL) & ((m.h - m.h_m).abs() <= TOL)
    return m[close]


def check(mot_path, xml_path, say=print):
    boxes, meta = CV.read_cvat_video(xml_path)
    gt, mot_labels = CV.read_mot(mot_path)
    R = {}

    missing = [l for l in CV.LABELS if l not in meta["labels"]]
    extra = sorted(set(meta["labels"]) - set(CV.LABELS))
    no_box = [l for l in CV.LABELS if l in meta["labels"] and l != "ignore_region"
              and CV.ATTRIBUTE not in meta["labels"][l]]
    R["labels"] = not missing and not extra and not no_box
    say(f"1. labels   {'PASS' if R['labels'] else 'FAIL'}: missing {missing or 'none'}, not in the guide {extra or 'none'}, "
        f"without {CV.ATTRIBUTE} {no_box or 'none'}; MOT labels.txt: {mot_labels}")

    xb = boxes[~boxes.outside]
    best = max((-1, 0, 1, 2), key=lambda d: len(_match(xb, gt, d)))
    m = _match(xb, gt, best)
    say(f"6. frames   CVAT for video: frames {xb.frame.min()}-{xb.frame.max()} (start {meta['start_frame']}, "
        f"filter '{meta['frame_filter'] or 'none'}'); MOT: frames {gt.frame.min()}-{gt.frame.max()}; "
        f"MOT frame = CVAT frame {best:+d}")

    pairs = m.groupby(["track", "id"]).size().reset_index(name="n")
    pick = pairs.sort_values("n", ascending=False).drop_duplicates("track")
    one_to_one = pick.id.is_unique and len(pick) == xb.track.nunique() == gt.id.nunique()
    stray = len(pairs) - len(pick)
    R["tracks"] = bool(one_to_one and stray == 0)
    rel = sorted(set((pick.id - pick.track).tolist()))
    say(f"2. tracks   {'PASS' if R['tracks'] else 'FAIL'}: {xb.track.nunique()} tracks in CVAT for video, "
        f"{gt.id.nunique()} IDs in MOT; MOT ID = CVAT track ID + {rel if len(rel) != 1 else rel[0]}"
        + (f"; {stray} boxes matched a second ID" if stray else ""))

    idmap = dict(zip(pick.track, pick.id))
    want = xb.assign(id=xb.track.map(idmap))
    got = _match(xb, gt, best)
    got = got[got.id == got.track.map(idmap)]
    lost = want.merge(got[["track", "frame"]].drop_duplicates(), on=["track", "frame"], how="left", indicator=True)
    lost = lost[lost._merge == "left_only"]
    R["hidden"] = lost.empty
    occl = int(xb.occluded.sum())
    say(f"3. hidden   {'PASS' if R['hidden'] else 'FAIL'}: {len(xb) - len(lost)} of {len(xb)} boxes have a MOT row "
        f"({occl} boxes marked Occluded)" + ("" if lost.empty else
        "; missing: " + ", ".join(f"track {t} frame {f}" for t, f in lost[["track", "frame"]].values[:10])))

    after = []
    for t, x in boxes.groupby("track"):
        out = x[x.outside]
        if out.empty or t not in idmap:
            continue
        f_out = out.frame.min()
        back = x[(~x.outside) & (x.frame > f_out)]
        end = back.frame.min() if len(back) else np.inf
        rows = gt[(gt.id == idmap[t]) & (gt.frame >= f_out + best) & (gt.frame < end + best)]
        unflagged = rows[(rows.flag != 0) & (rows.vis != 0)]
        after.append((t, f_out, len(rows), len(unflagged)))
    R["outside"] = all(u == 0 for _, _, _, u in after) and len(after) > 0
    say(f"4. outside  {'PASS' if R['outside'] else 'FAIL'}: " + ("; ".join(
        f"track {t} Outside from CVAT frame {f}: {n} MOT rows after it, {u} not flagged" for t, f, n, u in after)
        or "no track was marked Outside; mark one and export again"))

    ticks = boxes[boxes.scene_hidden == True]          # noqa: E712 (None means no attribute)
    R["ticks"] = {int(t): sorted(int(f) for f in x.frame) for t, x in ticks.groupby("track")}
    say(f"5. ticks    {CV.ATTRIBUTE} is ticked on (CVAT track: CVAT frames) {R['ticks'] or 'no frame'}. "
        "Compare with the frames on which you saw it ticked.")
    R["size"] = (meta["width"], meta["height"]) if meta["width"] and meta["height"] else None
    say("7. size     " + (f"the export says {meta['width']}x{meta['height']}" if R["size"] else
                          "no picture size in the export, which is normal for a task made from pictures"))
    bad = CV.export_problems(xml_path)
    R["boxes"] = not bad
    say(f"8. boxes    {'FAIL: ' + '; '.join(bad) if bad else 'PASS: no turned box, no deleted frame'}")
    R["frame_shift"] = best
    R["pass"] = bool(R["labels"] and R["tracks"] and R["hidden"] and R["outside"] and R["boxes"])
    say("Step 0: " + ("PASS for 1-4 and 8. Confirm 5 by eye, then start annotating." if R["pass"]
                      else "FAIL. Solve this before annotating."))
    return R


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(0 if check(sys.argv[1], sys.argv[2])["pass"] else 1)
