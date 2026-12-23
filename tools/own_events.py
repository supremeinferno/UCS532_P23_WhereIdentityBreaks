"""
tools/own_events.py - the occlusions of one of our clips that count, and which of them are targets
(docs/v2_protocol_own_clips.md, Sections 3-4).

One function, shared by the pilot tool (R), the dataset table and the tracking evaluation, so that the
three can never count differently. The events are the occluder sheet's (tools/occluder_sheet.py), and
people's answers on the filled-in sheet decide which count and what hid them.
"""
import os, re, sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p23 import core as C                       # noqa: E402
import occluder_sheet as OS                     # noqa: E402
from agreement import norm, code_occluders      # noqa: E402

SMALL, LARGE = ("pedestrian", "cycle", "two-wheeler"), ("bus", "truck", "mini-bus")
NOT_AN_ID = "not an ID in the export"
COLUMNS = ["track", "first", "last", "occluder", "from_code", "hidden", "occluder_label", "target"]


def labels(seq):
    """Our track ID -> its label."""
    out = {}
    for i, c in zip(seq.gt_all.id, seq.gt_all.cls):
        out.setdefault(int(i), seq.class_names.get(int(c), str(c)))
    return out


def occlusions(seq, sheet=None, export=None):
    """The occlusions that count: one row each, with track, first and last frame (our numbering), the
    occluder (an ID, 'scene' or 'unknown'), whether the code's list has it (from_code), the hidden and
    occluder labels, and whether it is a target (a small road user hidden by a large vehicle).

    seq    from occluder_sheet.load_clip (scene_hidden counts as hidden, Eq. 1 added)
    sheet  the filled-in <clip>_events.csv, or None for the code's own events and Eq. 1 occluders
    export the code of the export seq came from (load_clip's meta["export"]): rows whose numbers belong to another
           export do not count, because the same number can mean another object there

    Also returns counts of the sheet rows that do not count, and why:
      other_export   a row not made from this export, or without its export's code (rows people added need none);
      no_verdict, box_error, not_hidden, other_verdict (a word the guide does not use);
      unreadable     an 'occlusion' row without a track or frame number;
      no_occluder    an 'occlusion' row that names no occluder ('unknown' is an answer, an empty cell is not);
      unknown_id     a track or occluder ID that is not in the export;
      missing        events on the code's current list with no row on the sheet;
      duplicate      a second row for the same event (the first one counts);
      stale          a row with an event number (E001...) that matches no current event: left over from an
                     earlier export, kept at the end by the sheet tool for people to check;
      overlap        a row people added (no event number) whose frames overlap another counted row of the
                     same object;
      in_ignore_region  a row people added whose object enters an ignore region during it: dropped, as the
                     code drops its own such events.
    """
    lab = labels(seq)
    code = {(int(e["track"]), int(e["first_frame"]), int(e["last_frame"])) for e in OS.find_events(seq)}
    n = dict(other_export=0, no_verdict=0, box_error=0, not_hidden=0, other_verdict=0, unreadable=0, no_occluder=0,
             unknown_id=0, missing=0, duplicate=0, stale=0, overlap=0, in_ignore_region=0)
    rows = []
    if sheet is None:
        guess = code_occluders(seq)
        for t, f0, f1 in sorted(code, key=lambda k: (k[1], k[0])):
            rows.append(dict(track=t, first=f0, last=f1, occluder=guess.get((str(t), str(f0), str(f1)), "scene"),
                             from_code=True))
    else:
        seen = set()
        for r in OS.read_sheet(sheet):
            if export and not OS.from_export(r, export):
                n["other_export"] += 1
                continue
            v = norm(r.get("verdict"))
            t, f0, f1 = (norm(r.get(k)) for k in ("track", "first_frame", "last_frame"))
            readable = t.isdigit() and f0.isdigit() and f1.isdigit()
            key = (int(t), int(f0), int(f1)) if readable else None
            if key in code:
                if key in seen:
                    n["duplicate"] += 1
                    continue
                seen.add(key)
            elif re.fullmatch(r"E\d+", (r.get("event") or "").strip()):
                n["stale"] += 1
                continue
            if v != "occlusion":
                n[{"": "no_verdict", "box error": "box_error", "not hidden": "not_hidden"}.get(v, "other_verdict")] += 1
                continue
            if not readable:
                n["unreadable"] += 1
                continue
            if not norm(r.get("occluder_id")):
                n["no_occluder"] += 1
                continue
            rows.append(dict(track=key[0], first=key[1], last=key[2], occluder=norm(r["occluder_id"]),
                             from_code=key in code))
        n["missing"] = len(code - seen)
    df = pd.DataFrame(rows, columns=["track", "first", "last", "occluder", "from_code"])
    drop = []
    for i, r in df.iterrows():
        if r.from_code:
            continue
        same = df[(df.track == r.track) & (df.index != i)]
        if ((same["first"] <= r["last"]) & (same["last"] >= r["first"])).any():
            n["overlap"] += 1; drop.append(i)
        elif _touches_ignore(seq, r.track, r["first"], r["last"]):
            n["in_ignore_region"] += 1; drop.append(i)
    df = df.drop(index=drop).reset_index(drop=True)
    df["from_code"] = df.from_code.astype(bool)
    df["hidden"] = df.track.map(lambda t: lab.get(int(t), NOT_AN_ID))
    df["occluder_label"] = df.occluder.map(lambda o: lab.get(int(o), NOT_AN_ID) if o.isdigit() else o)
    n["unknown_id"] = int(((df.hidden == NOT_AN_ID) | (df.occluder_label == NOT_AN_ID)).sum())
    df["target"] = df.hidden.isin(SMALL) & df.occluder_label.isin(LARGE)
    return df[COLUMNS], n


def _touches_ignore(seq, track, first, last):
    tr = seq.gt[(seq.gt.id == int(track)) & (seq.gt.frame >= int(first)) & (seq.gt.frame <= int(last))]
    return bool(len(tr)) and bool(C.in_ignore(tr.frame.values, tr[["x", "y", "w", "h"]].values, seq.ignore).any())


def problems(counts):
    """What stops the tracking evaluation (docs/v2_protocol_own_clips.md, Section 3): every sheet row
    must come from this export and have a verdict the guide uses, no box error may remain, every occlusion
    must name its occluder, and every number must be readable."""
    words = dict(other_export="rows not made from this export, so their track numbers can mean other objects "
                              "(run tools/occluder_sheet.py on this export again)",
                 no_verdict="rows without a verdict", box_error="rows marked 'box error'",
                 other_verdict="rows with a verdict the guide does not use",
                 unreadable="'occlusion' rows without a track or frame number",
                 no_occluder="'occlusion' rows that name no occluder (write 'unknown' if nobody can tell)",
                 unknown_id="rows naming an ID that is not in the export",
                 missing="occlusions on the code's current list with no row on the sheet (regenerate the sheet)",
                 duplicate="duplicated rows",
                 stale="rows left over from an earlier export (check them, then delete them or re-add them by hand)",
                 overlap="added rows that overlap another row of the same object")
    return [f"{counts[k]} {w}" for k, w in words.items() if counts.get(k)]
