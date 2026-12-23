"""
tools/agreement.py - the annotation guide's agreement checks (docs/v2_annotation_guide.md, Step 8).

boxes      Blind second annotation. Annotator B's export is scored against annotator A's, with A as the
           ground truth: HOTA, DetA, AssA, MOTA and IDF1 from the official TrackEval, as for the trackers.
           Boxes matched at IoU >= 0.5 are also compared on their label and their scene_hidden tick.

           python tools/agreement.py boxes A_cvat.zip B_cvat.zip --clip OWN-CLIP-01 [--frames 301-600]

occluders  Occluder agreement. Two people's filled-in occluder sheets for the same occlusions are compared
           on the verdict, on the occluder (its ID, and its label), and each person against the code's
           occluder (Eq. 1: the box hiding the object most at its most-hidden frame, or 'scene' when no
           box hides it by half or more).

           python tools/agreement.py occluders A_events.csv B_events.csv --cvat A_cvat.zip --clip OWN-CLIP-01

           Both sheets must have been made from the export given with --cvat: the same track number can mean another
           object in another export.

Both print the numbers and write them to a JSON file (--out). Shares come with Wilson 95% intervals over
independent units (objects or occlusions, not boxes: boxes of one object are not independent). Cohen's
kappa comes with a bootstrap 95% interval over the same units (10,000 resamples, seed 0).
"""
import os, sys, re, json, argparse, tempfile, shutil
from collections import Counter
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from p23 import core as C                     # noqa: E402
from p23 import cvat as CV                    # noqa: E402
import occluder_sheet as OS                   # noqa: E402

N_BOOT, SEED = 10000, 0
VERDICTS = ("occlusion", "not hidden", "box error")


# ----------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------
def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def share(k, n):
    """k of n independent units agree, with a Wilson 95% interval."""
    return dict(agree=int(k), n=int(n), share=(k / n if n else float("nan")), ci95=wilson(k, n))


def plain(k, n):
    """k of n boxes agree. No interval: boxes of one object are not independent."""
    return dict(agree=int(k), n=int(n), share=(k / n if n else float("nan")))


def kappa(a, b):
    """Cohen's kappa of two equal-length label lists; NaN when chance agreement is 1 (one label only)."""
    a, b = list(a), list(b)
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in set(ca) | set(cb)) / (n * n)
    return float("nan") if pe >= 1 else (po - pe) / (1 - pe)


def kappa_ci(units, n_boot=N_BOOT, seed=SEED):
    """Bootstrap 95% interval of kappa, resampling units; units = list of (labels_a, labels_b) lists."""
    if len(units) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    ks = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(units), len(units))
        a = [x for i in pick for x in units[i][0]]
        b = [x for i in pick for x in units[i][1]]
        k = kappa(a, b)
        if not np.isnan(k):
            ks.append(k)
    return [float(x) for x in np.percentile(ks, [2.5, 97.5])] if ks else [float("nan"), float("nan")]


# ----------------------------------------------------------------------------
# boxes: blind second annotation
# ----------------------------------------------------------------------------
def _load(path, clip, fps):
    return CV.to_sequence(*OS.read_export(path, clip), clip, fps)


def _restrict(seq, lo, hi):
    for name in ("gt", "gt_all"):
        g = getattr(seq, name)
        setattr(seq, name, g[(g.frame >= lo) & (g.frame <= hi)].reset_index(drop=True))
    if seq.ignore is not None and len(seq.ignore):
        seq.ignore = seq.ignore[(seq.ignore.frame >= lo) & (seq.ignore.frame <= hi)].reset_index(drop=True)


def _trackeval(ext):
    te = os.path.abspath(os.path.join(ext, "TrackEval"))
    if not os.path.isdir(te):
        raise SystemExit(f"TrackEval not found in {te}. Run once: python -c \"from p23 import core; "
                         f"core.setup_public_code('{ext}')\" (it fetches the pinned commit).")
    if te not in sys.path:
        sys.path.insert(0, te)


def box_agreement(a_path, b_path, clip, frames=None, b_offset=0, fps=10.0, ext="data/ext"):
    A, B = _load(a_path, clip, fps), _load(b_path, clip, fps)
    for g in (B.gt, B.gt_all):
        g["frame"] += int(b_offset)
    if frames is None:
        if not len(B.gt):
            raise SystemExit("annotator B's export has no boxes")
        frames = (int(B.gt.frame.min()), int(B.gt.frame.max()))
    lo, hi = frames
    _restrict(A, lo, hi); _restrict(B, lo, hi)
    A.n_frames = max(int(A.n_frames), hi)
    trk = C.gt_as_tracker(B)

    _trackeval(ext)
    root = tempfile.mkdtemp(prefix="p23_agreement_")
    try:
        C.write_gt_for_trackeval(A, root)
        C.write_tracks_for_trackeval(trk, A, "annotator_B", root)
        sc = C.trackeval_scores([A], ["annotator_B"], root)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    r = sc[sc.seq == clip].iloc[0]
    te = {k: (float(r[k]) if k in ("HOTA", "DetA", "AssA", "MOTA", "IDF1") else int(r[k]))
          for k in ("HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW", "FP", "FN", "GT")}

    # boxes in A's ignore regions are left out, as TrackEval does
    ga = A.gt[~C.in_ignore(A.gt.frame.values, A.gt[["x", "y", "w", "h"]].values, A.ignore)]
    trk = trk[~C.in_ignore(trk[:, 0], trk[:, 2:6], A.ignore)]
    m = C.match_frames(ga, trk, 0.5)
    la = {(int(f), int(i)): (int(c), bool(s)) for f, i, c, s in zip(ga.frame, ga.id, ga.cls, ga.scene_hidden)}
    lb = {(int(f), int(i)): (int(c), bool(s)) for f, i, c, s in zip(B.gt.frame, B.gt.id, B.gt.cls, B.gt.scene_hidden)}
    name = lambda c: A.class_names.get(c, str(c))
    per_obj = {}
    for f, d in m.items():
        for ia, ib in d.items():
            (ca, sa), (cb, sb) = la[(f, ia)], lb[(f, ib)]
            per_obj.setdefault(ia, []).append((ca, cb, sa, sb))
    # label: per object of A, the label B gave most often to its matched boxes
    obj_same, conf = 0, Counter()
    for ia, rows in per_obj.items():
        cb = Counter(x[1] for x in rows).most_common(1)[0][0]
        obj_same += cb == rows[0][0]
        if cb != rows[0][0]:
            conf[(name(rows[0][0]), name(cb))] += 1
    boxes = [x for rows in per_obj.values() for x in rows]
    units = [([x[2] for x in rows], [x[3] for x in rows]) for rows in per_obj.values()]
    sa_all = [x[2] for x in boxes]; sb_all = [x[3] for x in boxes]
    counts = Counter(("A" if a else "-") + ("B" if b else "-") for a, b in zip(sa_all, sb_all))
    return dict(
        clip=clip, frames=[lo, hi], b_offset=int(b_offset),
        objects=dict(A=int(ga.id.nunique()), B=int(len(np.unique(trk[:, 1])))), boxes=dict(A=len(ga), B=len(trk)),
        trackeval=te,
        matched_boxes=len(boxes), matched_objects_of_A=len(per_obj),
        label_same_per_object=share(obj_same, len(per_obj)),
        label_same_per_box=plain(sum(x[0] == x[1] for x in boxes), len(boxes)),
        label_differences=[dict(A=a, B=b, objects=n) for (a, b), n in conf.most_common()],
        scene_hidden=dict(per_box=plain(sum(a == b for a, b in zip(sa_all, sb_all)), len(boxes)),
                          kappa=kappa(sa_all, sb_all), kappa_ci95=kappa_ci(units),
                          counts={"both": counts["AB"], "A only": counts["A-"], "B only": counts["-B"],
                                  "neither": counts["--"]}))


# ----------------------------------------------------------------------------
# occluders: two filled-in occluder sheets
# ----------------------------------------------------------------------------
def norm(x):
    x = re.sub(r"\s+", " ", (x or "").strip().lower())
    if re.fullmatch(r"\d+(\.0+)?", x):
        x = str(int(float(x)))
    return x


def code_occluders(seq):
    """Eq. 1's occluder of every event: the box hiding the object most at its most-hidden frame, or
    'scene' when no box hides it by half or more (hidden by the scene_hidden tick or a missing box)."""
    out = {}
    for e in OS.find_events(seq):
        tr = seq.gt[(seq.gt.id == e["track"]) & (seq.gt.frame >= e["first_frame"]) & (seq.gt.frame <= e["last_frame"])]
        if len(tr) == 0 or tr.occ.max() < OS.THR:
            occ = "scene"
        else:
            occ = str(int(tr.occluder.values[int(np.argmax(tr.occ.values))]))
        out[(str(e["track"]), str(e["first_frame"]), str(e["last_frame"]))] = occ
    return out


def occluder_agreement(a_csv, b_csv, cvat, clip, fps=10.0):
    A, B = OS.read_sheet(a_csv), OS.read_sheet(b_csv)
    seq, meta = OS.load_clip(cvat, clip, fps)
    for p, rows in ((a_csv, A), (b_csv, B)):
        other = sum(not OS.from_export(r, meta["export"]) for r in rows)
        if other:
            sys.exit(f"{p}: {other} of {len(rows)} rows were not made from {cvat}, so their track numbers can mean other "
                     "objects. Give --cvat the export that both sheets were made from.")
        empty = sum(norm(r.get("verdict")) == "occlusion" and not norm(r.get("occluder_id")) for r in rows)
        if empty:                                      # two empty cells would count as the same answer
            sys.exit(f"{p}: {empty} 'occlusion' rows name no occluder (write 'unknown' if nobody can tell).")
    ka, kb = {}, {}
    for r in A:
        ka.setdefault(OS._key(r), r)
    for r in B:
        kb.setdefault(OS._key(r), r)
    keys = [k for k in ka if k in kb and norm(ka[k].get("verdict")) and norm(kb[k].get("verdict"))]
    label = {}
    for i, c in zip(seq.gt_all.id, seq.gt_all.cls):
        label.setdefault(str(int(i)), seq.class_names.get(int(c), str(c)))
    code = code_occluders(seq)

    def lab(x):
        return x if x in ("scene", "unknown") else label.get(x, "not an ID in the export")

    va = [norm(ka[k]["verdict"]) for k in keys]; vb = [norm(kb[k]["verdict"]) for k in keys]
    both = [k for k, x, y in zip(keys, va, vb) if x == y == "occlusion"]
    oa = [norm(ka[k].get("occluder_id")) for k in both]; ob = [norm(kb[k].get("occluder_id")) for k in both]
    out = dict(
        clip=clip, rows=dict(A=len(A), B=len(B), compared=len(keys)),
        unexpected_verdicts=sorted(set(va + vb) - set(VERDICTS)),
        verdict=dict(same=share(sum(x == y for x, y in zip(va, vb)), len(keys)), kappa=kappa(va, vb),
                     kappa_ci95=kappa_ci([([x], [y]) for x, y in zip(va, vb)]),
                     table={f"{x} / {y}": n for (x, y), n in sorted(Counter(zip(va, vb)).items())}),
        occluder_id=dict(same=share(sum(x == y for x, y in zip(oa, ob)), len(both)),
                         differences=[dict(event=ka[k].get("event", ""), A=x, B=y)
                                      for k, x, y in zip(both, oa, ob) if x != y]),
        occluder_label=dict(same=share(sum(lab(x) == lab(y) for x, y in zip(oa, ob)), len(both)),
                            kappa=kappa([lab(x) for x in oa], [lab(y) for y in ob]),
                            kappa_ci95=kappa_ci([([lab(x)], [lab(y)]) for x, y in zip(oa, ob)])),
        versus_code={})
    for who, rows in (("A", ka), ("B", kb)):
        ks = [k for k in keys if norm(rows[k]["verdict"]) == "occlusion"]
        ks_in = [k for k in ks if k in code]
        ans = [norm(rows[k].get("occluder_id")) for k in ks_in]
        out["versus_code"][who] = dict(
            same=share(sum(x == code[k] for k, x in zip(ks_in, ans)), len(ks_in)),
            same_label=share(sum(lab(x) == lab(code[k]) for k, x in zip(ks_in, ans)), len(ks_in)),
            unknown=sum(x == "unknown" for x in ans), not_in_export=len(ks) - len(ks_in))
    return out


# ----------------------------------------------------------------------------
def _fmt_share(s):
    return f"{100 * s['share']:.1f}% ({s['agree']}/{s['n']}; 95% CI {100 * s['ci95'][0]:.1f}-{100 * s['ci95'][1]:.1f})"


def _fmt_kappa(k, ci):
    return ("undefined (one label only)" if np.isnan(k) else
            f"{k:.2f} (95% CI {ci[0]:.2f} to {ci[1]:.2f})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("boxes", help="blind second annotation, B scored against A")
    b.add_argument("a"); b.add_argument("b")
    b.add_argument("--clip", required=True)
    b.add_argument("--frames", help="our frame range to compare, e.g. 301-600 (default: B's first to last box)")
    b.add_argument("--b-offset", type=int, default=0, help="add this to B's frames (B's task started later)")
    b.add_argument("--fps", type=float, default=10.0)
    b.add_argument("--ext", default=os.path.join(ROOT, "data", "ext"))
    b.add_argument("--out", default="agreement_boxes.json")
    o = sub.add_parser("occluders", help="two filled-in occluder sheets")
    o.add_argument("a"); o.add_argument("b")
    o.add_argument("--cvat", required=True, help="the export the sheet was made from (annotator A's)")
    o.add_argument("--clip", required=True)
    o.add_argument("--fps", type=float, default=10.0)
    o.add_argument("--out", default="agreement_occluders.json")
    a = ap.parse_args(argv)
    if a.cmd == "boxes":
        fr = tuple(int(x) for x in a.frames.split("-")) if a.frames else None
        r = box_agreement(a.a, a.b, a.clip, fr, a.b_offset, a.fps, a.ext)
        t = r["trackeval"]
        print(f"{a.clip}, frames {r['frames'][0]}-{r['frames'][1]}: B against A (A = ground truth)")
        print(f"  HOTA {t['HOTA']:.1f}  DetA {t['DetA']:.1f}  AssA {t['AssA']:.1f}  MOTA {t['MOTA']:.1f}  "
              f"IDF1 {t['IDF1']:.1f}  IDSW {t['IDSW']}  FP {t['FP']}  FN {t['FN']}")
        print(f"  same label, per object: {_fmt_share(r['label_same_per_object'])}")
        for d in r["label_differences"][:10]:
            print(f"    A {d['A']} / B {d['B']}: {d['objects']} objects")
        s = r["scene_hidden"]
        print(f"  scene_hidden on matched boxes: kappa {_fmt_kappa(s['kappa'], s['kappa_ci95'])}; {s['counts']}")
    else:
        r = occluder_agreement(a.a, a.b, a.cvat, a.clip, a.fps)
        print(f"{a.clip}: {r['rows']['compared']} occlusions answered by both")
        print(f"  verdict: same {_fmt_share(r['verdict']['same'])}; "
              f"kappa {_fmt_kappa(r['verdict']['kappa'], r['verdict']['kappa_ci95'])}")
        print(f"  occluder ID (both said occlusion): same {_fmt_share(r['occluder_id']['same'])}")
        print(f"  occluder label: same {_fmt_share(r['occluder_label']['same'])}; "
              f"kappa {_fmt_kappa(r['occluder_label']['kappa'], r['occluder_label']['kappa_ci95'])}")
        for who, v in r["versus_code"].items():
            print(f"  {who} against Eq. 1: same ID {_fmt_share(v['same'])}; same label {_fmt_share(v['same_label'])}"
                  f"; 'unknown' {v['unknown']}")
        if r["unexpected_verdicts"]:
            print(f"  note: verdicts outside the guide's three: {r['unexpected_verdicts']}")
    with open(a.out, "w") as f:
        json.dump(r, f, indent=1, default=float)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
