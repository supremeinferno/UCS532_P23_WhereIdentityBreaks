"""
tools/picstudy_run.py - the picture test: are two-wheelers beside a bus or truck missed more often than others?

Rules: docs/v2_pictures_preregistration.md. Settings: configs/pictures.yaml. Stages, in this order:

  choose   choose the pictures from the label files and write the list; if the list is there, compare with it (no detector)
  stamp    record the sha256 of the rules, the settings, the list and the code (once, before any detector runs)
  fetch    download the pictures and check each one against the list
  detect   run the detectors on every picture and keep every box
  analyse  the analysis of the rules (once)

    python tools/picstudy_run.py choose
    python tools/picstudy_run.py stamp
    python tools/picstudy_run.py fetch
    python tools/picstudy_run.py detect
    python tools/picstudy_run.py analyse

A rehearsal uses another list of pictures and another folder: --list PATH --out FOLDER. It refuses pictures of the test.
"""
import os, sys, json, time, platform, argparse, http.client, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from p23 import data as D, detstudy as DS, picstudy as PS       # noqa: E402
from p23.util import load_config, dump                          # noqa: E402
import detstudy_run as R1                                       # noqa: E402  (locked: its stamp and its check of the weights)

STAMPED = ["docs/v2_pictures_preregistration.md", "configs/pictures.yaml", "configs/pictures_list.csv", "p23/picstudy.py",
           "tools/picstudy_run.py", "tools/test_picstudy.py"]
HUB = "https://huggingface.co"
STORE = os.path.join(ROOT, "data", "pictures")                  # never committed


# ----------------------------------------------------------------------------
# files
# ----------------------------------------------------------------------------
def ask(url, data=None, to=None):
    """The answer of a web address, or with `to` its bytes written to that file. A lost connection is tried again."""
    head = {"User-Agent": "research-script", **({"Content-Type": "application/json"} if data else {})}
    for wait in (5, 20, 60, 0):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=head), timeout=60) as r:
                if to is None:
                    return r.read()
                n, want = 0, r.headers.get("Content-Length")
                with open(to, "wb") as f:
                    for b in iter(lambda: r.read(1 << 20), b""):
                        n += f.write(b)
                if want and n != int(want):
                    raise ConnectionError(f"{url}: only {n} of {want} bytes arrived")
                return None
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError) as e:
            if not wait or getattr(e, "code", 500) in (400, 401, 403, 404):
                raise
            time.sleep(wait)


def get(url, path, sha):
    """Download url to path unless the right file is there already. A file with another sha256 is never kept."""
    if os.path.exists(path) and D.sha256(path) == sha:
        return False
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ask(url, to=path + ".part")
    if D.sha256(path + ".part") != sha:
        os.remove(path + ".part")
        raise ValueError(f"{url}: not the file of the rules (its sha256 is different)")
    os.replace(path + ".part", path)
    return True


def address(spec, path):
    return f"{HUB}/datasets/{spec['dataset']}/resolve/{spec['revision']}/{path}"


def labels(spec):
    """All labels of a dataset: ({picture: boxes}, {picture: path})."""
    boxes, where = {}, {}
    for path, sha in spec["labels"].items():
        local = os.path.join(STORE, spec["dataset"].split("/")[1], path)
        get(address(spec, path), local, sha)
        b, w = PS.read_labels(local)
        boxes.update(b); where.update(w)
    return boxes, where


def describe(spec, paths):
    """Size and sha256 of files of the dataset, as the site lists them. Nothing is downloaded."""
    out = {}
    for i in range(0, len(paths), 500):
        body = json.dumps({"paths": paths[i:i + 500], "expand": False}).encode()
        found = json.loads(ask(f"{HUB}/api/datasets/{spec['dataset']}/paths-info/{spec['revision']}", data=body))
        out.update({x["path"]: (x["size"], x["lfs"]["oid"]) for x in found})
    if set(out) != set(paths):
        raise ValueError(f"{len(set(paths) - set(out))} pictures are not in the dataset")
    return out


# ----------------------------------------------------------------------------
# choose, stamp
# ----------------------------------------------------------------------------
def choose(S, P, path):
    val, where = labels(P["test"])
    names, groups, n = PS.choose(val, labels(P["seen"])[0], S, P)
    print(json.dumps(n, indent=1))
    pics = [f"{P['test']['folder']}/{where[x]}" for x in names]
    if os.path.exists(path):
        old = pd.read_csv(path)
        if list(old.picture) != pics or list(old.group) != groups:
            sys.exit(f"{path} is a different choice")
        print(f"{path} is this choice: {len(pics)} pictures")
        return
    info = describe(P["test"], pics)
    pd.DataFrame(dict(frame=range(1, len(pics) + 1), picture=pics, group=groups, bytes=[info[p][0] for p in pics],
                      sha256=[info[p][1] for p in pics])).to_csv(path, index=False)
    print(f"{path}: {len(pics)} pictures, {sum(info[p][0] for p in pics) / 1e9:.2f} GB")


def current_hashes(S):
    return {**{p: D.sha256(os.path.join(ROOT, p)) for p in STAMPED}, **R1.current_hashes(S)}


def stamp(S, out):
    path = os.path.join(out, "prereg_hashes.txt")
    if os.path.exists(path):
        sys.exit(f"{path} exists: a stamp is written once and never replaced")
    text = "".join(f"{h}  {p}\n" for p, h in current_hashes(S).items())
    os.makedirs(out, exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    print(text)


def check_stamp(S, out):
    path = os.path.join(out, "prereg_hashes.txt")
    if not os.path.exists(path):
        sys.exit(f"no stamp at {path}: the rules must be stamped and merged first")
    with open(path) as f:
        want = {p.strip(): h for h, p in (line.split(None, 1) for line in f)}
    now = current_hashes(S)
    bad = sorted(p for p in set(want) | set(now) if want.get(p) != now.get(p))
    if bad:
        sys.exit(f"changed since the stamp: {bad}")


# ----------------------------------------------------------------------------
# fetch, detect
# ----------------------------------------------------------------------------
def local(P, picture):
    return os.path.join(STORE, P["test"]["dataset"].split("/")[1], picture)


def fetch(P, lst, jobs=6):
    t, new = time.time(), 0
    with ThreadPoolExecutor(jobs) as pool:
        for k, got in enumerate(pool.map(lambda r: get(address(P["test"], r.picture), local(P, r.picture), r.sha256), lst.itertuples()), 1):
            new += got
            if k % 200 == 0 or k == len(lst):
                print(f"{k} of {len(lst)} pictures in place, {new} downloaded, {time.time() - t:.0f} s", flush=True)


def detectors(S, P):
    """(name, settings, picture sizes) of every detector: the two of the main results, then the others."""
    both = [S["imgsz"], S["imgsz_secondary"]]
    return [(n, d, both) for n, d in S["detectors"].items()] + [(n, d, [S["imgsz"]]) for n, d in P["more_detectors"].items()]


def cache(out, name, size):
    return os.path.join(out, "dets", f"{name}_{size}.csv.gz")


def detect(S, P, lst, out, device):
    import torch, ultralytics
    from ultralytics import YOLO
    paths = [local(P, p) for p in lst.picture]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        sys.exit(f"{len(missing)} pictures are missing: run fetch first")
    for name, det, sizes in detectors(S, P):
        model = YOLO(R1.weights(det))
        for size in sizes:
            to = cache(out, name, size)
            if os.path.exists(to):
                continue
            rows, t = [], time.time()
            for i in range(0, len(paths), S["batch"]):
                res = model.predict(paths[i:i + S["batch"]], imgsz=size, conf=S["min_conf"], iou=S["nms_iou"], max_det=S["max_det"],
                                    device=device, verbose=False)
                for f, r in zip(lst.frame[i:i + S["batch"]], res):
                    for (x1, y1, x2, y2), s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                        rows.append((int(f), round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2), round(s, 4), model.names[int(c)]))
            os.makedirs(os.path.dirname(to), exist_ok=True)
            pd.DataFrame(rows, columns=["frame", *PS.BOX, "conf", "cls"]).to_csv(to + ".part.gz", index=False)
            os.replace(to + ".part.gz", to)
            print(f"{name} at {size}: {len(paths)} pictures, {len(rows)} boxes, {time.time() - t:.0f} s", flush=True)
    dump(dict(device=device, torch=torch.__version__, ultralytics=ultralytics.__version__, python=platform.python_version(),
              machine=platform.platform()), os.path.join(out, "environment.json"))


# ----------------------------------------------------------------------------
# analyse
# ----------------------------------------------------------------------------
def comparisons(B, S, P):
    """The comparisons of the rules, Section 5: {name: (pairs, width of the interval in percent)}."""
    e, r, far = S["vis_edges"][0], P["size_ratio"], ["other", "clear"]
    out = {"main": (PS.partners(B, "big", far, r, e), P["level"]),
           "in front of the bus or truck": (PS.partners(B, "big", far, r, e, True), 95.0),
           "not in front of it": (PS.partners(B, "big", far, r, e, False), 95.0),
           "partners beside another vehicle": (PS.partners(B, "big", ["other"], r, e), 95.0),
           "beside another vehicle, partners clear": (PS.partners(B, "other", ["clear"], r, e), 95.0),
           f"hidden less than {P['uncovered']:.0%}": (PS.partners(B, "big", far, r, P["uncovered"]), 95.0)}
    for x in P["size_ratio_checks"]:
        out[f"size within a factor {x}"] = (PS.partners(B, "big", far, x, e), 95.0)
    return out


def analyse(S, P, lst, out, show):
    done = os.path.join(out, "results.json")
    if os.path.exists(done):
        sys.exit(f"{done} exists: the analysis is run once")
    q = PS.to_sequence([os.path.basename(p) for p in lst.picture], labels(P["test"])[0])
    group, t = lst.group.to_numpy(), S["conf"]
    dets = {(n, size): pd.read_csv(cache(out, n, size)) for n, _, sizes in detectors(S, P) for size in sizes}
    fit = PS.labels_fit(q, dets["COCO", S["imgsz"]], S, P)
    print(f"COCO finds {fit['found']:.3f} of the {fit['boxes']} tall, uncovered cars, buses and trucks in the labels")
    if fit["found"] < P["fit"]["least"]:
        sys.exit("stopped: labels and pictures do not belong together (rules, Section 4)")
    two = {n: S["detectors"][n] for n in ("UVH-26", "COCO")}      # every difference is UVH-26 minus COCO
    R = dict(pictures=len(lst), groups=int(lst.group.nunique()), labels_fit=fit, score_at_least=t, sizes={}, other_detectors={})
    for size in (S["imgsz"], S["imgsz_secondary"]):
        d = {n: dets[n, size] for n in two}
        B, boxes = PS.table(q, d, two, S, P)
        pairs = comparisons(B, S, P)
        R["sizes"][str(size)] = r = dict(compare={k: PS.compare(B, x, group, two, t, S, P, level) for k, (x, level) in pairs.items()})
        with PS.lenient(P, S["match_iou"]):
            r["compare"]["lenient matching"] = PS.compare(PS.table(q, d, two, S, P)[0], pairs["main"][0], group, two, t, S, P)
        seen = (B.vis == "visible").to_numpy()
        r["found"] = {k: PS.found(B, seen & x, group, two, t, S, P) for k, x in
                      {"beside a bus or truck": (B.side == "big").to_numpy(), "elsewhere": (B.side != "big").to_numpy()}.items()}
        r["precision"] = {n: DS.precision(x, t) for n, x in boxes.items()}
        B.to_csv(os.path.join(out, f"two_wheelers_{size}.csv.gz"), index=False)
    for n, det in P["more_detectors"].items():
        B, _ = PS.table(q, {n: dets[n, S["imgsz"]]}, {n: det}, S, P)
        R["other_detectors"][n] = PS.compare(B, comparisons(B, S, P)["main"][0], group, [n], t, S, P)
    dump(R, done)
    if show:
        print(report(R))


def report(R):
    """The results as text."""
    ci = lambda x: f"[{x[0]:+.3f}, {x[1]:+.3f}]"
    line = lambda k, r, n: (f"  {k:<40} {n:<9} n {r['two_wheelers']:5d}  found {r[n]['found']:.3f}, partners {r[n]['partners_found']:.3f}, gap "
                            f"{r[n]['gap']:+.3f} {ci(r[n]['gap_interval'])} at {r[n]['level']:g}%, share {r[n]['share']:.3f}: {r[n]['verdict']}")
    out = []
    for size, r in R["sizes"].items():
        out.append(f"\npictures scaled to {size}")
        for k, x in r["compare"].items():
            d = x["difference"]
            out += [line(k, x, "COCO"), line(k, x, "UVH-26"),
                    f"      {d['of']}: gap {d['gap']:+.3f} {ci(d['gap_interval'])}, share {d['share']:+.3f} {ci(d['share_interval'])}: {d['verdict']}"]
        for k, x in r["found"].items():
            d = x["difference"]
            out.append(f"  found {k}: n {x['two_wheelers']}, COCO {x['COCO']:.3f}, UVH-26 {x['UVH-26']:.3f}, {d['of']} {d['value']:+.3f} {ci(d['interval'])}: {d['verdict']}")
        out.append("  share of its two-wheeler boxes that are right: " + ", ".join(f"{n} {v:.3f}" for n, v in r["precision"].items()))
    return "\n".join(out + ["\nother detectors"] + [line("main", x, n) for n, x in R["other_detectors"].items()])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["choose", "stamp", "fetch", "detect", "analyse"])
    ap.add_argument("--list", help="another list of pictures, for a rehearsal")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "v2", "pictures"))
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    S = load_config(os.path.join(ROOT, "configs", "default.yaml"))["detection_study"]
    with open(os.path.join(ROOT, "configs", "pictures.yaml"), encoding="utf-8") as f:
        P = yaml.safe_load(f)
    official = os.path.join(ROOT, P["pictures"])
    if a.stage == "choose":
        return choose(S, P, official)
    if a.stage == "stamp":
        return stamp(S, a.out)
    lst = pd.read_csv(a.list or official)
    if a.list:
        if set(lst.picture) & set(pd.read_csv(official).picture):
            sys.exit("a rehearsal must not use pictures of the test")
    elif a.stage != "fetch":
        check_stamp(S, a.out)
    if a.stage == "fetch":
        fetch(P, lst)
    elif a.stage == "detect":
        detect(S, P, lst, a.out, a.device)
    else:
        analyse(S, P, lst, a.out, show=not a.list)


if __name__ == "__main__":
    main()
