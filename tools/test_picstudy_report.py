"""
tools/test_picstudy_report.py - the tables, the figure, the example and the later looks of the picture test, on made-up results.

    python tools/test_picstudy_report.py
"""
import os, sys, json, shutil, tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import picstudy_report as F                     # noqa: E402

TMP = tempfile.mkdtemp(prefix="p23_picture_report_test_")
results = []


def test(fn):
    try:
        fn(); results.append((fn.__name__, "PASS"))
    except BaseException as e:
        results.append((fn.__name__, f"FAIL {e!r}"[:400]))
    return fn


def one(gap, half, partners=0.6, word="made up"):
    return dict(found=partners - gap, partners_found=partners, gap=gap, gap_interval=[gap - half, gap + half], share=1 - gap / partners,
                share_interval=[0.5, 0.9], level=95.0, verdict=word)


def made_up(gaps=(0.21, 0.09)):
    diff = dict(of="UVH-26 minus COCO", gap=gaps[1] - gaps[0], gap_interval=[-0.2, -0.04], share=0.2, share_interval=[0.1, 0.3], verdict="smaller gap")
    row = lambda k: {"two_wheelers": 1374 - 90 * k, "pictures": 805 - 50 * k, "partners": 2000, "COCO": one(gaps[0] - 0.02 * k, 0.05), "UVH-26": one(gaps[1] - 0.02 * k, 0.04), "difference": diff}
    found = lambda n: {"two_wheelers": n, "pictures": 10, "COCO": 0.4, "UVH-26": 0.55, "difference": dict(of="UVH-26 minus COCO", value=0.15, interval=[0.1, 0.2], verdict="more")}
    size = dict(compare={k: row(i) for i, k in enumerate(F.NAMES)}, found={"beside a bus or truck": found(4167), "elsewhere": found(5403)}, precision={"UVH-26": 0.8, "COCO": 0.7})
    return dict(pictures=1948, groups=1923, labels_fit=dict(boxes=5000, found=0.9), score_at_least=0.25, sizes={"640": size, "1280": size},
                other_detectors={n: {"two_wheelers": 1374, "pictures": 805, "partners": 2033, n: one(0.15, 0.05)} for n in ("YOLO26-X", "RT-DETR-X")})


@test
def tables_and_figure_come_from_the_results_alone():
    out = os.path.join(TMP, "a"); os.makedirs(out)
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(made_up(), f)
    assert F.main(["--out", out]) == 11
    with open(os.path.join(out, "report_tables.md"), encoding="utf-8") as f:
        text = f.read()
    assert text.count("| COCO |") == text.count("| UVH-26 |") == 18 and "nan" not in text
    assert "| Beside a bus or truck, against the rest | 1,374 | 805 | COCO | 39.0 | 60.0 | +21.0 [+16.0, +26.0] | [+13.5, +28.5] | made up |" in text
    assert "| Beside a bus or truck | 4,167 | 40.0 | 55.0 | +15.0 [+10.0, +20.0] | more |" in text
    first = {}
    for ext in ("png", "pdf"):
        with open(os.path.join(out, f"fig_gaps.{ext}"), "rb") as f:
            first[ext] = f.read()
    F.main(["--out", out])
    for ext, b in first.items():
        with open(os.path.join(out, f"fig_gaps.{ext}"), "rb") as f:
            assert f.read() == b and len(b) > 5000, ext


@test
def it_knows_every_comparison_of_the_analysis():
    import picstudy_run as RUN
    import pandas as pd
    B = pd.DataFrame(columns=["frame", "side", "occ", "h", "w", "front"])
    names = RUN.comparisons(B, dict(vis_edges=[0.25, 0.9]), dict(size_ratio=1.35, level=97.5, uncovered=0.05, size_ratio_checks=[1.25, 1.5]))
    assert set(names) | {"lenient matching"} == set(F.NAMES)


@test
def the_example_marks_what_the_main_comparison_uses():
    import numpy as np, pandas as pd, yaml
    import picstudy_example as X
    from p23.util import load_config
    S = load_config(os.path.join(ROOT, "configs", "default.yaml"))["detection_study"]
    with open(os.path.join(ROOT, "configs", "pictures.yaml"), encoding="utf-8") as f:
        P = yaml.safe_load(f)
    boxes = [("Two-wheeler", 100, 100, 50, 100), ("Bus", 160, 0, 200, 190), ("Two-wheeler", 500, 100, 50, 100), ("Two-wheeler", 500, 220, 30, 60), ("Bus", 560, 700, 60, 60)]
    d = pd.DataFrame([(7, 500, 100, 50, 100, 0.9, "motorcycle")], columns=["frame", "x", "y", "w", "h", "conf", "cls"])
    marks, vehicles = X.compared("1.png", boxes, d, S["detectors"]["COCO"], S, P)
    assert marks == [("beside", False, (100, 100, 50, 100)), ("partner", True, (500, 100, 50, 100))] and vehicles == [(160, 0, 200, 190)], (marks, vehicles)
    path = os.path.join(TMP, "example.jpg")
    assert X.draw(np.full((800, 900, 3), 120, np.uint8), marks, vehicles, path, "COCO") == "COCO: 0 of 1 beside a bus or truck found, 1 of 1 partners found"
    assert os.path.getsize(path) > 5000
    im = np.arange(60, dtype=float).reshape(4, 5, 3)
    c = X.cover(im, [(1, 1, 2, 2)])
    assert (c[1:3, 1:3] == im[1:3, 1:3].mean((0, 1))).all() and (c[0] == im[0]).all() and im[1, 1, 0] == 18


@test
def the_looks_afterwards_find_what_was_planted():
    import numpy as np, pandas as pd, yaml
    import picstudy_explore as E
    from p23 import picstudy as PS
    from p23.util import load_config
    S = {**load_config(os.path.join(ROOT, "configs", "default.yaml"))["detection_study"], "n_boot": 300}
    with open(os.path.join(ROOT, "configs", "pictures.yaml"), encoding="utf-8") as f:
        P = yaml.safe_load(f)
    # one that touches the bus, one half hidden by a car, two clear ones; the second clear one has no rider
    boxes = {f"{k}.png": [("Bus", 100, 0, 200, 190), ("Two-wheeler", 300, 100, 50, 100), ("Two-wheeler", 600, 100, 50, 100), ("Sedan", 625, 90, 200, 130),
                          ("Two-wheeler", 1000, 100, 50, 100), ("Two-wheeler", 1300, 100, 50, 100)] for k in range(1, 41)}
    det = lambda name, k, b, c=0.9: (k, *b, c, name)
    whole, small = [(300, 100, 50, 100), (1000, 100, 50, 100), (1300, 100, 50, 100)], (1310, 110, 40, 90)
    d = lambda rows: pd.DataFrame(rows, columns=["frame", *PS.BOX, "conf", "cls"])
    uvh = d([det("Two-wheeler", k, b) for k in range(1, 41) for b in whole] + [det("Two-wheeler", k, (1000, 0, 600, 600)) for k in range(1, 41)])
    coco = d([det("motorcycle", k, b) for k in range(1, 41) for b in whole])
    people = d([det("person", k, (x, 100, 40, 80)) for k in range(1, 41) for x in (305, 605, 1005)] + [det("person", k, small, 0.1) for k in range(1, 41)])
    R = E.explore(S, P, PS.to_sequence(list(boxes), boxes), np.arange(1, 41), {"UVH-26": uvh, "COCO": coco, "RT-DETR-X": people})
    h = R["partly_hidden_against_mostly_visible"]
    assert h["two_wheelers"] == 40 and h["COCO"]["found"] == 0 and h["COCO"]["partners_found"] == 1 and h["COCO"]["verdict"] == "missed more often"
    assert {k: v["two_wheelers"] for k, v in R["main_comparison_by_distance"].items()} == {"touching": 40} and R["main_comparison_ridden_only"]["partners"] == 40 and R["ridden_share_percent"] == {"big": 100.0, "clear": 50.0}
    g = R["giant_boxes"]
    assert g["giant"] == {"UVH-26": 40, "COCO": 0} and g["precision"] == {"UVH-26": 0.75, "COCO": 1.0} and g["precision_without"]["UVH-26"] == 1.0
    assert [b["two_wheelers"] for b in R["by_hidden_share"]] == [120, 40] and R["same_precision"]["score_at_least"]["UVH-26"] <= 0.25


@test
def the_documents_quote_the_saved_results():
    folder = os.path.join(ROOT, "runs", "v2", "pictures")

    def read(*p):
        with open(os.path.join(*p), encoding="utf-8") as f:
            return f.read()
    R, E = json.loads(read(folder, "results.json")), json.loads(read(folder, "exploratory.json"))
    page, doc, paper = read(ROOT, "README.md"), read(ROOT, "docs", "v2_pictures_result.md"), read(ROOT, "docs", "v2_paper_draft.md")
    whole, tenth = (lambda x: f"{100 * x:.0f}%"), (lambda x: f"{100 * x:.1f}%")
    points = lambda v: f"{100 * v:+.1f}".replace("-", "\u2212")
    gap = lambda x: f"{points(x['gap'])} [{points(x['gap_interval'][0])}, {points(x['gap_interval'][1])}]"
    said = lambda x: x["verdict"][0].upper() + x["verdict"][1:]
    z, others = R["sizes"]["640"], R["other_detectors"]
    main = z["compare"]["main"]
    for x in (main["COCO"], main["UVH-26"], *(others[n][n] for n in others)):
        assert f"| {whole(x['found'])} | {whole(x['partners_found'])} | {gap(x)} |" in page, x
        assert f"| {whole(x['found'])} | {whole(x['partners_found'])} | {gap(x)} | {said(x)} |" in doc, x
        assert f"| {tenth(x['found'])} | {tenth(x['partners_found'])} | {gap(x)} | {said(x)} |" in paper, x
    for name, x in z["compare"].items():
        assert f"| {x['two_wheelers']:,} | {gap(x['COCO'])} | {said(x['COCO'])} | {gap(x['UVH-26'])} | {said(x['UVH-26'])} |" in doc, name
    near, right = z["found"]["beside a bus or truck"], z["precision"]
    hidden, giant = E["partly_hidden_against_mostly_visible"], E["giant_boxes"]
    for text, u in ((page, whole), (doc, whole), (paper, tenth)):
        for x in (near["two_wheelers"], main["two_wheelers"]):
            assert f"{x:,}" in text, x
        for x in (near["COCO"], near["UVH-26"], *right.values(), *(hidden[n][k] for n in ("COCO", "UVH-26") for k in ("found", "partners_found"))):
            assert u(x) in text, u(x)
    assert not [k for k, x in E["main_comparison_by_distance"].items() for n in ("COCO", "UVH-26") if "more often" in x[n]["verdict"]]
    for text in (doc, paper):
        assert f"{giant['giant']['UVH-26']:,} of its {giant['two_wheeler_boxes']['UVH-26']:,}" in text and f"{hidden['two_wheelers']:,} partly hidden" in text
    out = os.path.join(TMP, "saved"); os.makedirs(out)
    shutil.copy(os.path.join(folder, "results.json"), out)
    F.main(["--out", out])
    assert read(out, "report_tables.md") == read(folder, "report_tables.md")


if __name__ == "__main__":
    for n, s in results:
        print(f"{s[:4]}  {n}" + ("" if s == "PASS" else f"\n      {s}"))
    ok = all(s == "PASS" for _, s in results)
    if ok and "--keep" in sys.argv:
        print(TMP)
    else:
        shutil.rmtree(TMP, ignore_errors=True)
    print("ALL PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)
