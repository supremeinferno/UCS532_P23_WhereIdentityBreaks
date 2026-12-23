"""
tools/test_picstudy_report.py - the tables and the figure of the picture test, on made-up results.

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
