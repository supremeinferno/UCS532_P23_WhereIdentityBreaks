"""
tools/test_detstudy_figure.py - the figure tool on made-up results (no real detection result is read).

    python tools/test_detstudy_figure.py
"""
import os, sys, json, tempfile, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import detstudy_figure as F                     # noqa: E402

TMP = tempfile.mkdtemp(prefix="p23_detstudy_figure_test_")
results = []


def test(fn):
    try:
        fn(); results.append((fn.__name__, "PASS"))
    except BaseException as e:
        results.append((fn.__name__, f"FAIL {e!r}"[:400]))
    return fn


def rec(video, vis, near, boxes, coco, uvh):
    return dict(video=video, vis=vis, near=near, boxes=boxes, videos=1, recall_COCO=coco, **{"recall_UVH-26": uvh})


MADE_UP = dict(operating_point=0.25, secondary=dict(by_video=[
    rec("v1", "visible", "near", 400, 0.40, 0.70), rec("v2", "visible", "near", 120, 0.60, 0.50),
    rec("v3", "visible", "near", 20, 0.10, 0.90),                       # too few boxes: drawn, not counted
    rec("v1", "partly", "near", 90, 0.20, 0.20),                        # equal
    rec("v1", "visible", "far", 900, 0.80, 0.85), rec("v1", "mostly", "near", 300, 0.0, 0.1)]))


@test
def it_draws_both_files_and_counts_only_videos_with_enough_boxes():
    os.makedirs(os.path.join(TMP, "run"))
    json.dump(MADE_UP, open(os.path.join(TMP, "run", "results.json"), "w"))
    counts = F.main(["--out", os.path.join(TMP, "run")])
    assert counts[("near", "visible")] == (1, 2), counts          # v1 up, v2 down; v3 has fewer than 50 boxes
    assert counts[("near", "partly")] == (0, 1) and counts[("far", "visible")] == (1, 1), counts
    assert counts[("far", "partly")] == (0, 0), counts
    for ext in ("png", "pdf"):
        p = os.path.join(TMP, "run", f"fig_recall_by_video.{ext}")
        assert os.path.getsize(p) > 5000, p


@test
def drawing_again_gives_the_same_files():
    def files():
        F.draw(MADE_UP, os.path.join(TMP, "again"))
        return [open(os.path.join(TMP, f"again.{ext}"), "rb").read() for ext in ("png", "pdf")]
    first = files()
    time.sleep(1.1)                                               # a date inside the file would now differ
    assert files() == first


if __name__ == "__main__":
    w = max(len(n) for n, _ in results)
    for n, r in results:
        print(f"{n:<{w}}  {r}")
    bad = [n for n, r in results if r != "PASS"]
    print("ALL PASS" if not bad else f"{len(bad)} FAILED")
    sys.exit(1 if bad else 0)
