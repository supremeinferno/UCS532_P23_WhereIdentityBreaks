"""
tools/test_detstudy_explore.py - tests of tools/detstudy_explore.py on made-up boxes.

    python tools/test_detstudy_explore.py
"""
import os, sys, copy
import numpy as np
import pandas as pd

sys.modules["huggingface_hub"] = None
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import detstudy_explore as X                    # noqa: E402
from p23 import detstudy as DS                  # noqa: E402
from p23.util import load_config                # noqa: E402

S = load_config(os.path.join(ROOT, "configs/default.yaml"))["detection_study"]
results = []


def test(fn):
    try:
        fn(); results.append((fn.__name__, "PASS"))
    except BaseException as e:
        results.append((fn.__name__, f"FAIL {e!r}"[:400]))
    return fn


def made_up():
    rng = np.random.default_rng(0)
    rows = [(v, f, i, n, vis) for v in (X.VIDEO, "other") for f in range(480, 680) for i, n, vis in
            ((1, "near", "visible"), (2, "near", "partly"), (3, "far", "visible"))]
    B = pd.DataFrame(rows, columns=["video", "frame", "id", "near", "vis"])
    B["ev"] = True
    B["hit_UVH-26"] = np.where(rng.random(len(B)) < 0.8, 0.9, np.nan)
    B["hit_COCO"] = np.where(rng.random(len(B)) < 0.6, 0.9, np.nan)
    Dd = {n: pd.DataFrame({"video": B.video, "frame": B.frame, "conf": 0.9,
                           "label": np.where(B[f"hit_{n}"].notna(), "tp", "fp")}) for n in ("UVH-26", "COCO")}
    return B, Dd


@test
def drops_exactly_the_stretch():
    B, Dd = made_up()
    B2, D2 = X.without_stretch(B, Dd)
    gone = B[~B.index.isin(B2.index)]
    assert set(gone.video) == {X.VIDEO} and (gone.frame.min(), gone.frame.max()) == (487, 670)
    assert len(gone) == 3 * (670 - 487 + 1) and set(B2[B2.video == X.VIDEO].frame) == set(range(480, 487)) | set(range(671, 680))
    assert all(len(Dd[n]) - len(D2[n]) == len(gone) for n in Dd)


@test
def compare_is_the_stamped_statistics():
    B, Dd = made_up()
    P = copy.deepcopy(S)
    P.update(min_boxes_per_video=10, min_cell_boxes=10, min_cell_videos=1, n_boot=200)
    r = X.compare(B, Dd, P)
    m = ((B.near == "near") & B.vis.isin(["visible", "partly"])).to_numpy()
    want = DS.paired(B, "UVH-26", "COCO", m, P["conf"], P)
    assert r["primary"]["diff"] == want["diff"] and r["primary"]["videos"] == 2, r["primary"]
    assert r["far"]["boxes"] == int((B.near == "far").sum()) and "rule_applied_for_comparison" in r["far"]


if __name__ == "__main__":
    w = max(len(n) for n, _ in results)
    for n, r in results:
        print(f"{n:<{w}}  {r}")
    bad = [n for n, r in results if r != "PASS"]
    print("ALL PASS" if not bad else f"{len(bad)} FAILED")
    sys.exit(1 if bad else 0)
