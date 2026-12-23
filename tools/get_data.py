"""
tools/get_data.py - download what the detection study needs, at the pinned versions, and check every file.

    python tools/get_data.py --weights     # only the two detectors' weights (0.5 GB)
    python tools/get_data.py               # the weights and the 12 public videos (15 GB)

Everything goes into data/, which git ignores. A file that is already there and correct is not downloaded again.
A file whose sha256 is not the one in configs/default.yaml stops the run. Next: python tools/detstudy_run.py prepare
"""
import os, sys, argparse, urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from p23 import data as D                       # noqa: E402
from p23.util import load_config                # noqa: E402


def fetch(path, sha, what, download):
    """Leave a correct file alone; otherwise download it and stop if the bytes are not the pinned ones."""
    if os.path.exists(path) and D.sha256(path) == sha:
        return print(f"already here: {what}", flush=True)
    print(f"downloading:  {what} ...", flush=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    download()
    D.check_sha256(path, sha, what)


def from_url(url, path):
    urllib.request.urlretrieve(url, path + ".part")
    os.replace(path + ".part", path)


def from_hub(repo, name, kind, revision, folder):
    from huggingface_hub import hf_hub_download
    hf_hub_download(repo, name, repo_type=kind, revision=revision, local_dir=folder)


def main():
    ap = argparse.ArgumentParser(description="Download the detection study's videos and weights, and check them.")
    ap.add_argument("--weights", action="store_true", help="only the two detectors' weights")
    a = ap.parse_args()
    cfg = load_config(os.path.join(ROOT, "configs/default.yaml"))
    S, U, data = cfg["detection_study"], cfg["uvh26"], os.path.join(ROOT, "data")
    coco, uvh = (S["detectors"][k] for k in ("COCO", "UVH-26"))
    p = os.path.join(ROOT, coco["weights"])
    fetch(p, coco["sha256"], "YOLO11-X weights trained on COCO", lambda: from_url(coco["url"], p))
    fetch(os.path.join(ROOT, uvh["weights"]), uvh["sha256"], "YOLO11-X weights trained on UVH-26",
          lambda: from_hub(U["hf_repo"], U["detector_weights"], "model", U["detector_revision"], os.path.join(data, "uvh26")))
    if a.weights:
        return
    F, zips = S["frames"], os.path.join(data, "fasttracker_zips")
    for task, sha in sorted(F["zip_sha256"].items()):
        name = f"train/{task}.zip"
        fetch(os.path.join(zips, name), sha, f"video {task}",
              lambda: from_hub(F["source"], name, "dataset", F["revision"], zips))
    print("all files are here and correct. Next: python tools/detstudy_run.py prepare")


if __name__ == "__main__":
    main()
