# Where Identity Breaks: occlusion-anchored evaluation of SORT, ByteTrack and OC-SORT

**UCS532 Computer Vision · Topic P23 (Multi-Object Tracking in Dense Traffic)**
Pranav Garg (1024170298) · Jiya Mahajan (1024170296) · Thapar Institute of Engineering and Technology
Under the guidance of Dr. Shailendra Tiwari · Academic Session 2026–27

## Problem

Tracking-by-detection is usually compared with MOTA and IDF1, which are summed over a whole video.
They do not say **where** a tracker loses an object's identity. Indian intersections are full of
occlusions (a two-wheeler passing behind a bus), so we score trackers **per occlusion event**:
does the object come out of the occlusion with the identity it went in with?

We compare **SORT** (the topic's baseline), **ByteTrack** (2022) and **OC-SORT** (2023) on:

1. **FastTracker-MOT** (2025), 12 dense urban-traffic CCTV videos (about 43 objects per frame) with public
   ground truth: our dense-traffic evaluation set;
2. **DanceTrack** (CVPR 2022), a public benchmark built around occlusion and erratic motion;
3. **UVH-26** (IISc 2025, Bengaluru CCTV) for Indian occlusion statistics.

The pipeline also accepts our own annotated Indian clip (`ANNOTATION_GUIDE.md`); it was not recorded for
this submission (see the report, "Changes from the proposal").

We report MOTA, IDF1 and HOTA, identity survival *S* per occlusion event, a controlled gap sweep,
one ablation (ByteTrack's second association), and a 10-switch failure analysis.

## Results

<!-- RESULTS:START -->
Detector boxes: YOLOv8m (COCO), cached in `results/detections/`. S = share of occlusion events after which the object keeps its identity.

| Data | Arm | MOTA | IDF1 | HOTA | IDSW | S (event survival) [95% CI] |
|---|---|---|---|---|---|---|
| DanceTrack (val subset) | SORT (default) | 82.7 | 33.9 | 36.1 | 364 | 0.62 [0.57, 0.66] |
| DanceTrack (val subset) | SORT, matched lifetime | 83.1 | 33.8 | 36.1 | 280 | 0.72 [0.68, 0.75] |
| DanceTrack (val subset) | ByteTrack | 85.0 | 40.3 | 39.0 | 287 | 0.75 [0.71, 0.79] |
| DanceTrack (val subset) | ByteTrack, no 2nd round | 84.1 | 38.1 | 38.0 | 287 | 0.75 [0.71, 0.78] |
| DanceTrack (val subset) | OC-SORT | 83.1 | 38.9 | 40.8 | 253 | 0.74 [0.70, 0.78] |
| Dense traffic (FastTracker) | SORT (default) | 37.6 | 42.1 | 40.4 | 2896 | 0.37 [0.30, 0.43] |
| Dense traffic (FastTracker) | SORT, matched lifetime | 38.2 | 49.8 | 44.3 | 692 | 0.61 [0.56, 0.67] |
| Dense traffic (FastTracker) | ByteTrack | 44.3 | 56.8 | 48.9 | 518 | 0.58 [0.53, 0.63] |
| Dense traffic (FastTracker) | ByteTrack, no 2nd round | 38.2 | 50.8 | 44.7 | 554 | 0.61 [0.55, 0.66] |
| Dense traffic (FastTracker) | OC-SORT | 38.1 | 50.3 | 44.9 | 691 | 0.63 [0.57, 0.68] |

**Hardware:** Tesla T4 GPU, 2 CPU cores, 12 GB RAM; Python 3.13.16, PyTorch 2.14.1+cu130, Ultralytics 8.4.220.  
**Runtime of `bash run_all.sh`:** 126 min in total (per stage: `results/logs/runtime.json`). **Seed:** 0 (printed at the top of `results/logs/run_all.log`).
<!-- RESULTS:END -->

Full tables: [`results/RESULTS.md`](results/RESULTS.md), `results/*/tables/*.csv`.
Every number traces to a log in `results/logs/` and a table in `results/`.

## Reproduce everything with one command

```bash
git clone https://github.com/supremeinferno/UCS532_P23_WhereIdentityBreaks.git
cd UCS532_P23_WhereIdentityBreaks
pip install -r requirements.txt
bash run_all.sh
```

This downloads the data, runs every experiment and rewrites `results/`, including the results block above.
It takes about 30–45 minutes on a free Colab T4 GPU. In Colab, open
[`colab/P23_run_all.ipynb`](colab/P23_run_all.ipynb) and choose *Run all*.

* `bash run_all.sh --smoke` is a few-minute self-test on stand-in data. Its numbers are **not** results.
* **Viva demo (offline):** after one full run, `python tools/demo.py` writes `demo/own_clip_a_vs_b.mp4`, SORT and
  ByteTrack side by side on our clip, with each identity switch flashed in red. It needs no network.
* YOLOv8 detections are cached in `results/detections/`, so tracking numbers reproduce exactly. To re-run the
  detector too, delete that folder first; a different GPU can shift a few boxes slightly.

## Data

| Source | Link | Subset used | Licence |
|---|---|---|---|
| DanceTrack (Sun et al., CVPR 2022) | [huggingface.co/datasets/noahcao/dancetrack](https://huggingface.co/datasets/noahcao/dancetrack) | validation split, the first 5 videos in name order (names printed in `results/logs/pipeline.log`) | annotations CC BY 4.0, non-commercial research |
| FastTracker-MOT dense traffic (Hashempoor & Hwang, 2025) | [huggingface.co/datasets/Fleyderer/FastTracker-Benchmark-MOT](https://huggingface.co/datasets/Fleyderer/FastTracker-Benchmark-MOT) | all 12 urban-traffic CCTV videos (day, night, tunnel, intersections, crosswalks; 9 classes) | bigscience-openrail-m |
| Own clip, Patiala intersection (2026) | video: link in `data_annotations/own_clip.json`; annotations: `data_annotations/own_clip_mot.zip` | the whole annotated clip (length and frame rate in `own_clip.json`) | ours; faces and plates are pixelated in every figure |
| UVH-26 (Sharma et al., IISc 2025) | [huggingface.co/datasets/iisc-aim/UVH-26](https://huggingface.co/datasets/iisc-aim/UVH-26) | validation annotation file only (`UVH-26-MV-Val.json`), no images; YOLO11-X weights | CC BY 4.0 (data); AGPL-3.0 (YOLO weights) |

No data, frames or checkpoints are committed. Everything is downloaded into `data/`, which is ignored by git.

**Why not a public Indian tracking dataset?** We searched for one from 2022 or later with track identities.
TrafficMOT (2023) has them, but its data has not been released. TrafficCAM (2023) is public but has no track
identities and one frame per second. IDD-X and IDD-3D need an approval form. UVH-26 has single images only.
So our Indian tracking ground truth is our own annotated clip (see [`ANNOTATION_GUIDE.md`](ANNOTATION_GUIDE.md)).

## Method: what we implemented and what we reused

| Reused (credited below) | Implemented by us (`p23/`) |
|---|---|
| SORT, ByteTrack, OC-SORT tracking code (public repos, pinned commits, cloned at run time) | occlusion measure, Eq. 1 (`core.add_occlusion`) |
| TrackEval for MOTA, IDF1, HOTA | occlusion events and kept / switched / lost outcome, Eq. 2 (`core.extract_events`, `core.outcome`) |
| YOLOv8m (COCO) detector; RT-DETR-L only to pre-draw boxes for annotation | oracle detector that hides occluded objects (`core.oracle_detections`) |
| UVH-26 YOLO11-X detector weights | controlled gap sweep and the occlusion ceiling k50, Eq. 3 (`core.gap_sweep`, `core.k50`) |
| CVAT for annotation | negative controls, cluster bootstrap, McNemar, switch attribution, rule-based case study, figures |

Changes to the reused code are limited to compatibility shims (numpy 2, no compiled IoU, no GUI) plus
**one behavioural switch**, `no_second`, which removes ByteTrack's low-score second association for the
ablation. All of them are listed in `p23/core.py::setup_public_code`.

**Tracker arms** (`p23/core.py::make_arms`): a = SORT default (1-frame lifetime); a′ = SORT holding a lost
track as long as ByteTrack does (the proposal's primary comparison); b = ByteTrack default; c = ByteTrack without
its 2nd association (**the ablation**); o = OC-SORT with the same lifetime. Every arm sees the same cached boxes.

**Nothing is tuned.** Every threshold is the value fixed in the proposal (`configs/default.yaml`). The two "fixes"
for ByteTrack (a 3x longer track lifetime; a stricter high-score threshold) were decided in advance, are each run once,
and are both reported, including when they make things worse.

## Repository layout

```
run_all.sh               one command: every table and figure
configs/default.yaml     every setting (fixed before any result was seen)
p23/                     our code: core.py (evaluation), data.py, pipeline.py, figures.py, export.py
tools/pre_annotate.py    pre-draws boxes for annotating our clip in CVAT
tools/demo.py            offline viva demo: two trackers side by side, switches in red
tools/check_submission.py  checks the repository against the submission rules
tools/make_zip.sh        builds UCS532_P23_<roll1>_<roll2>.zip (report, slides, results, repo link)
tests/make_standin.py    stand-in data for `bash run_all.sh --smoke`
data_annotations/        our clip's annotations (CVAT export, no images) and how its frames were cut
results/                 tables, figures, logs, cached detections (committed)
report/                  the CVPR-format report (LaTeX); tables and numbers are \input from results/tables/
slides/                  make_slides.py builds the 10-slide deck from results/summary.json
colab/                   notebooks that run the steps above in Google Colab
```

## Seeds

One seed (`seed: 0` in `configs/default.yaml`, or `SEED=1 bash run_all.sh`) fixes `random`, `numpy` and `torch`,
the gap-sweep target draw, the case-study draw and every bootstrap. It is printed on the first lines of
`results/logs/pipeline.log`.

## Credits

| What | Source | Licence |
|---|---|---|
| SORT (Bewley et al., ICIP 2016) | [github.com/abewley/sort](https://github.com/abewley/sort) @ `2236dff` | GPL-3.0 |
| ByteTrack (Zhang et al., ECCV 2022) | [github.com/ifzhang/ByteTrack](https://github.com/ifzhang/ByteTrack) @ `d1bf019` | MIT |
| OC-SORT (Cao et al., CVPR 2023) | [github.com/noahcao/OC_SORT](https://github.com/noahcao/OC_SORT) @ `8462e7e` | MIT |
| TrackEval (Luiten et al.) | [github.com/JonathonLuiten/TrackEval](https://github.com/JonathonLuiten/TrackEval) @ `12c8791` | MIT |
| YOLOv8m, RT-DETR-L, YOLO11 code | [github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | AGPL-3.0 |
| DanceTrack | [github.com/DanceTrack/DanceTrack](https://github.com/DanceTrack/DanceTrack) | CC BY 4.0 (annotations) |
| FastTracker-MOT benchmark | [huggingface.co/datasets/Fleyderer/FastTracker-Benchmark-MOT](https://huggingface.co/datasets/Fleyderer/FastTracker-Benchmark-MOT) | bigscience-openrail-m |
| UVH-26 data and YOLO11-X weights | [huggingface.co/datasets/iisc-aim/UVH-26](https://huggingface.co/datasets/iisc-aim/UVH-26) | CC BY 4.0 / AGPL-3.0 |
| CVAT | [cvat.ai](https://www.cvat.ai) | MIT |

The tracker and metric repositories are cloned at run time and are not redistributed here.

## AI declaration

<!-- Edit this so that it is TRUE for your team before you submit. -->
We used **Claude (Anthropic)** as an assistant throughout this project. It helped design the evaluation, wrote
most of the code in `p23/`, `tools/` and `tests/`, analysed public tracking leaderboards for the proposal, searched for datasets,
and drafted the report and slides. We read and ran all of the code ourselves; every number in the report comes
from `bash run_all.sh` and its committed logs. We checked each citation
against the original paper. We can explain every part of the code.

## Contribution statement

* **Pranav Garg:** wrote the proposal, ran the Colab experiments, checked the results.
* **Jiya Mahajan:** wrote the proposal, prepared the slides, checked the citations.

## Licence

Our code in this repository is MIT-licensed (see `LICENSE`). Reused code keeps its own licence (see Credits).
