# Saved results

These files let you check every number without running a detector.

**`v2/waiting/`: our tracker**

| File | What it holds |
|---|---|
| `results.json` | Every number of the test, the chosen settings, and the learned rule |
| `fig_kept.png` | The main table as a figure |
| `events.csv.gz` | What happened to every hidden road user under every tracker |
| `trackeval.csv` | HOTA, IDF1 and the other scores, per video |
| `given_back.csv.gz` | Every identity the list gave back, and whether it was the right road user |
| `pairs.csv.gz` | Every compared pair of tracks, from which the rule is learned |
| `boxes/`, `three/` | The side test with boxes from three detectors |

**`v2/pictures/`: the picture test**

| File | What it holds |
|---|---|
| `results.json` | Every number of the pre-registered analysis |
| `report_tables.md`, `fig_gaps.png` | The same numbers as tables and as a figure |
| `exploratory.json` | What we looked at after the result. None of it was planned |
| `two_wheelers_640.csv.gz`, `two_wheelers_1280.csv.gz` | One row per two-wheeler: where it is, how much of it is hidden, and the score at which each detector found it |
| `dets/` | Every box of the four detectors. `dets_sha256.txt` holds their fingerprints, taken before the analysis |
| `prereg_hashes.txt`, `environment.json` | The stamp on the rules, and the software versions |

**`v2/detstudy/`: the detection study on the public videos**

| File | What it holds |
|---|---|
| `results.json` | Every number of the pre-registered analysis |
| `report_tables.md`, `fig_recall_by_video.png` | The same numbers as tables and as a figure |
| `boxes_640.csv.gz` | One row per two-wheeler box, with the score at which each detector found it |
| `exploratory_without_487-670.json` | The result without the one stretch that could not be checked |
| `dets/` | The boxes both detectors found, at both image sizes. `dets_sha256.txt` holds their fingerprints, taken before the analysis |
| `prereg_hashes.txt` | The stamp on the rules. The code refuses to run if a stamped file has changed |
| `frames.json`, `timing.json`, `prepare.json`, `env_lock.txt` | Frame checks, timing, downloads and software versions |
| `align_diag/`, `eye_check/` | The extra checks that frames and ground truth line up |

**Other folders**

| Folder | What it holds |
|---|---|
| `v2/ridealong/` | Results of the idea that failed: every occlusion's outcome, survival, scores and the paired comparisons |
| `v2/fix_check/` | Occlusions counted before and after the error fixes |
| `v2/boxmot_bridge/` | The newer trackers against the official code |
| `v2/detstudy_own/` | The stamp for the test on our own clips. Its results will come here |
