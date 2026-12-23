# Saved results

These files let you check every number without running a detector.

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
| `v2/pictures/` | The stamp for the picture test. Its results will come here |
| `v2/detstudy_own/` | The stamp for the test on our own clips. Its results will come here |
