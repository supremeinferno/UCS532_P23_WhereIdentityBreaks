# Detection study: the FastTracker result

Status: 23 Dec 2026. This is the first look that the pre-registration promised (`docs/v2_detection_preregistration.md`). Only 3 FastTracker videos are eligible, so this result **describes; it cannot confirm** (pre-registration, Section 2). The confirmatory test is our own Indian clips, analysed with the same code and rules. Their loader stage was stamped before any clip existed (`docs/v2_detection_own_clips.md`).

## In short

<!-- made by detstudy_result_doc.py: in short -->
Not run yet.
<!-- end: in short -->

## What ran

- **Data:**
  - the 7 FastTracker-MOT videos that have two-wheelers: 11,416 frames;
  - frames from the official release (commit `7e16fad…`); all 12 zips matched their sha256 before unpacking;
  - every ground-truth file matched its pinned sha256 when loaded.
- **Detectors:**
  - YOLO11-X with COCO weights: Ultralytics release v8.3.0, sha256 `7bc158aa…`;
  - YOLO11-X with UVH-26 weights: model commit `50cab974…`, sha256 `60a619d2…`;
  - both were trained at image size 640.
- **Settings, as pre-registered:**
  - every box scoring at least 0.05 is cached, with NMS IoU 0.7 and at most 300 boxes per frame;
  - the tests use a score threshold of 0.25;
  - image size 640 for the primary test, and 1280 as a secondary check;
  - every frame is used (k = 1).
- **Device:** this Mac's GPU (MPS), which agreed with the CPU on 5 timing frames for both detectors.
- **Software:** torch 2.16.0, Ultralytics 8.4.254, Python 3.12.15. The full list of versions is in `runs/v2/detstudy/env_lock.txt`.
- **Inputs to the analysis:** the sha256 of all 28 detection files was recorded before the analysis ran, in `runs/v2/detstudy/dets_sha256.txt`.
- **Run time:** the timing on `task_tunnel` estimated 2.4 hours for both detectors at both sizes. The real run took (not finished yet). k does not change, because the rule fixes it from the estimate.

**Order of events** (Indian time, 23 Dec 2026):

| Time | What happened |
|---|---|
| 02:04 | Pre-registration stamped and merged (pull request #6), before any detector ran on a FastTracker frame |
| 02:26 | Frame checks and timing recorded (#9). The frame check failed because of a flaw in the check (deviation 1) |
| 10:47 | The team's approval of deviation 1 recorded (#13) |
| 10:48–11:23 | Detection at image size 640 (its last file was written at 11:22:59) |
| 11:09–11:14 | Loader stage for our clips stamped (#15); exploratory and report scripts merged (#16, #17) |
| 11:23–12:40 | Detection at image size 1280, first run. It stopped when the Claude session that had started it ended. COCO's 7 files were already done; UVH-26's first video was not, and was started again |
| 11:30 | The plan for the mostly-hidden check and the software list merged (#18) |
| 11:44–11:45 | The paper skeleton, with a sentence for every possible verdict (#21), and the rule for when our clip list closes (#22) |
| 12:41–not finished yet | Detection at image size 1280, resumed with the same command: UVH-26's 7 videos. Each file is written only after its video's last frame, so no file mixes the two runs |
| Not run yet | The analysis, run once |

## Deviations

1. **The frame check** (`docs/v2_detection_deviations.md`, deviation 1).
   - The pre-registered check failed 11 of 12 videos, because ties always went to the most negative shift.
   - A sharper check and an eye check on 18 frames show the frames line up. The team approved using all 7 study videos.
   - One stretch can't be checked either way: frames 487–670 of `task_night_right_turn_pedestrian_occlusion`. The exploratory result without it is below.

No other change was made to the stamped code, rules or numbers.

## Results

<!-- made by detstudy_result_doc.py: tables -->
Not run yet.
<!-- end: tables -->

Figure: `runs/v2/detstudy/fig_recall_by_video.png`, made by `tools/detstudy_figure.py` from `results.json`.

## What it shows

<!-- made by detstudy_result_doc.py: what it shows -->
Not run yet.
<!-- end: what it shows -->

## Limits

- **Three videos.**
  - Only 3 videos reach 50 near boxes, and together they hold 10 two-wheelers.
  - The smallest possible sign-test p is 0.25, so no verdict here can be stronger than "no clear difference".
- **Outside UVH-26's training data.** UVH-26 was trained on Bengaluru CCTV images, and FastTracker is filmed elsewhere. So on FastTracker the Indian detector is tested away from the kind of footage it learned from. Our clips are closer to it.
- **Rider boxes.** FastTracker boxes a rider apart from the vehicle. The study joins them with a fixed rule (pre-registration, Section 6), and a wrong join can turn a hit into a miss.
- **Two versions of each box.** The hidden share (Eq. 1) uses the bare FastTracker boxes, while near or far uses the joined boxes (pre-registration, Section 7).
- **The eye check** has been looked at by Claude only so far.
- **Frames 487–670** of one night video can't be checked for timing. See the exploratory result.
