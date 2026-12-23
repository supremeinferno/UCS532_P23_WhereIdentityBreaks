# Detection study: the FastTracker result

Status: 23 Dec 2026. This is the first look that the pre-registration promised (`docs/v2_detection_preregistration.md`). Only 3 FastTracker videos are eligible, so this result **describes; it cannot confirm** (pre-registration, Section 2). The confirmatory test is our own Indian clips, analysed with the same code and rules. Their loader stage was stamped before any clip existed (`docs/v2_detection_own_clips.md`).

## In short

<!-- made by detstudy_result_doc.py: in short -->
We compared one detector, YOLO11-X, with two sets of weights: **COCO** (everyday photos) and **UVH-26** (Indian traffic cameras). The question is how many of the two-wheelers near a bus or truck each one finds (recall).

- **The main comparison.** On FastTracker-MOT, only 3 videos meet the pre-registered minimum of 50 near two-wheeler boxes, so the sign test cannot reach p < 0.05 there (the smallest possible p is 0.25). We report this as a first look. UVH-26's recall on near two-wheelers was 0.316 against COCO's 0.111, a difference of +0.205 (95% interval over videos [+0.153, +0.249]; UVH-26 higher in 3 of 3 videos). Together these videos hold only 10 such two-wheelers.
- **Its pre-registered label** is "no clear difference". With so few videos the rule could give no other label, whatever the size of the difference. It does not mean that the two are equally good.
- **False alarms.** At the same score threshold, UVH-26's precision was 0.235 and COCO's 0.350. UVH-26's is lower by more than the 0.05 that the rule allows. With both set to the same precision, the recall difference is +0.162: the lead is smaller, so part of it comes with false alarms.
- **Bigger images.** At image size 1280 the recalls are 0.517 (UVH-26) and 0.359 (COCO), a difference of +0.158: the same detector is ahead.
- **Near against far (Q1).** Far recall minus near recall was +0.051 [−0.052, +0.267] for COCO and −0.142 [−0.302, +0.218] for UVH-26, over 3 videos. COCO's gap minus UVH-26's was +0.193 [+0.048, +0.250]. So only COCO misses a larger share of the two-wheelers near a bus or truck than of those far from one, in these 3 videos. COCO's interval includes zero, so that may be chance. Box size may play a part: see the table by box height.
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
- **Run time:** the timing on `task_tunnel` estimated 2.4 hours for both detectors at both sizes. The real run took about 3 hours, with one video started twice. k does not change, because the rule fixes it from the estimate.

**Order of events** (Indian time, 23 Dec 2026):

| Time | What happened |
|---|---|
| 02:04 | Pre-registration stamped and merged (pull request #6), before either of the study's two detectors ran on a FastTracker frame. Version 1 had already run an older one, YOLOv8m, on these videos (see Limits) |
| 02:26 | Frame checks and timing recorded (#9). The frame check failed because of a flaw in the check (deviation 1) |
| 10:47 | The team's approval of deviation 1 recorded (#13) |
| 10:48–11:23 | Detection at image size 640 (its last file was written at 11:22:59) |
| 11:09–11:14 | Loader stage for our clips stamped (#15); exploratory and report scripts merged (#16, #17) |
| 11:23–12:40 | Detection at image size 1280, first run. It stopped when the Claude session that had started it ended. COCO's 7 files were already done; UVH-26's first video was not, and was started again |
| 11:30 | The plan for the mostly-hidden check and the software list merged (#18) |
| 11:44–11:45 | The paper skeleton, with a sentence for every possible verdict (#21), and the rule for when our clip list closes (#22) |
| 12:41–13:52 | Detection at image size 1280, resumed with the same command: UVH-26's 7 videos. Each file is written only after its video's last frame, so no file mixes the two runs |
| 13:34 and 13:48 | The sentences around the numbers fixed, as a program that picks them from the result (#31), and four of them corrected (#32) |
| 13:52 | The sha256 of all 28 detection files recorded |
| 13:52–14:00 | The analysis, run once |
| 15:57–16:08 | The exploratory result without the unchecked stretch, then the tables and the sentences on this page |

Pull requests #6 to #32 were made in the private repository where this version was developed. Their merge commits are in this repository's history, signed by GitHub.

## Deviations

1. **The frame check** (`docs/v2_detection_deviations.md`, deviation 1).
   - The pre-registered check failed 11 of 12 videos, because ties always went to the most negative shift.
   - A sharper check and an eye check on 18 frames show the frames line up. The team approved using all 7 study videos.
   - One stretch can't be checked either way: frames 487–670 of `task_night_right_turn_pedestrian_occlusion`. The exploratory result without it is below.

No other change was made to the stamped code, rules or numbers.

## Results

<!-- made by detstudy_result_doc.py: tables -->
Made by `tools/detstudy_report.py` from `detstudy/results.json`. Score threshold 0.25.

Videos used: task_day_occlusion, task_day_right_turn, task_day_right_turn_occlusion, task_night_far_objects, task_night_occlusion, task_night_right_turn_pedestrian, task_night_right_turn_pedestrian_occlusion. Left out: none.

### Primary comparison (Q2)

| Group | Videos | Boxes | Objects | Recall UVH-26 | Recall COCO | UVH-26 minus COCO | 95% CI, videos | 95% CI, objects | Videos higher (UVH-26 / COCO) | Sign test p | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Near, visible or partly hidden | 3 | 1198 | 10 | 0.316 | 0.111 | +0.205 | [+0.153, +0.249] | [+0.000, +0.326] | 3 / 0 | 0.250 | no clear difference |

### The other groups and checks (secondary: no verdict of their own)

| Group | Videos | Boxes | Objects | Recall UVH-26 | Recall COCO | UVH-26 minus COCO | 95% CI, videos | 95% CI, objects | Videos higher (UVH-26 / COCO) | Sign test p | Pre-registered rule, for comparison only |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Near, visible | 3 | 803 | 10 | 0.430 | 0.153 | +0.276 | [+0.235, +0.304] | [+0.000, +0.389] | 3 / 0 | 0.250 | no clear difference |
| Near, partly hidden | 2 | 378 | 7 | 0.069 | 0.026 | +0.042 | [+0.015, +0.057] | [+0.000, +0.128] | 2 / 0 | 0.500 | too few boxes or videos: descriptive only |
| Far, visible or partly hidden | 7 | 12849 | 21 | 0.193 | 0.230 | -0.037 | [-0.211, +0.082] | [-0.140, +0.043] | 4 / 2 | 0.688 | no clear difference |
| Primary group at equal precision (thresholds UVH-26 0.250, COCO 0.140) | 3 | 1198 | 10 | 0.316 | 0.154 | +0.162 | [+0.045, +0.205] | [-0.003, +0.290] | 3 / 0 | 0.250 | – |
| Primary group at image size 1280 | 3 | 1198 | 10 | 0.517 | 0.359 | +0.158 | [-0.231, +0.329] | [-0.220, +0.453] | 2 / 1 | 1.000 | no clear difference |

Precision at 0.25: UVH-26 0.235, COCO 0.350. Equal-precision target 0.235. At image size 1280: UVH-26 0.266, COCO 0.487.

### Primary comparison, video by video

| Video | Boxes, every frame | Boxes, evaluated | Recall UVH-26 | Recall COCO | UVH-26 minus COCO |
|---|---|---|---|---|---|
| task_day_occlusion | 308 | 308 | 0.295 | 0.143 | +0.153 |
| task_day_right_turn | 669 | 669 | 0.315 | 0.102 | +0.214 |
| task_night_right_turn_pedestrian_occlusion | 221 | 221 | 0.344 | 0.095 | +0.249 |

### Q1: far recall minus near recall

| Hidden-share band | Videos | Near boxes | Far boxes | COCO near | COCO far | COCO gap (far minus near) | UVH-26 near | UVH-26 far | UVH-26 gap | COCO gap minus UVH-26 gap |
|---|---|---|---|---|---|---|---|---|---|---|
| visible or partly | 3 | 1198 | 9819 | 0.111 | 0.162 | +0.051 [-0.052, +0.267], p = 1.000 | 0.316 | 0.174 | -0.142 [-0.302, +0.218], p = 1.000 | +0.193 [+0.048, +0.250], p = 0.250 |
| visible | 3 | 803 | 7411 | 0.153 | 0.213 | +0.060 [-0.079, +0.261], p = 1.000 | 0.430 | 0.219 | -0.211 [-0.435, +0.224], p = 1.000 | +0.271 [+0.035, +0.356], p = 0.250 |
| partly | 2 | 378 | 2408 | 0.026 | 0.004 | -0.022 [-0.035, -0.016], p = 0.500 | 0.069 | 0.035 | -0.033 [-0.073, +0.109], p = 1.000 | +0.011 [-0.145, +0.058], p = 1.000 |

### Recall by box height (visible or partly hidden)

| Height (px) | Near or far | Boxes, evaluated | Recall COCO | Recall UVH-26 |
|---|---|---|---|---|
| h<32 | far | 858 | 0.000 | 0.001 |
| h<32 | near | 256 | 0.000 | 0.352 |
| 32<=h<64 | far | 3904 | 0.013 | 0.048 |
| 32<=h<64 | near | 415 | 0.000 | 0.246 |
| h>=64 | far | 8087 | 0.359 | 0.283 |
| h>=64 | near | 566 | 0.276 | 0.355 |

### Recall by video, hidden-share band and near or far

| Video | Hidden-share band | Near or far | Boxes, evaluated | Recall COCO | Recall UVH-26 |
|---|---|---|---|---|---|
| task_day_occlusion | mostly | far | 73 | 0.041 | 0.000 |
| task_day_occlusion | partly | far | 475 | 0.002 | 0.162 |
| task_day_occlusion | partly | near | 133 | 0.038 | 0.053 |
| task_day_occlusion | visible | far | 2704 | 0.413 | 0.476 |
| task_day_occlusion | visible | near | 175 | 0.223 | 0.480 |
| task_day_right_turn | mostly | far | 628 | 0.000 | 0.000 |
| task_day_right_turn | mostly | near | 661 | 0.009 | 0.011 |
| task_day_right_turn | partly | far | 1933 | 0.005 | 0.004 |
| task_day_right_turn | partly | near | 245 | 0.020 | 0.078 |
| task_day_right_turn | visible | far | 4248 | 0.070 | 0.018 |
| task_day_right_turn | visible | near | 424 | 0.149 | 0.453 |
| task_day_right_turn_occlusion | visible | far | 60 | 0.967 | 0.983 |
| task_night_far_objects | partly | far | 16 | 0.000 | 0.000 |
| task_night_far_objects | visible | far | 942 | 0.049 | 0.085 |
| task_night_far_objects | visible | near | 13 | 0.077 | 0.077 |
| task_night_occlusion | partly | far | 59 | 0.000 | 0.000 |
| task_night_occlusion | visible | far | 348 | 0.000 | 0.000 |
| task_night_right_turn_pedestrian | mostly | near | 76 | 0.000 | 0.000 |
| task_night_right_turn_pedestrian | partly | far | 551 | 0.940 | 0.368 |
| task_night_right_turn_pedestrian | partly | near | 19 | 0.842 | 0.632 |
| task_night_right_turn_pedestrian | visible | far | 1054 | 0.704 | 0.408 |
| task_night_right_turn_pedestrian | visible | near | 7 | 0.857 | 0.286 |
| task_night_right_turn_pedestrian_occlusion | partly | near | 17 | 0.000 | 0.412 |
| task_night_right_turn_pedestrian_occlusion | visible | far | 459 | 0.362 | 0.562 |
| task_night_right_turn_pedestrian_occlusion | visible | near | 204 | 0.103 | 0.338 |

### Check: mostly hidden boxes

1438 evaluated boxes; recall COCO 0.006, UVH-26 0.005. Both at or below 0.3, as expected.

### Exploratory: without frames 487–670 of `task_night_right_turn_pedestrian_occlusion`

Image size 1280: 0 ground-truth boxes left out, 0 of them near and visible or partly hidden. Precision without the stretch: UVH-26 0.267, COCO 0.487.

| Group | Videos | Boxes | Objects | Recall UVH-26 | Recall COCO | UVH-26 minus COCO | 95% CI, videos | 95% CI, objects | Videos higher (UVH-26 / COCO) | Sign test p | Pre-registered rule, for comparison only |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Primary | 3 | 1198 | 10 | 0.517 | 0.359 | +0.158 | [-0.231, +0.329] | [-0.220, +0.453] | 2 / 1 | 1.000 | no clear difference |
| Near visible | 3 | 803 | 10 | 0.684 | 0.483 | +0.200 | [-0.434, +0.483] | [-0.394, +0.532] | 2 / 1 | 1.000 | no clear difference |
| Near partly | 2 | 378 | 7 | 0.153 | 0.101 | +0.053 | [+0.038, +0.061] | [-0.056, +0.210] | 2 / 0 | 0.500 | too few boxes or videos: descriptive only |
| Far | 7 | 12849 | 21 | 0.404 | 0.533 | -0.129 | [-0.256, +0.031] | [-0.368, +0.056] | 2 / 4 | 0.688 | no clear difference |

Image size 640: 0 ground-truth boxes left out, 0 of them near and visible or partly hidden. Precision without the stretch: UVH-26 0.236, COCO 0.350.

| Group | Videos | Boxes | Objects | Recall UVH-26 | Recall COCO | UVH-26 minus COCO | 95% CI, videos | 95% CI, objects | Videos higher (UVH-26 / COCO) | Sign test p | Pre-registered rule, for comparison only |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Primary | 3 | 1198 | 10 | 0.316 | 0.111 | +0.205 | [+0.153, +0.249] | [+0.000, +0.326] | 3 / 0 | 0.250 | no clear difference |
| Near visible | 3 | 803 | 10 | 0.430 | 0.153 | +0.276 | [+0.235, +0.304] | [+0.000, +0.389] | 3 / 0 | 0.250 | no clear difference |
| Near partly | 2 | 378 | 7 | 0.069 | 0.026 | +0.042 | [+0.015, +0.057] | [+0.000, +0.128] | 2 / 0 | 0.500 | too few boxes or videos: descriptive only |
| Far | 7 | 12849 | 21 | 0.193 | 0.230 | -0.037 | [-0.211, +0.082] | [-0.140, +0.043] | 4 / 2 | 0.688 | no clear difference |
<!-- end: tables -->

Figure: `runs/v2/detstudy/fig_recall_by_video.png`, made by `tools/detstudy_figure.py` from `results.json`.

## What it shows

<!-- made by detstudy_result_doc.py: what it shows -->
- **The direction is not the same everywhere.** In the main comparison UVH-26 is ahead. UVH-26 is ahead for two-wheelers near and visible, near and partly hidden, near at equal precision and near at image size 1280. COCO is ahead for two-wheelers far. 4 of these 5 look at the same near boxes again, so they are not independent evidence.
- **The videos agree.** UVH-26 is higher in all 3.
- **The interval over videos leaves out zero,** but it comes from 3 videos. Resampling so few gives only a handful of different draws, so the interval is a rough guide and not a test.
- **The stretch we could not check for timing does not decide it.** Without frames 487–670 of that video the difference is +0.205, against +0.205 with them.
- **What it cannot show.** It cannot confirm or reject our hypothesis that Indian training data helps near buses and trucks. That is the job of our own clips. Their code, thresholds and decision rule are stamped, and this result changes none of them.
<!-- end: what it shows -->

## Added after seeing the result

The sentences above were fixed before the analysis ran. They leave out two facts that a reader needs:

- **The lower precision alone would have ruled out a win.** UVH-26's precision is about 0.11 below COCO's, and the rule allows 0.05. So even if many more videos had pointed the same way, the rule would not have called UVH-26 higher. Our own clips are judged by the same rule.
- **At image size 1280 the lead is not steady.** UVH-26 is higher in 2 of 3 videos there, and the interval over videos runs from −0.231 to +0.329.

## Limits

- **Three videos.**
  - Only 3 videos reach 50 near boxes, and together they hold 10 two-wheelers.
  - The smallest possible sign-test p is 0.25, so no verdict here can be stronger than "no clear difference".
- **Not a blind test.**
  - Version 1 had already run YOLOv8m, also trained on COCO, on these videos. What it missed near buses and trucks led to this study's question, and most of those misses (31 of 37) are in the 3 videos of the main comparison.
  - So a low COCO recall was to be expected here, and the comparison may lean towards UVH-26.
  - The pre-registration says that no detector had run on these videos. That is wrong; the correction is in `docs/v2_detection_deviations.md`. Our own clips are not affected.
- **Outside UVH-26's training data.** UVH-26 was trained on Bengaluru CCTV images, and FastTracker is filmed elsewhere. So on FastTracker the Indian detector is tested away from the kind of footage it learned from. Our clips are closer to it.
- **Rider boxes.** FastTracker boxes a rider apart from the vehicle. The study joins them with a fixed rule (pre-registration, Section 6), and a wrong join can turn a hit into a miss.
- **Two versions of each box.** The hidden share (Eq. 1) uses the bare FastTracker boxes, while near or far uses the joined boxes (pre-registration, Section 7).
- **The eye check** has been looked at by Claude only so far.
- **Frames 487–670** of one night video can't be checked for timing. See the exploratory result.
