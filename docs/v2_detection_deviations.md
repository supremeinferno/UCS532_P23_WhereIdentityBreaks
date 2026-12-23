# Detection study: deviations from the pre-registration

This records every departure from `docs/v2_detection_preregistration.md` (stamped and merged on 23 Dec 2026), each with its reason, in the order it happened. Nothing here changes the stamped files. The last section corrects what the pre-registration says about earlier detector runs.

## 1. The frame-alignment check: approved by the team on 23 Dec 2026

**What the pre-registration says (Section 4).**
- 40 frames per video, in 8 segments of 5.
- For shifts of −30 to +30 frames, count the share of car, bus and truck detections that match the ground truth at IoU ≥ 0.5.
- A video passes if the best shift over the whole video is within ±1 frame and no segment with a clear peak is off by more than 2 frames.
- A video with no clear peak is checked by eye: ground-truth boxes drawn on 3 frames.
- A failing video may be refetched from the mirror and checked again; if it still fails, it is left out.

**What happened.**
- The frame counts match in all 12 videos.
- The alignment check failed 11 of 12 videos (`runs/v2/detstudy/frames.json`). Only `task_day_occlusion` passed.
- Over the whole video, all 7 study videos had their best shift within ±1 frame (0, 0, +1, 0, 0, +1 and −1). They failed only on the segment rule.
- Following the rule would leave 1 of the 7 study videos.

**Why the check failed, not the frames.**
- When several shifts tie for the highest score, the check reports the first one, and its list of shifts starts at −30. So a tie is always reported as the most negative of the tied shifts.
- In the 6 failed study videos, the check flagged 19 segments. In 18 of them, shift 0 scored exactly as high as the shift that was reported.
- The one segment that really scored higher away from 0 is in `task_night_right_turn_pedestrian_occlusion`, frames 487–670: +3 frames, 0.881 against 0.847 at shift 0, from 5 frames.
- Across all 12 videos, 78 segments reported a shift other than 0. 61 of these were ties with shift 0, all of them on the negative side.
- Ties are common because at shift 0, 86–96% of detections already match. Vehicles move only a few pixels per frame, so a box still overlaps its ground truth at IoU ≥ 0.5 over several shifts, and with 5 frames per segment the share often takes the same value at several shifts.
- The "clear peak" test compares the highest score with the lowest over the whole ±30 range. Far shifts always score low, so a flat top still counts as a clear peak.
- This flaw was missed in the review before the stamp.
- Fetching the mirror's frames would not help: the same check would give the same ties.

**Exploratory diagnostic.** `tools/detstudy_align_diag.py`; results in `runs/v2/detstudy/align_diag/align_diag.json`.
- Car, bus and truck boxes only, so no two-wheeler output exists.
- 120 frames per video.
- One-to-one matching, then the mean IoU over ground-truth boxes that move at least 2 px per frame.
- The best shift is bootstrapped over frames.

| Video | Best shift | 95% range of the best shift | Mean IoU at −1 / 0 / +1 |
|---|---|---|---|
| `task_day_occlusion` | 0 | −1 to 0 | 0.805 / **0.808** / 0.757 |
| `task_day_right_turn` | 0 | 0 to 0 | 0.848 / **0.903** / 0.835 |
| `task_day_right_turn_occlusion` | 0 | 0 to 0 | 0.744 / **0.767** / 0.753 |
| `task_night_far_objects` | 0 | 0 to 0 | 0.767 / **0.831** / 0.769 |
| `task_night_occlusion` | 0 | 0 to 0 | 0.815 / **0.848** / 0.792 |
| `task_night_right_turn_pedestrian` | 0 | 0 to +1 | 0.801 / **0.889** / 0.865 |
| `task_night_right_turn_pedestrian_occlusion` | 0 | 0 to 0 | 0.790 / **0.805** / 0.783 |
| The other 5 videos (not in the study) | 0 in 4; +1 in `task_tunnel` | within 0 to +1 | |

All 7 study videos peak at shift 0, and none of their ranges goes beyond ±1 frame.

**Eye check.** `tools/detstudy_eye_check.py`; frames chosen in `runs/v2/detstudy/eye_check/eye_check_frames.json`.
- The stamped runner lets a video into detection only if its verdict is "pass" or `frames.json` records `eye_check: "pass"` for it. The pre-registration keeps the eye check for videos with no clear peak, so using it for failed videos is part of this deviation.
- For each of the 6 failed study videos, 3 segments were used: the one that really scored higher away from shift 0 first, then the largest reported shifts. `task_day_right_turn` has only 2 flagged segments, so one unflagged segment was added. That makes 18 frames, 17 of them from flagged segments.
- In each segment, the frame used is the one where a visible ground-truth object moves fastest, since fast objects show a time shift best. Visible means a hidden share under 0.25 (Eq. 1) and fully inside the picture.
- The two fastest visible objects in that frame were cropped at full resolution. The crops show the ground-truth box at that frame (green) and the boxes 3 frames earlier (magenta) and 3 frames later (cyan). No detector output was drawn.
- Result: in all 18 frames, the objects fill the green boxes.
- In 16 of the 18 frames, at least one object moves fast enough (6–78 px per frame) that its boxes 3 frames away overlap the green box by IoU 0.75 or less. A shift of 3 frames would be plain to see there, and none is. This rules out the shifts reported for those 15 flagged segments (−3 to −30 frames).
- The other 2 frames show only big, slow vehicles, so even 3 frames cannot be judged by eye:
  - `task_night_occlusion` frame 1389, where the check reported −8;
  - `task_night_right_turn_pedestrian_occlusion` frame 556, in the one segment that really scored higher at +3.
- A shift of 1 frame cannot be seen by eye anywhere.
  - For the −8 segment, the stamped check itself scored shift 0 just as high (a tie).
  - For the +3 segment, see the segment check below.
  - For ±1 frame in every video, the evidence comes from the diagnostic.
- The pictures were looked at by Claude, the AI assistant that wrote the code, on 23 Dec 2026. They show dataset frames, so they are kept out of git, in `runs/v2/detstudy/eye_check/`. The script remakes them, and the team can look at them too.

**Segment check: `task_night_right_turn_pedestrian_occlusion`, frames 487–670.** Run with `tools/detstudy_align_diag.py --range 487-670 --n 60`, then `tools/detstudy_align_by_object.py`; the results are in `runs/v2/detstudy/align_diag/`.
- This is the one segment where the stamped check scored higher away from shift 0 (+3), and the eye check could not judge it.
- The sharper measure on 60 frames of the segment peaks at +2, with a bootstrap 95% range of +1 to +4. The mean IoU is 0.815 at shift 0 and 0.831 at +2.
- Almost all of this comes from two big buses creeping at 1.6 and 2.2 px per frame. Traffic there is stopped: the fastest visible object in the segment moves 6.3 px per frame.
- At these speeds, a shift of a few frames moves a bus box by a few pixels, which is within the noise of the boxes. This segment carries no usable timing evidence either way.
- For the same reason, an offset here would matter little. At 6.3 px per frame or less, a 2-frame offset moves a box by at most about 13 px, and it moves the same ground truth for both detectors.
- The segments on either side line up at shift 0 by eye, with vehicles moving 28–57 px per frame (frames 353 and 844).

**The deviation (approved by the team on 23 Dec 2026).**
- Use all 7 study videos.
- `frames.json` records `eye_check: "pass"` for the 6 failed study videos, with a note pointing here. It was edited in place: the frames stage was not run again. This change was merged before any detection run.
- No stamped file changes, and nothing else in the study changes.
- The 5 videos outside the study are not affected.
- The paper will report the failed check, its flaw, the diagnostic, the eye check and the segment check.
- The result doc will also show, as an exploratory check, the numbers without frames 487–670 of `task_night_right_turn_pedestrian_occlusion`.
  - The code for it, `tools/detstudy_explore.py`, was merged on 23 Dec 2026, before the stamped analysis first ran.
  - It drops that stretch's boxes and detections, so the stretch also leaves the minimum-size counts. It then reruns the primary comparison and the three other groups with the stamped code, at both image sizes.
  - It first checks that, with the stretch kept, it reproduces the stamped `results.json`.

**Status.** Approved by the team on 23 Dec 2026. It was recorded and merged before either of the study's two detectors ran on the study videos with two-wheeler classes switched on.

## Planned before the analysis ran: if the mostly-hidden check trips

Written on 23 Dec 2026, before the stamped analysis first ran, so before this study had any two-wheeler result.

**What is open.** The pre-registration (Section 7) says that if recall on mostly hidden boxes is above 0.3, "we look for an alignment or matching error before reporting anything else". It does not say how to look, or what follows if neither is found. This section fixes both before the number is known.

**Why the check could trip with no error at all.**
- Eq. 1 calls a box hidden when boxes with a lower bottom edge cover it. Where a bus is seen from an angle, its bottom edge can be lower in the image while a two-wheeler is in front of it or beside it.
- FastTracker keeps boxes on hidden objects.
- Either way, a detector can find a two-wheeler that Eq. 1 calls mostly hidden.

**The procedure.**
1. **Trigger.** The higher of the two detectors' recalls on mostly hidden boxes is above 0.3, at image size 640 and score 0.25 (`check_mostly_hidden` in `results.json`).
2. **Sample.** From the mostly hidden boxes in evaluated frames that either detector matched at 0.25: 30 drawn at random with seed 0, or all of them if there are fewer.
3. **Pictures.** `tools/detstudy_mostly_hidden.py` draws each box with its Eq. 1 occluder, the other ground-truth boxes, and both detectors' two-wheeler detections (and COCO's person detections) scoring 0.25 or more.
4. **Categories.** Each box goes in exactly one:
   - *depth-order error:* the two-wheeler is in front of or beside its Eq. 1 occluder, so it is not really hidden;
   - *alignment error:* the ground-truth boxes are off the objects in that frame;
   - *matching or code error:* the matched detection is not on this two-wheeler;
   - *other:* for example, it really is mostly hidden and a detector found the visible part.

   Claude sorts them first. A team member checks the sorting before the result is final.
5. **What follows.**
   - Only a matching or code error, or an alignment error, changes any number:
     - a code error is fixed;
     - a video with an alignment error is left out, as the pre-registration's Section 4 says for a video that fails its frame check.

     Either one is reported as a deviation, with the numbers before and after.
   - Depth-order errors go into Limits, with their share in the sample.
   - Everything else is reported unchanged, together with the outcome of this check.

If the check does not trip, nothing is drawn, and the result doc says so.

The software the analysis ran with is listed in `runs/v2/detstudy/env_lock.txt`, so the run on our own clips can use the same versions.

## Planned before any clip of ours existed: when the list of clips closes

Written on 23 Dec 2026, before filming began and before any detector ran on a clip of ours.

`docs/v2_detection_own_clips.md` §2 says every annotated clip counts, the pilot included. It does not say when the list of clips closes. Without a rule, clips could be added until the sign test passed. That is optional stopping, and it would make the p-value meaningless. The rule:

1. **The list closes when the `timing` stage runs on our clips.** `timing` records the list, and `detect` refuses any other (`tools/detstudy_own.py`). The confirmatory result is the run on that list, in `runs/v2/detstudy_own/`.
2. **The team decides when to run `timing` before seeing any detection on our clips.** Base the decision on the pilot's numbers (`tools/pilot_rate.py`): near boxes per minute tell how many clips should reach 50 near boxes. How many of those must favour the same detector is in `docs/v2_paper_skeleton.md` §5.
3. **Clips annotated after that run go into a second run with the same code, in its own output folder.**
   - Put the later clips in their own clips folder, for example `data/own_later/`, and run with `--clips data/own_later --out runs/v2/detstudy_own_later`. `manifest` takes every clip folder under `--clips`, so the confirmatory clips must not be in it.
   - Copy `runs/v2/detstudy_own/prereg_hashes.txt` into that output folder unchanged, so every stage checks the same stamp.
   - The second run is reported as exploratory (pre-registration §10), next to the confirmatory result.
   - It is never pooled into the confirmatory test.
4. **Ties.** The sign test drops clips where both detectors have exactly the same recall (`sign_test` in `p23/detstudy.py`). Counts of clips that must agree apply to untied clips.

## Planned before any clip of ours existed: how a clip is chosen

Written on 23 Dec 2026, before filming began and before any detector ran on a clip of ours.

`docs/v2_detection_own_clips.md` §2 says that every annotated clip counts. It does not say how the 30–60 seconds are chosen from a longer recording. Until now the labelling kit printed how many occlusions its pre-label model had seen, and suggested a busier stretch if there were few. That model is trained on COCO, like one of the two detectors we compare. Clips would have been picked by what a COCO-trained model can see, and that could favour that detector. The rule:

1. A person picks the stretch by eye, before any program has looked at the recording.
2. The filming log gives the recording, the start time and the reason.
3. The stretch is not changed because of what a detector finds in it.

The kit (`tools/pre_annotate.py`) no longer counts occlusions.

## Planned before any clip of ours existed: who looks at the pictures

Written on 23 Dec 2026.

The ethics application promises that no unblurred frame is uploaded to an online AI tool. Claude is one. Where this document says that Claude looked at pictures or sorts them, that holds for the public videos only. If a check on our own clips needs someone to look at pictures, the author does it.

## Known fault, not fixed yet: the loader would refuse every real clip

Found on 23 Dec 2026 by reading the source code of CVAT 2.87.0, before any clip existed.

- **What goes wrong.** `docs/v2_detection_own_clips.md` §3, check 5, compares the image size in the frames, in `clip.json` and in the CVAT export. CVAT names the image size in an export only if the task was made from a video. Our tasks are made from pictures (`frames.zip`), so their exports have none. The stamped reader then gives the size as 0×0, and the `manifest` stage refuses the clip with "image sizes differ".
- **Two things it would misread.** Both can happen by a slip of the mouse in CVAT, and the stamped reader notices neither: a box turned with its round handle is read as if it were straight, and a frame deleted in CVAT silently loses its boxes. The other tools now refuse such exports (`export_problems` in `p23/cvat.py`).
- **What it affects.** Nothing so far, because no clip has been filmed.
- **Why the tests missed it.** The made-up exports they used always named a size, and never had a turned box or a deleted frame.
- **What happens next.** The loader is stamped, so it stays as it is for now. A fix is prepared and tested, but not applied. After the first real export (annotation guide, Step 0), everything that does not fit is fixed at once, as one deviation with a new stamp, before any detector runs on a clip of ours.

## Also run: a rehearsal on three public videos outside the study

Done on 23 Dec 2026, after the analysis. It changes no rule, number or verdict.

To try out the tools for our own clips, from cutting a clip to the last table, both of the study's detectors ran at 640 and 1280 pixels on 20 seconds each of `task_day_left_turn`, `task_day_pedestrian_crossing` and `task_tunnel`. None of these videos is in the study, though its timing stage had already used `task_tunnel`. The pre-label model and the trackers ran on them as well.

- Every second car was labelled as a two-wheeler on purpose, so no number from the rehearsal means anything.
- We checked only that every step ran and that the built-in checks passed. No detection or tracking score was looked at, and none is kept in this repository.
- The loader described in the section above ran with the prepared fix, on a copy of the code. Without the fix it refuses CVAT's exports.

## Correction: what had been seen before the rules were fixed

Written on 23 Dec 2026, after the analysis. It changes no rule, number or verdict.

**What is wrong.** The pre-registration opens with "before any detector ran on any FastTracker frame". Its Section 2 says that only the ground truth and the two checkpoints' own records were known. The first lines of `p23/detstudy.py` and the comment on the timing video in `configs/default.yaml` make similar claims. All of these are stamped, so they stay as they were written.

**What is true.**
- **Neither of the study's two detectors had run on a FastTracker frame.** The UVH-26 weights were downloaded at 01:20 on 23 Dec and the COCO weights at 01:43, and the stamp was merged at 02:04. In between, the files were only opened to read their class lists and training settings. Version 1 never ran the UVH-26 detector, because it looked for the weights at a path that does not exist (commit bb03239).
- **Another detector had.** In November, version 1 ran YOLOv8m, trained on COCO, on all 12 videos, with bicycles and motorcycles among its classes (`results/detections/traffic`).
- **Its misses led to the question.** The ride-along test of 22 Dec used those boxes. In 37 of 64 cases, the small road user had never been tracked before it went behind a bus or truck, mostly because YOLOv8m had missed it or was unsure of it (`docs/v2_ridealong_result.md`). The pre-registration's Section 1 gives this as its reason, but Section 2 leaves it out.
- **The misses were in the same videos.** 31 of the 37 are in the 3 videos of the primary test. They include all 22 two-wheelers and e-scooters among the 37.

**What it means.**
- On FastTracker the study was not blind to how a COCO-trained detector does near buses and trucks. One had already missed many two-wheelers there, so a low COCO recall was to be expected.
- We chose the question because a COCO-trained detector did badly in these videos. That can tilt a comparison with another COCO-trained detector towards UVH-26.
- Nothing was known about UVH-26 on these videos.
- The verdict stays "no clear difference", and FastTracker stays a first look.
- Our own clips are not affected. None has been filmed yet, so no detector has seen one.
