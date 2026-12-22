# Detection study: deviations from the pre-registration

This records every departure from `docs/v2_detection_preregistration.md` (stamped and merged on 23 Dec 2026), each with its reason, in the order it happened. Nothing here changes the stamped files.

## 1. The frame-alignment check: proposed, awaiting the team's OK

**What the pre-registration says (Section 4).**
- 40 frames per video, in 8 segments of 5.
- For shifts of −30 to +30 frames, count the share of car, bus and truck detections that match the ground truth at IoU ≥ 0.5.
- A video passes if the best shift over the whole video is within ±1 frame and no segment with a clear peak is off by more than 2 frames.
- A failing video may be refetched from the mirror and checked again; otherwise it is left out.

**What happened.**
- The frame counts match in all 12 videos.
- The alignment check failed 11 of 12 videos (`runs/v2/detstudy/frames.json`). Only `task_day_occlusion` passed.
- Following the rule would leave 1 of the 7 study videos.

**Why the check failed, not the frames.**
- At shift 0, 86–96% of detections already matched in every video.
- The segments' best shifts scattered from -30 to +11 frames, often in both directions within one video.
- Vehicles move only a few pixels per frame, so a box still overlaps the ground truth at IoU ≥ 0.5 over several shifts. The share curve is flat near 0, and with 5 frames per segment, which shift wins is mostly noise.
- Fetching the mirror's frames would not help, because the same measure would be applied to them.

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
| The other 5 videos (not in the study) | 0 in 4; +1 in `task_tunnel` | within ±1 | |

All 7 study videos peak at shift 0, and none of their ranges goes beyond ±1 frame. The frames line up with the ground truth.

**Proposed deviation.**
- Use all 7 study videos, on the strength of this diagnostic.
- Change nothing else.
- The paper will report the failed pre-registered check, this diagnostic, and the reason for the change.

**Status.** Waiting for the team's OK before any detector runs on the study videos.
