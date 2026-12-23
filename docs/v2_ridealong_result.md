# v2 step 1: bug fixes and the ride-along test (22 Dec 2026)

Two pieces of work, both on the Korean FastTracker-MOT data (12 videos), on branch `v2-fixes-ridealong`. The code was committed on that branch:
- aabc327: bug fixes;
- 2d43f08: ride-along;
- a47c192: UVH-26 class map.

The two bug-fix commits are also on the public repo's main, as 54c0d03 and b26c3ec, with the same changes. The ride-along code is only in the private repo `UCS532_P23_v2`: as tested on `v2-fixes-ridealong`, and merged unchanged into the `v2` branch. Never push either branch to the public repo.

These notes are kept in the private repo only. The settings for the ride-along test were fixed in advance in `docs/v2_ridealong_preregistration.md`.

## Part 1: the bug fixes

| # | v1 problem | Fix | How big |
|---|---|---|---|
| 1 | Each video has one fixed "ignore region" box, a patch the annotators chose not to label. v1 scored it as a real object in every frame and gave it to the oracle as a free perfect detection. | The box is removed from the ground truth. Anything whose centre is inside it, ground truth or tracker box, is left out of the scoring, which is the usual "don't care" rule. | 19,480 fake boxes, 2.5% of all ground truth |
| 2 | Class names were never read: tables said "class 7". | They are read from each video's `labels.txt`. | Readability only |
| 3 | An object that left the picture and came back counted as fully hidden. | An event with missing boxes next to the image border is an exit, not an occlusion, so it is dropped. Events inside the ignore box are also dropped. | 1,000 → 993 events. The 64 target events are unchanged. |
| 4 | Error bars resampled single tracks. Tracks in one video share the camera and the traffic, so they are not independent, and the bars were too narrow. | Error bars now resample whole videos. The per-track version is kept as a second column. | Intervals 1.5 to 1.8 times wider |

The negative controls still pass after the fixes: a perfect tracker scores 100/100/100, and a single swap gives exactly 2 identity switches per video. These checks also confirmed that the scoring code works on the new Python and numpy versions.

**v1 against v2, same tracker settings.** The S intervals are 95% bootstrap intervals.

| Input | Tracker | HOTA v1 → v2 | IDF1 v1 → v2 | S v1 [track interval] | S v2 [video interval] |
|---|---|---|---|---|---|
| YOLOv8 | ByteTrack | 48.9 → 49.6 | 56.8 → 57.9 | 0.582 [0.529, 0.630] | 0.583 [0.505, 0.659] |
| YOLOv8 | SORT, 30-frame life | 44.3 → 44.9 | 49.8 → 50.8 | 0.614 [0.555, 0.667] | 0.616 [0.502, 0.704] |
| YOLOv8 | OC-SORT, 30-frame life | 44.9 → 45.5 | 50.4 → 51.3 | 0.626 [0.567, 0.679] | 0.629 [0.515, 0.717] |
| Oracle | OC-SORT, 30-frame life | 75.8 → 75.0 | 75.7 → 74.9 | 0.522 [0.482, 0.560] | 0.524 [0.450, 0.587] |

With YOLOv8 the metrics rise by about 1 point, because trackers are no longer charged for missing the fake object. With the oracle they fall by about 1 point, because it no longer gets that object for free. Survival hardly moves.

**Rechecked paired comparisons.** Four of v1's paired comparisons could be rechecked with video-level intervals. All four reach the same conclusion as before. One of them, OC-SORT − ByteTrack with perfect boxes, does not hold once ByteTrack's lifetime is truly matched; see the note below the table:

| Comparison | Input | Difference | v1 interval (tracks) | v2 interval (videos) |
|---|---|---|---|---|
| ByteTrack − SORT (matched life) | YOLOv8 | +0.019 | [−0.019, +0.057] | [−0.020, +0.074] |
| ByteTrack − SORT (matched life) | Oracle | +0.032 | [+0.014, +0.053] | [+0.017, +0.052] |
| OC-SORT − ByteTrack | YOLOv8 | −0.002 | [−0.043, +0.038] | [−0.066, +0.052] |
| OC-SORT − ByteTrack | Oracle | −0.024 | [−0.046, −0.006] | [−0.049, −0.003] |

**Note added on 23 Dec 2026: ByteTrack's extra frame.** The numbers above are unchanged. At the same lifetime setting, the official ByteTrack keeps a lost track one frame longer than SORT and OC-SORT do, and a track found again on that extra frame is lost at its next gap (`docs/v2_boxmot_pin.md`, Section 4). So "matched life" was not fully matched. ByteTrack was therefore run again on the same 12 videos with that extra frame removed:

| Comparison | Input | ByteTrack as published | Extra frame removed |
|---|---|---|---|
| ByteTrack − SORT | YOLOv8 | +0.019 [−0.020, +0.074] | +0.019 [−0.020, +0.074] |
| ByteTrack − SORT | Oracle | +0.032 [+0.017, +0.052] | +0.025 [+0.010, +0.045] |
| OC-SORT − ByteTrack | YOLOv8 | −0.002 [−0.066, +0.052] | −0.002 [−0.066, +0.052] |
| OC-SORT − ByteTrack | Oracle | −0.024 [−0.049, −0.003] | −0.017 [−0.042, +0.003] |

- **With real detections nothing changes:** there is no clear difference either way.
- **With perfect boxes, ByteTrack still beats SORT, by a little less.** Its lead over OC-SORT is no longer clear, because the interval now includes zero.
- **Few events decide this.** With perfect boxes, removing the extra frame costs ByteTrack 13 kept events and gives it 6 others.
- **The ride-along test is not affected.** Its primary comparison is OC-SORT with ride-along against plain OC-SORT, with no ByteTrack in it.
- v1's DanceTrack rows were not rechecked this way.
- This check is exploratory: it was made after the results were known. `tools/byte_extra_frame.py` makes the table, and first reproduces all 1,986 saved ByteTrack outcomes.

v1's SORT with a 1-frame life and its ByteTrack without the second round were not rerun, so predictions P1 and P4 are not rechecked yet.

**The UVH-26 class map is fixed** (commit a47c192). v1 looked for "2-Wheeler", "3-Wheeler" and "Cycle", but UVH-26 calls these classes "Two-wheeler", "Three-wheeler" and "Bicycle". As a result, 65% of the validation boxes were grouped as "other". An unknown class name now stops the run instead of being guessed.

The overall numbers are unchanged: 63,497 boxes, 8.08% at least half hidden. Only the per-class split changes. That split shows up in `summary.json` once the pipeline is rerun. The committed `results/summary.json` from v1 still shows the old, wrong split.

Corrected split on the UVH-26 validation set. The 95% intervals come from resampling whole images 2,000 times.

| Class | Boxes | At least half hidden | 95% interval |
|---|---|---|---|
| Three-wheelers | 10,467 | 10.3% | 9.6–11.0% |
| Two-wheelers | 30,211 | 8.8% | 8.4–9.2% |
| Cars | 13,642 | 7.5% | 7.0–8.0% |
| Buses and trucks | 8,426 | 4.2% | 3.8–4.7% |
| Bicycles | 681 | 2.6% | 1.5–3.9% |
| Other | 70 | 2.9% | 0–7.4% |

What the table shows:
- Two-wheelers and three-wheelers are hidden more often than cars, by 1.3 points (0.7 to 1.9) and 2.8 points (2.0 to 3.5).
- Bicycles are hidden least of all, 4.9 points below cars.
- In v1, all of these sat inside "other", which showed 9.1%.

These shares are descriptive only. They do not account for box size or where objects sit in the frame, so they show how often each class is hidden, not why.

**One v1 bug is still open:** the gap-sweep sampling takes the lowest class IDs instead of a stratified sample. v2 does not use the gap sweep.

## Part 2: the ride-along test

**The idea.** When a small road user disappears behind a bus or truck, move its lost track with the vehicle that hides it, so it is waiting where the object will come out. Three versions were tested:
- **Ride-along:** the object keeps its own motion relative to the bus, and waits at the bus's edge.
- **Locked:** the object is stuck to the bus. This is the 2005 Huang & Essa idea.
- **Free:** the object keeps its own motion relative to the bus, with no edge rule.

Each version was added to SORT and to OC-SORT and compared with the same tracker without it, with tracks kept for 30 or 90 frames. Inputs were the YOLOv8 detections and oracle boxes, which give perfect boxes while an object is visible. **Target events** are 64 occlusions of a person, bicycle, motorbike or e-scooter behind a bus or truck, in 7 of the 12 videos.

**Pre-registered verdict: NO-GO.**

| Primary comparison (YOLOv8, OC-SORT, 90-frame life, target events) | Ride-along | Plain OC-SORT |
|---|---|---|
| Kept their identity (of 27 events tracked by both) | 9 | 16 |
| Kept by this one only | 0 | 7 |
| Ended with another object's identity | 8 | 2 |

The difference is −0.26: exact McNemar p = 0.016 against ride-along, 95% video interval [−0.43, 0.00]. Three of the four safety checks failed as well; only the HOTA check held, with a drop of 0.14:
- survival over all events dropped by 0.03 (445 events tracked by both);
- identity switches rose from 499 to 518;
- target events that ended with another object's identity rose from 2 to 8.

**It also fails with perfect boxes.**

| | Ride-along | Plain tracker |
|---|---|---|
| OC-SORT, 90-frame life, oracle, target events kept | 47 / 64 | 59 / 64 |
| SORT, 90-frame life, oracle, target events kept | 14 / 64 | 59 / 64 |

All three versions lost or tied on target events in all 24 comparisons (2 inputs × 2 trackers × 2 lifetimes × 3 versions). **Ride-along never saved a target event that the plain tracker lost.** Over all events it saved a few but lost many more: with YOLOv8, OC-SORT and a 90-frame life, it saved 4 events and lost 18.

**Where the losses come from.** All of them are in the two **night videos at 15 fps**:

| Input | Target-event losses in the two 15 fps night videos |
|---|---|
| YOLOv8 | 7 of 7 |
| Oracle | 12 of 12 |

In the other five videos with target events, ride-along kept exactly as many as the plain tracker.

**Why it fails.** This was checked by tracing single events frame by frame. It is a real effect, not a code bug, and the free version isolates it.
- While attached, the hidden track copies the bus's changes of speed, and the noise in the tracker's estimate of that speed.
- In the traced video, task_night_occlusion_far_objects, the buses moved about 25 pixels a frame, and their estimated speed changed by up to about 16 pixels a frame during one occlusion.
- The hidden objects there were slow pedestrians, moving 0–4 pixels a frame, so following the bus pushed their tracks 100–300 px away.
- The plain tracker assumes the object keeps its own slow motion, which was right.
- For **two-wheelers**, ride-along changed nothing: with OC-SORT and oracle boxes, 22 of 26 were kept with it and without it.

The pre-registration hashes match the code the test ran on, commit 2d43f08 (see Files), so nothing in the method or the test was changed after the stamp.

## What actually limits identity here (exploratory, not pre-registered)

1. **How long a lost track is kept.** With oracle boxes, target events kept rise from 27/64 at a 30-frame life to 59/64 at 90 frames, for both SORT and OC-SORT. Fully hidden objects rise from 0.25 to 0.57. With YOLOv8 the rise is 7/27 → 16/27.
2. **The detector.** With YOLOv8, 37 of the 64 target objects were never tracked before they went behind the bus, so there was no identity to keep:

   | Class | Never tracked before the occlusion |
   |---|---|
   | Bicycles | 14 of 17 |
   | Motorbikes | 5 of 6 |
   | E-scooters | 3 of 3 |
   | Pedestrians | 15 of 38 |

   Over all events, 548 of 993 were never tracked.

   In the 5 frames before each of the 37 occlusions, the best-matching YOLO box shows why:

   | What YOLO found | Events |
   |---|---|
   | No box at all, a real miss. All 3 e-scooters are here: COCO has no e-scooter class. | 21 |
   | A matching box below the 0.5 confidence that the trackers use | 10 |
   | A badly fitting box, e.g. only the rider | 4 |
   | Detected, but the tracker had not yet confirmed the track | 2 |

   So 31 of 37 are detection failures, and a mismatch in how the boxes are drawn is a small part.

So on this data the motion model while hidden is not the bottleneck. The bottlenecks are small road users not being detected at all, and lost tracks being dropped too early. Keeping tracks longer is already known: it is ByteTrack's own buffer setting.

## What this means for v2

- **Ride-along should be dropped as v2's method.** Tuning it on the same Korean data until it works would be p-hacking, which is exactly what the pre-registration exists to prevent.
- A narrower version, for vehicles moving with the bus such as motorbikes beside it in traffic, cannot be judged here: two-wheelers already keep their identity 22 of 26 times. It could only be tested on new Indian footage, with a new pre-registration, and it is a long shot.
- **The evidence points to detection.** Small two-wheelers near large vehicles are mostly never detected by a COCO detector. The planned comparison of the UVH-26 Indian detector against COCO YOLO targets exactly this. It could become the core of v2, together with the dataset and the corrected protocol. The UVH-26 class map is now fixed; the study still needs the video frames (about 13 GB) and a GPU.
- The team chose this on 23 Dec 2026: v2's core is the benchmark plus this detection study.

## Files

**Code.** The bug fixes are also on the public repo's main. The ride-along files are only in the private repo, on `v2-fixes-ridealong` and, unchanged, on `v2`.
- `p23/core.py`, `p23/data.py`, `p23/pipeline.py`, `configs/default.yaml`: the bug fixes.
- `p23/ridealong.py`: the method.
- `tools/ridealong_test.py`: the experiment.

**Results:** `runs/v2/ridealong/`. The private repo holds the small files: `summary.json`, `paired.csv`, `survival.csv`, `trackeval_overall.csv`, `outcomes.csv.gz`, `v1_vs_v2_same_arms.csv` and the attachment logs. The raw tracker outputs (`te/`, 674 MB) are not committed. They stay on the computer that ran the test.

**Pre-registration hashes:** `runs/v2/prereg_hashes.txt`, recorded before the run. The four code files it lists match commit 2d43f08 exactly, so that commit is the code the test ran on.

Later commits changed those files. For example, a47c192 fixed the UVH-26 part of `data.py`, which the test does not use, and 5c79219 removed unused code from `core.py` and `data.py`. So in a newer checkout, `shasum -c` marks `core.py` and `data.py` as changed. This is expected. To check the run's code, compare against commit 2d43f08, for example `git show 2d43f08:p23/core.py | shasum -a 256`.

The code for both parts was written with an AI assistant (Claude). That must go in the AI-use statement, as in v1.
