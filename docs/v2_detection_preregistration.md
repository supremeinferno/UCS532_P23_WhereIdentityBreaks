# Detection study: pre-registration

Written on 23 Dec 2026, before any detector ran on any FastTracker frame. The rules are below; the numbers are in `configs/default.yaml` under `detection_study`.

**Code:**
- `p23/detstudy.py`: the analysis.
- `tools/detstudy_run.py`: runs the stages on FastTracker.
- `tools/test_detstudy.py`: tests on made-up boxes.

**Stamp:** `runs/v2/detstudy/prereg_hashes.txt` holds the sha256 of:
- this document;
- the three code files;
- the source of the 13 functions they use from `p23/core.py` and `p23/data.py`;
- the config section.

The runner refuses every stage after unpacking (frame check, timing, detection, analysis) if any of them has changed.

## 1. Questions

In the ride-along test, 37 of the 64 target objects were never tracked before they went behind a bus or truck, so there was no identity to keep (`docs/v2_ridealong_result.md`). That points to detection, so the next questions are about detection:

- **Q1.** Are two-wheelers near a bus or truck missed more often than two-wheelers far from one, even when they are mostly visible?
- **Q2.** Does a detector trained on Indian traffic (UVH-26) miss fewer of them than the same detector trained on COCO?

## 2. What was known when this was written

Only the ground truth and the two checkpoints' own records. Both checkpoints were read without running their code: class lists, training image size 640, and no unsafe content.

Ground-truth counts on FastTracker, made with the study code itself. Two-wheeler means bike or motorbike, outside the ignore regions; "near" is defined in Section 7.

| | Boxes | Videos | Objects |
|---|---|---|---|
| All two-wheeler boxes | 15,524 | 7 | 21 |
| Near a bus or truck, visible | 823 | 5 | 13 |
| Near a bus or truck, partly hidden | 414 | 4 | 11 |
| Mostly hidden (left out of the tests) | 1,438 | | |

Near boxes per video (visible or partly hidden), over every frame:

| Video | Near boxes |
|---|---|
| `task_day_right_turn` | 669 |
| `task_day_occlusion` | 308 |
| `task_night_right_turn_pedestrian_occlusion` | 221 |
| `task_night_right_turn_pedestrian` | 26 |
| `task_night_far_objects` | 13 |
| The other two study videos | 0 |

**What follows from this:**
- Exactly 3 FastTracker videos reach 50 near boxes, the first three above: 1,198 boxes of 10 two-wheelers. The same 3 also reach 50 far boxes. These are the videos for the primary test and for Q1.
- The minimum sizes count boxes in every frame, so the frame step k chosen later cannot change which videos take part.
- With 3 videos, the smallest possible sign-test p-value is 0.25.
- So the FastTracker run can describe, but it cannot confirm anything. It is reported in full as a first look.
- The confirmatory test is our own Indian clips, analysed with the same code and the same rules (Section 11).

## 3. Data

- **FastTracker-MOT, 7 study videos:** every video with a two-wheeler. They are listed in the config.
  - Frames come from the official release (commit `7e16fad…`). Each zip is checked against its sha256 before unpacking.
  - Ground truth comes from the pinned release, and its sha256 is checked when loading.
- **Timing video:** `task_tunnel`, which has no two-wheelers. Timing runs only on it.
- **Our Indian clips:** used once they are annotated (Section 11).
- **Not used:** UVH-26's own validation images. The UVH-26 model was chosen on them, so it would be graded on home ground.

## 4. Frame checks, done before any two-wheeler result

1. **Count:** the number of images must equal `seqLength`.
2. **Alignment:** do the frames line up in time with the ground truth?
   - Take 40 frames spread over each video, in 8 segments.
   - Run the COCO detector with only car, bus and truck switched on, so no two-wheeler box is produced.
   - For every time shift from −30 to +30 frames, measure the share of detections that match a ground-truth car, bus or truck.
   - **Pass:** the best shift over the whole video is within ±1 frame, and no segment that shows a clear peak is off by more than 2 frames.
   - **No clear peak** (for example, only parked cars): ground-truth boxes are drawn on 3 frames and checked by eye. The result goes into `frames.json` before detection.
3. **A video that fails** may be fetched from the mirror at its pinned commit and checked again. If it still fails, it is left out. Either way, this is recorded before detection.

## 5. Detectors

| | COCO | UVH-26 |
|---|---|---|
| Model | YOLO11-X, Ultralytics release v8.3.0 | YOLO11-X, UVH-26 model repository, commit `50cab974…` |
| sha256 | `7bc158aa…` | `60a619d2…` |
| Trained at | 640 | 640 |
| Two-wheeler classes | bicycle, motorcycle | Two-wheeler, bicycle |

- **Image size:** 640 for the primary test; 1280 as a secondary check.
- **Detector settings:** every box with a score of at least 0.05 is cached. NMS IoU is 0.7, and at most 300 boxes per frame.
- **Device:** the Mac's GPU (MPS), if it agrees with the CPU on 5 timing frames. Agreeing means that every box scoring at least 0.30 on one device has a box of the same class on the other, within 2 px and 0.02 in score. Boxes close to the 0.25 cut-off are not compared. Otherwise the CPU is used.
- **Frames:** every k-th frame. k is the smallest whole number for which the estimated run (both detectors, both sizes) fits in 12 hours. It is fixed from the timing on `task_tunnel` alone.

## 6. Matching

- **Two-wheeler classes:**
  - ground truth: bike and motorbike on FastTracker; two-wheeler and cycle on our clips;
  - detectors: as in the table above.
- **Left out:** FastTracker's `pm` (personal mobility) boxes have no counterpart in either detector. Detections on them count neither as hits nor as false alarms.
- **Riders:** the two label sets box riders differently.
  - FastTracker boxes the rider apart from the vehicle. Its motorbike boxes have a median height/width of 0.93, against 1.55 for UVH-26's two-wheelers.
  - UVH-26 and our own labels put riders inside the box.
  - So a person box **rides** a vehicle box when all three hold:
    1. they overlap horizontally by at least half the narrower box's width;
    2. the person's bottom edge lies between the vehicle's top and its bottom plus 10% of its height;
    3. the person's top edge is above the vehicle's.
  - A person who fits several vehicles rides the one they overlap most. The **joined box** covers the vehicle and its riders.
  - This applies to FastTracker's ground-truth person boxes and to COCO person detections with a score of at least 0.25.
  - On our clips the riders are already inside the box, so nothing is joined there. Pedestrians are never joined.
- **Match:** a detection matches a ground-truth box if the best IoU over bare and joined boxes, on both sides, is at least 0.5.
  - Matching is one-to-one and greedy, highest score first.
  - Boxes whose centre lies in an ignore region are left out, on both sides.
- **Recall** of a group of boxes = matched ground-truth boxes ÷ all ground-truth boxes in the group.
- **Precision** = matched ÷ (matched + unmatched), over all two-wheeler detections in the study videos at the same score threshold.

## 7. Groups

- **Hidden share** (Eq. 1, as in the protocol):
  - visible: below 0.25;
  - partly hidden: 0.25 to below 0.9;
  - mostly hidden: 0.9 or more.
- **Near:** the gap to the nearest bus or truck box is at most 1 × the two-wheeler's box height. Boxes that overlap have a gap of 0.
  - Gap and height are measured on the joined box (vehicle plus riders). That way "near" means the same on FastTracker, where riders are boxed apart, as on our clips.
  - Known difference: the hidden share (Eq. 1) is computed on the bare FastTracker boxes, as in the protocol.
  - Bus or truck means bus_small, bus_big, truck_small, truck_big or heavy_equipment on FastTracker, and bus, truck or mini-bus on our clips.
  - Otherwise the box is **far**.
- **Mostly hidden boxes** are left out of every test, because no detector can be expected to find them. Their recall is reported as a check. If it is above 0.3, we look for an alignment or matching error before reporting anything else.

## 8. Primary test (Q2)

- **Quantity:** UVH-26's recall minus COCO's recall, at a score of 0.25, on near two-wheeler boxes with a hidden share below 0.9.
- **Unit:** the video. Videos with fewer than 50 such boxes, counted over every frame, are left out. On FastTracker that leaves the 3 videos named in Section 2.
- **Test:**
  - an exact two-sided sign test over videos;
  - a 95% interval from resampling whole videos (10,000 times, seed 0).
- **Verdict:**
  - **UVH-26 higher:** p < 0.05, the interval is above 0, and UVH-26's precision is no more than 0.05 below COCO's.
  - **COCO higher:** the same, the other way round.
  - **No clear difference:** anything else.
  - **Descriptive only:** fewer than 3 videos or 200 boxes.
- On FastTracker the verdict can only be "no clear difference" or "descriptive only" (Section 2). We will say so.

## 9. Secondary analyses (reported in full, without a verdict of their own)

1. **Other groups:** the same comparison for near-visible and near-partly boxes separately, and for far boxes.
2. **Q1, near versus far:** for each detector, far recall minus near recall. Also how much bigger COCO's gap is than UVH-26's.
   - Done for visible plus partly hidden boxes together, and for each group separately.
   - Only videos with at least 50 boxes both near and far, counted over every frame, are used.
3. **Equal precision:** each detector at the lowest score threshold (0.05 to 0.95, in steps of 0.01) whose precision reaches the lower of the two at 0.25. Then the primary comparison is repeated.
4. **Image size 1280:** the primary comparison repeated at this size.
5. **Box height:** recall by height (below 32, 32–64, 64 px or more) and near/far. This checks whether "near" just means "small".
6. **Per video:** every number, video by video.
7. **Per object:** intervals from resampling objects instead of videos, shown next to the video intervals. They carry no verdict, because objects in one video are not independent.

## 10. Deviations

Anything not listed here is exploratory and will be labelled that way. Any change after the stamp, such as a bug fix in the stamped code, is reported in the result doc with its reason and its effect on the numbers.

## 11. Our Indian clips: the confirmatory test

- The rules frozen here apply to our clips unchanged: this document, `p23/detstudy.py` and the config section, including its `own` entry.
- The runner stage that loads our clips does not exist yet. It gets its own stamp before any detector sees one of our clips. That stamp must show `p23/detstudy.py` and every decision number unchanged.
- The sign test can reach p < 0.05 only with at least 6 eligible clips (6 out of 6 gives p = 0.031). We aim for at least 10 clips with 50 or more near boxes each. The pilot's count of near boxes per minute sets how much video that needs.
