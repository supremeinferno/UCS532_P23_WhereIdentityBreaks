# How we score trackers on FastTracker-MOT (corrected protocol, v2)

Status: 23 Dec 2026. These rules match the code on the private repo's `main`. The public repo's `main` (6fa305a) has the same scoring code but does not pin the data version (Section 1). Anything the code does not yet do is marked **to do**.

FastTracker-MOT is our outside test set: 12 Korean city-CCTV videos with public ground truth. Our own Indian clips will be scored with the same rules, plus hand-checked occlusion labels.

## 1. The data and its pinned version

**Source.** FastTracker benchmark (Hashempoor et al., arXiv 2508.14370, 2025). The official copy is the Hugging Face dataset `Hamidreza-Hashemp/FastTracker-Benchmark`, commit **`7e16fad855e64fae3fe7754f1bec8c8fbb50fd87`** (1 Mar 2026). It holds one zip per video under `train/`. The dataset card gives the licence as bigscience-openrail-m.

**What our code downloads.** The loader needs the unzipped MOT folder layout (`<video>/gt/gt.txt`, `img1/`), so the code downloads the mirror `Fleyderer/FastTracker-Benchmark-MOT`, whose latest commit is `c4069d2d2df8ceaff68c729f055dc6164d55d4c4` (17 Feb 2026). On 22 Dec 2026 we read each official zip at `7e16fad` and compared its `gt.txt` with our copy. **All 12 are byte-identical.**

**Why the version must be pinned.** The October 2025 release differs from the 2026 one in 8 of the 12 ground-truth files:
- parts of three videos are shifted in time, by 6 to 25 frames;
- rows past the end of the videos were removed (782,262 rows → 780,739).

Scores on the two releases cannot be compared.

**Content hashes.** These sha256 values of each `gt.txt` pin the data whichever site it comes from. Check your copy against them before any reported run.

| Video | sha256 of `gt/gt.txt` |
|---|---|
| task_day_left_turn | `d061e084186ac50a41dcf38b688817281186e3263b8f981b1c0589bbc2c8e002` |
| task_day_occlusion | `ea8f82e5c8e551d39533c2e93ad55672ce3f83baacdac8f0066def69eefb2523` |
| task_day_pedestrian_crossing | `09eb16646caca3b85a86d5c8a3e710941c8522131a16259b5c777c6dad7f03bf` |
| task_day_right_turn | `5c391ef775d8bcf356df2afce4e720ade0b09343b32f0e3808a34222fb12d2d7` |
| task_day_right_turn_occlusion | `cee24c878342dbd201bcfe474e8ba688b196f0d404cb2ee83c07d659bd2e403b` |
| task_day_right_turn_pedestrian | `83a7c3413247e8d308c73adbca5d1af2112aad2fd89e6ee716f9fb66cbdbbe2f` |
| task_night_far_objects | `b562c361bf458f91691d995833cb190e65f38f6d36e6699a425eaa06e0e2f786` |
| task_night_occlusion | `10ae8b9ea54db4a1a475d280ba49b3a21133ff351e7fb626ccaadc8808ed7c69` |
| task_night_occlusion_far_objects | `80e5a7a0b982cf769bae9d0340597a7dd15b9ca4a64eb93b2ce5c10e6bf27b7a` |
| task_night_right_turn_pedestrian | `3c2401dad33fb376812347ff657250530d5e71690030eb1a559f8b0c35967854` |
| task_night_right_turn_pedestrian_occlusion | `436da68b6faf4b8ca384266699b6ad22b54ec0ef61f7c4bfa925f218b5fd3340` |
| task_tunnel | `4b96c3be696735245827370dbf073e55041cffe03bae931b40fe11f64bcfd4b3` |

**Done (code).** `traffic.revision` is pinned to the mirror commit `c4069d2…`, and the loader checks the 12 hashes above every time it loads the data. A different `gt.txt` stops the run. The check is off only in the smoke test, whose stand-in videos reuse two of these names.

### The 12 videos

Boxes exclude the ignore box. "Full" and "target" are defined in Section 4.

| Video | fps | Size | Seconds | Tracks | Boxes | Boxes per frame | Events | Full | Target |
|---|---|---|---|---|---|---|---|---|---|
| day_left_turn | 30 | 1920×1080 | 65.4 | 131 | 64,743 | 33.0 | 77 | 19 | 0 |
| day_occlusion | 30 | 1920×1080 | 59.3 | 193 | 84,578 | 47.5 | 112 | 17 | 17 |
| day_pedestrian_crossing | 30 | 1920×1080 | 56.0 | 174 | 71,698 | 42.7 | 155 | 29 | 0 |
| day_right_turn | 30 | 1920×1080 | 60.9 | 118 | 75,693 | 41.4 | 177 | 75 | 20 |
| day_right_turn_occlusion | 30 | 1920×1080 | 59.8 | 88 | 66,769 | 37.2 | 25 | 15 | 3 |
| day_right_turn_pedestrian | 30 | 1920×1080 | 57.8 | 117 | 123,934 | 71.4 | 118 | 14 | 0 |
| night_far_objects | **15** | 1920×1080 | 59.7 | 75 | 24,904 | 27.8 | 128 | 35 | 4 |
| night_occlusion | 30 | 1920×1080 | 52.2 | 92 | 20,131 | 12.8 | 15 | 7 | 0 |
| night_occlusion_far_objects | **15** | 1920×1080 | 59.2 | 45 | 13,215 | 14.9 | 59 | 23 | 13 |
| night_right_turn_pedestrian | 30 | 1920×1080 | 57.0 | 94 | 102,811 | 60.1 | 59 | 16 | 6 |
| night_right_turn_pedestrian_occlusion | 30 | 1920×1080 | 61.4 | 98 | 90,876 | 49.4 | 44 | 15 | 1 |
| tunnel | 30 | **1280×720** | 60.0 | 22 | 21,907 | 12.2 | 24 | 9 | 0 |
| **All** | | | 708.7 | 1,247 | 761,259 | 39.1 | **993** | **274** | **64** |

**Classes.** Every video has the same `gt/labels.txt`. Class IDs are its line numbers, starting at 1:

1 person · 2 bus_small · 3 bus_big · 4 truck_small · 5 truck_big · 6 car · 7 bike · 8 motorbike · 9 ignore_region · 10 tractor · 11 trailor · 12 wheelchair · 13 heavy_equipment · 14 pm (personal mobility, such as e-scooters) · 15 umbrella

- Tractor, trailor, wheelchair and umbrella never occur.
- heavy_equipment occurs once: 2 tracks in day_left_turn.
- The `conf` and visibility columns are 1 in every row, so FastTracker has **no occlusion labels**. We compute occlusion ourselves (Section 4).

## 2. Ground-truth handling (the v1 fixes)

1. **The ignore box is not an object.** Each video has one `ignore_region` box (class 9) in every frame, 19,480 rows in all.
   - We remove it from the ground truth and keep it as a don't-care area.
   - Before scoring, we drop every ground-truth box **and** every tracker box whose **centre** lies inside that frame's ignore box.
   - v1 scored the ignore box as an object that every tracker missed, used it as a possible occluder, and gave it to the oracle as a detection.
2. **Class names** are read from each video's `labels.txt`. v1 printed "class 9" and so on.
3. **Every other row is scored, whatever its class.** The score is class-agnostic, and heavy_equipment is scored like any other object.

## 3. Scoring with TrackEval

- **Tool.** TrackEval at commit `12c8791b303e0a0b50f753af204249e622d0281a`, through its `MotChallenge2DBox` reader. That is only the plain-text box format; no MOTChallenge data is involved. Pre-processing is on.
- **One class.** Every remaining box is written as class 1 with its evaluation flag set, so there are no distractor classes and the score covers all road users together.
- **Metrics:**
  - HOTA, with DetA and AssA, averaged over IoU thresholds 0.05 to 0.95;
  - CLEAR (MOTA, ID switches, FP, FN), matched at **IoU ≥ 0.5**, TrackEval's default;
  - Identity (IDF1), also matched at **IoU ≥ 0.5**.
- **To do:** per-class scores. The current code does not produce them.

**Our numbers cannot be compared with the FastTracker paper's Table XI.** According to the official repository's evaluation code (read on 22 Dec 2026), that script:
- scores the ignore box as a real object;
- matches MOTA and IDF1 at IoU ≥ 0.1, not 0.5;
- produced numbers for a paper first posted in August 2025, before the 2026 ground-truth revision.

The paper's text and its Table XI also disagree with each other (MOTA 63.8 against 64.4). So every baseline must be re-run under this protocol, and published numbers must not be copied.

## 4. Occlusion and events

**Hidden share (Eq. 1).** For each ground-truth box in a frame, this is the share of its area covered by boxes whose **bottom edge is lower in the image**. For an elevated camera, a lower bottom edge means nearer the camera. The share runs from 0 to 1. The box covering it most is its **occluder**. The ignore box is never an occluder.

**Hidden frame.** The share is at least 0.5, **or** the object's track continues but has no box in that frame (a gap).

**Event.** A maximal run of hidden frames with a visible frame on both sides. A visible frame has a box and a share below 0.5.

**Events that are dropped:**
- An event containing a gap next to a box within 8 px of the image border. That is the object leaving the picture and coming back (5 events).
- An event whose box centre enters the ignore box in any frame (2 events).

**Occluder of an event.** The occluder at the event's most-hidden frame that has a box.

**Full occlusion.** The most-hidden frame is at least **90%** covered. A gap counts as 100% covered.

**Target event.** A small road user hidden behind a large vehicle:
- the hidden object is a person, bike, motorbike or pm;
- the occluder is a bus_small, bus_big, truck_small, truck_big or heavy_equipment.

**Counts on the pinned data:**
- **993 events**, of which **274 are full occlusions**.
- **64 target events** in 7 videos.
  - Hidden objects: 38 persons, 17 bikes, 6 motorbikes and 3 pm.
  - Occluders: 30 big buses, 9 small buses, 15 big trucks and 10 small trucks.
- Most events are not targets: people behind people, cars behind cars, and so on.

## 5. Outcome of one event for one tracker

1. **Matching.** In each frame, tracker boxes are matched to ground-truth boxes with the Hungarian method at IoU ≥ 0.5.
2. **Entry identity.** The tracker ID matched to the object in the last frame before the event that has a match, looking back at most **5 frames**.
3. **Outcome:**

| Outcome | Rule |
|---|---|
| untracked | no entry identity: the tracker never had this object, so there is nothing to lose |
| kept | the entry ID is matched to the object in any of the first **5 frames** after the event |
| switched | not kept, and some other ID was matched to it in those 5 frames |
| lost | nothing was matched to it in those 5 frames |

4. **Survival** S = kept ÷ (kept + switched + lost). Untracked events are left out.

**Frames, not seconds.** The 5-frame look-back and 5-frame window are counted in frames and are **not** scaled by frame rate: 0.17 s at 30 fps, 0.33 s at 15 fps. They are kept this way because the pre-registered ride-along test used them. Track lifetimes, in contrast, are set in seconds (Section 6).

## 6. Detector inputs and tracker settings

- **Oracle input.** Ground-truth boxes (score 1.0) of objects whose hidden share is below 0.5. It has no box while an object is hidden, so it tests association alone.
- **Detector input, as used in v1 and the ride-along test.** YOLOv8m with COCO weights, confidence ≥ 0.1, image size 1280, COCO classes person, bicycle, car, motorcycle, bus and truck. It is run once and the boxes are cached.
  - **To do (v2 plan):** YOLO11-X with COCO weights against YOLO11-X trained on UVH-26.
- **Trackers.** Official code at pinned commits: SORT `2236dff5…`, ByteTrack `d1bf0191…`, OC-SORT `8462e7e7…`.
  - **To do (v2 plan):** the 2023+ trackers in BoxMOT at a pinned version. Pinned on 23 Dec 2026 to BoxMOT 26.0.0 (`docs/v2_boxmot_pin.md`), with a runner (`tools/boxmot_run.py`) that agrees with the official OC-SORT and ByteTrack (Section 7 there). On this benchmark, any BoxMOT run is exploratory.
- **Track lifetime.** How long a lost track is kept. It is set in seconds and converted with each video's frame rate. The default is 1 s, ByteTrack's public default (30 frames at 30 fps, 15 at 15 fps). At the same setting, the official ByteTrack keeps a lost track one frame longer than SORT and OC-SORT do (`docs/v2_boxmot_pin.md`, Section 4).
- **No tuning on the test set.** FastTracker-MOT is test data only, so tracker settings come from each tracker's published defaults.
  - An exploratory check on these same 12 videos found a 3-second lifetime much better: 59 instead of 27 of the 64 target events kept, with oracle boxes.
  - That setting therefore **cannot** be picked here and then reported as a result here. Fix it on other data first, for example our own pilot clip, or report the full sweep of lifetimes.
  - On our own clips the choice is made in `docs/v2_protocol_own_clips.md` §6: nothing is tuned, the full sweep is reported, and the pilot clip is kept.

## 7. Statistics

- **Intervals** come from a video-level cluster bootstrap: 10,000 resamples of whole videos, seed 0.
- **Paired differences** resample the same videos for both trackers.
- **Paired yes/no outcomes per event** (kept or not) use the exact McNemar test.
- **The intervals are coarse.** There are only 12 videos, and only 7 contain target events, so a few videos carry each interval. Always show per-video results next to pooled ones.
- Per-track intervals (v1's method) may appear only as a secondary column. They treat tracks from one video as independent and come out too narrow.

## 8. Checks that must pass before any reported run

| Check | Must give | Current code (22 Dec 2026) |
|---|---|---|
| sha256 of all 12 `gt.txt` | the table in Section 1 | pass |
| Perfect tracker (ground truth used as the tracker) | HOTA = MOTA = IDF1 = 100, 0 ID switches | pass |
| Swap control (two IDs swapped once in each video) | exactly 2 ID switches per video, 24 in all | pass |

The checks were run with Python 3.15.2, numpy 2.5.5 and pandas 3.1.2.

## 9. What changed from v1

| Item | v1 | v2 (this protocol) |
|---|---|---|
| Ignore box | scored as an object; used as an occluder and as an oracle detection | removed; don't-care area for GT and tracker boxes |
| Class names | "class N" | from `labels.txt` |
| Leaving the picture and coming back | counted as an occlusion | dropped (5 events) |
| Events inside the ignore box | kept | dropped (2 events) |
| Occluder of an event | could be read at a frame with no box | read at the most-hidden frame that has a box |
| Error bars | resampled tracks | resample whole videos |
| Data version | not pinned | official commit `7e16fad` plus content hashes |

Effect: overall metrics move by about 1 point, the intervals are 1.5–1.8 times wider, and the four paired comparisons that could be rechecked keep their conclusions. Details are in `docs/v2_ridealong_result.md`.

## 10. Limits to state in the paper

- The depth rule (lower bottom edge = nearer) suits elevated cameras. It can pick the wrong occluder in oblique views, and it ignores occlusion by poles, trees and signs, because those have no boxes.
- FastTracker has no visibility labels, so "hidden" here is our computed share, not a human judgement. Our own clips add a human check (see the annotation guide).
- Two videos run at 15 fps, and one is 720p.
- With 64 target events in 7 videos, no strong claim about small-behind-large occlusion can rest on FastTracker alone.

## 11. To do (code), not yet done

1. Done (23 Dec 2026): `traffic.revision` is pinned, and the 12 hashes are checked when loading.
2. Add per-class scores, if the paper needs them.
3. Add the v2 detectors (YOLO11-X, COCO and UVH-26) and the BoxMOT trackers, all at pinned versions.
   - Done (23 Dec 2026): BoxMOT is pinned to 26.0.0 (`docs/v2_boxmot_pin.md`). Its runner is written and checked against the official code (Section 7 there). It is used on our own clips (`tools/track_own.py --boxmot`).
   - Done (23 Dec 2026): the UVH-26 weights and annotations are pinned to repository commits (`uvh26.detector_revision`, `uvh26.revision`), and their sha256 is checked after download. v1's weights path was wrong, so v1 never ran the UVH-26 detector.
4. Decide whether to report MOTA and IDF1. If we do, their pre-2023 papers must be cited; see `docs/v2_related_work.md`.
5. Fix the gap-sweep sampling (v1's last bug). It does not affect anything in this protocol.
