# How we score trackers on our own clips (v2)

Written on 23 Dec 2026, before any clip of ours existed. The FastTracker protocol (`docs/v2_protocol_fasttracker.md`) is the base. This document lists only what differs on our clips, and the choices that had to be made for them.

**Code:**
- `tools/track_own.py` runs the evaluation;
- `tools/own_events.py` holds the event and target rules, shared with the pilot tool (`tools/pilot_rate.py`) and the dataset table, so their counts cannot drift apart;
- `tools/test_track_own.py` tests them on the shared made-up clip;
- `tools/boxmot_job.py` and `tools/boxmot_run.py` run the 2023+ trackers from BoxMOT in their own environment (Section 6), and `tools/test_boxmot.py` tests them;
- `tools/track_own_pairs.py` makes the paired comparisons (Section 8), and `tools/test_track_own_pairs.py` tests it.

## 1. Clips and frames

- **Files.** One folder per clip under `data/own/`, as for the detection study (`docs/v2_annotation_guide.md`, "Where files go"), holding:
  - `<clip>_cvat.zip`, the final "CVAT for video 1.1" export;
  - `clip.json`;
  - for tracking, also the filled-in occluder sheet `<clip>_events.csv`.
- **Frame rate.** Every clip is cut at 10 fps by the kit.
- **Which clips.** Every annotated clip is scored, the pilot included, because nothing is tuned on our clips (Section 6).

## 2. Ground truth and ignore regions

- **One class.** All 12 labels are scored together, as on FastTracker (protocol §3). Riders are inside their vehicle's box (guide, Step 3).
- **Ignore regions** are don't-care areas, and a frame may have several. Ground-truth and tracker boxes whose centre lies inside one are dropped before scoring (`core.in_ignore`, as in protocol §2).
- **The `scene_hidden` tick** keeps the object in the ground truth, because its box is drawn while hidden (guide, Step 4). The tick only marks the object as hidden, for the events (Section 3) and for the oracle input (Section 7).

## 3. Events: exactly the ones on the occluder sheet

- **The rule.** Events come from the same call the occluder sheet makes: `cvat.scene_hidden_as_hidden`, then `core.extract_events(seq, thr=0.5, use_visibility=True, border=8)`.
  - A frame is hidden if its Eq. 1 share is at least 0.5, if it is ticked `scene_hidden`, or if the box is missing.
  - Events at the picture's edge and events touching an ignore region are dropped, as in protocol §4.
- **The filled-in sheet decides** which events are scored:
  - `occlusion`: scored;
  - `not hidden`: not scored;
  - rows people added for occlusions the list missed: scored, if they give the track, first frame and last frame;
  - `box error`, a row without a verdict, an unreadable row, an `occlusion` row that names no occluder, or an ID that is not in the export: **the evaluation refuses to run**. Fix the problem, re-export, and regenerate the sheet.
- **The sheet must belong to the export.** CVAT numbers its tracks afresh in every export, so after a deleted, merged or split track the same ID can mean another object. Each row says which export its IDs come from, and the evaluation refuses rows from any other. Rows people added have no such mark. The sheet tool translates them together with the rest when it is run on a new export.
- **The export must be readable.** The evaluation refuses an export with a turned box, or with a frame deleted in CVAT, because our reader would misread both without a word (`export_problems` in `p23/cvat.py`).
- **The sheet must be complete, and only once per event.** The evaluation also refuses:
  - an event on the code's current list with no row;
  - a second row for the same event;
  - a row with an event number (E001, …) that matches no current event. The sheet tool keeps such rows at the end after a re-export, for people to check. Delete them, or re-add them by hand without an event number;
  - a row people added (no event number) that overlaps another counted row of the same object.
- Rows people added that touch an ignore region are dropped, as the code drops its own.
- **Without a sheet**, only for trying the code out, the code's own events are scored with Eq. 1 occluders, and every output says "code only".

## 4. Target events

- **Definition.** The hidden object is a `pedestrian`, `cycle` or `two-wheeler`, and the occluder named on the sheet is a `bus`, `truck` or `mini-bus`.
- An occluder of `scene` or `unknown` makes a scored event, but not a target.
- **One function counts them** (`tools/own_events.py`). The pilot tool's R, the dataset table and this evaluation all call it.

## 5. Outcome of an event

- **Same rules as protocol §5:**
  - Hungarian matching at IoU ≥ 0.5;
  - the entry identity, looking back at most 5 frames;
  - kept, switched or lost within the 5 frames after the event;
  - "untracked" events are left out of survival.
- **5 frames is 0.5 s at our 10 fps** (0.17 s at FastTracker's 30 fps). The rule stays in frames, so the code is the same on both datasets. The paper states both durations.

## 6. Trackers and settings: nothing is tuned on our clips

- **Track lifetime: 1 s** (10 frames at 10 fps) for every tracker in the main table. This is the protocol's default, ByteTrack's public default.
  - **ByteTrack's extra frame.** At a setting of L frames, the official ByteTrack also keeps a track through a gap of L + 1 frames; SORT and OC-SORT do not (`docs/v2_boxmot_pin.md`, Section 4). We leave its code and setting alone.
  - So every comparison with ByteTrack is given twice: with ByteTrack as published, which is the baseline, and with "ByteTrack (exact)", our variant with that one frame removed, which is only a check. This was fixed on 23 Dec 2026, before any clip of ours existed.
- **Lifetime sweep, reported in full as a secondary result:** 0.5, 1, 2, 3 and 5 s.
  - No value is chosen from it on our clips.
  - Protocol §6 explains why: the longer lifetime that looked better on FastTracker was found on test data, so it cannot be chosen there either.
- **The pilot stays in the results,** since nothing is tuned.
- **Other settings:** each tracker's published defaults. For the BoxMOT trackers, these are the values BoxMOT 26.0.0 ships, with the lifetime changed. In BoostTrack++, a rule that deletes boxes much wider than high is switched off: it is made for people and would delete one car in five (`docs/v2_boxmot_pin.md`, Section 3).
- **Trackers:**
  - Now: the official SORT, ByteTrack and OC-SORT at their pinned commits (protocol §6). They also test the pipeline.
  - The 2023+ baselines from BoxMOT, pinned on 23 Dec 2026 to BoxMOT 26.0.0 before any clip of ours existed (`docs/v2_boxmot_pin.md`). That note fixes which trackers run, their settings and lifetimes, the ReID weights and the checks before use. `tools/boxmot_run.py` runs them in their own environment, and `tools/track_own.py --boxmot` scores them like the others.
  - The tool takes a list of trackers, so new ones plug in without other changes.

## 7. Detector inputs

Every tracker runs on three inputs.

1. **Oracle.** Ground-truth boxes, with score 1.0, of objects that are not hidden: Eq. 1 below 0.5 and no `scene_hidden` tick. (`core.oracle_detections` cannot be used here, because it does not know the tick.)
2. **COCO vehicles.** YOLO11-X with COCO weights, at image size 640. No new detector run: these are the detection study's caches of our clips.
   - It uses person, bicycle, car, motorcycle, bus and truck boxes scoring at least 0.1 (protocol §6).
   - Person boxes that ride a bicycle or motorcycle are folded into that vehicle's box. The guide labels riders the same way.
   - The riding test is the pre-registration's geometric rule (`p23/detstudy.join_riders`, pre-registration §6). Here it applies to every person box the trackers receive (score at least 0.1), not only those at 0.25 or more as in the detection study.
3. **UVH-26 vehicles.** YOLO11-X with UVH-26 weights, at image size 640, from the same caches. It uses every class, scoring at least 0.1.

**Pedestrians are the same in both detector inputs.** UVH-26 has no pedestrian class. So both detector inputs take their pedestrians from the COCO person boxes that do not ride a two-wheeler or bicycle box of either detector. The two inputs then differ only in their vehicle boxes, as in the detection study.

This makes the COCO input more than COCO alone: its pedestrians are chosen with UVH-26's two-wheelers too. Tables therefore name the inputs "COCO vehicles + shared pedestrians" and "UVH-26 vehicles + shared pedestrians".

**Every frame.** The caches can be reused only if the detectors ran on every frame (k = 1 in the own-clip `timing.json`). If k is larger, tracking needs its own detector run on every frame, and the tool refuses the caches.

Image size 1280 is not used for tracking, because both detectors were trained at 640.

## 8. Scores and statistics

- **TrackEval** at the pinned commit. HOTA (with DetA and AssA), MOTA, ID switches, FP and FN at IoU ≥ 0.5, and IDF1 at IoU ≥ 0.5. Reported per clip and over all clips together.
- **Survival** over every scored event and over target events, for each tracker, input and lifetime.
- **Intervals:**
  - for each survival figure, a clip-level cluster bootstrap: 10,000 resamples, seed 0 (`survival.csv`);
  - per-clip results shown next to pooled ones.
- **Paired comparisons** (`tools/track_own_pairs.py`, `pairs.csv`). The list was fixed on 23 Dec 2026, before any clip of ours existed. All are at the 1 s lifetime, once over all events and once over target events:
  - each tracker against SORT, on the same input;
  - OC-SORT against ByteTrack, on the same input;
  - UVH-26 vehicles against COCO vehicles, for each tracker;
  - with ReID against without, for the trackers that run both ways;
  - every comparison with ByteTrack a second time with "ByteTrack (exact)" (Section 6).
- **How each pair is computed:**
  - an event counts only if both runs track the object when it starts. The events that either run does not track are reported next to it;
  - a paired clip bootstrap that resamples the same clips for both runs (`core.fast_cluster_boot` with `kept_b`);
  - an exact binomial test on the discordant pairs (`scipy.stats.binomtest`). It stays exact however many pairs there are;
  - both shown as descriptive, because events in one clip are not independent.
- **No verdicts.** The baselines describe. A test planned later gets its own pre-registration before it runs.

## 9. Checks before any reported run (as protocol §8)

- **Perfect tracker** (the ground truth used as the tracker): HOTA = MOTA = IDF1 = 100 and 0 ID switches, on every clip.
- **Swap control** (two IDs swapped once in each clip): exactly 2 ID switches per clip.
- **The sheet:** every scored row from the code's list matches one of the code's events. Rows people added are counted and reported.
