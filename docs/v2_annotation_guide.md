# Annotation guide v2: our Indian junction clips

Status: 22 Dec 2026, a draft for the pilot. It replaces v1's `ANNOTATION_GUIDE.md` for v2 work, but leave that file unchanged in the public repo. This guide stays private until the dataset is released.

**What we are building.** Long clips of busy Indian junctions, filmed from above, where:
- every road user has a box and keeps one ID for as long as it is in view;
- boxes stay on objects **while they are hidden**;
- for every occlusion, people have checked **who hid whom**.

No public Indian dataset has these together, so this is what the paper rests on. Mistakes in IDs and occluders matter more than small mistakes in box edges.

**What changed from v1:**
1. Twelve labels instead of six, so classes can be merged later. Splitting them later would mean annotating again.
2. Boxes stay on hidden objects, as in v1, now with clearer rules.
3. A new tick box, `scene_hidden`, for objects hidden by things that have no box (poles, trees, signs).
4. A new last pass: the occluder sheet, where people name the occluder of every occlusion.
5. 10 frames per second instead of 15, to fit the time budget.
6. A 10-minute CVAT test before any real annotation.

---

## Step 0. CVAT export test (10 minutes, before anything else)

CVAT's documentation does not say how it exports hidden frames, frames marked "outside", or track IDs, so we test this ourselves.

1. Make a test task from any 20 frames, with the labels in Step 3 and the `scene_hidden` attribute.
2. Draw two tracks that cross, so that one hides the other for a few frames, and keep both boxes through the crossing.
3. Make one track leave the picture: mark it **Outside** (O).
4. Tick `scene_hidden` on two frames of one track.
5. Export twice, both times with "Save images" unticked: **MOT 1.1**, and **CVAT for video 1.1**.
6. Run `python tools/check_cvat_export.py <mot.zip> <cvat.zip>`, or give both files to Claude. They are checked for:
   - a row on every hidden-but-present frame;
   - no row, or a clearly flagged one, after Outside;
   - the same track IDs in both exports;
   - `scene_hidden` on exactly the ticked frames.

Start real annotation only after this test passes.

---

## Step 1. Before filming

- Get the **ethics committee's approval, or a written exemption,** first.
- Get **written permission** from whoever owns each filming spot (building owner, or the municipal, metro or railway authority for a foot-over-bridge), and tell the traffic police. Carry the institute's letter.
- Never film police, the military or notified prohibited places. No drones. Stop and leave if anyone objects.
- **Raw footage is private.** Keep it on an encrypted drive that only the team can open, and never upload it anywhere public. Faces and number plates are blurred before any release.

## Step 2. Filming

| Setting | Rule |
|---|---|
| Where | 2–3 junctions, from a high, fixed spot (second floor or higher, or a foot-over-bridge) looking down at the junction. Higher means less overlap, and faces and plates too small to read. |
| When | Busy hours, when two-wheelers pass behind buses and trucks. Film by day; film at night only where the junction is well lit. |
| Camera | Landscape, 1080p, 30 fps. On a tripod or clamp: the camera must not move. Lock focus and exposure. Turn off zoom, HDR video and video stabilisation. |
| Length | Record 5–10 minutes per session. The clips (30–60 s each) are chosen later. |
| Log | For each recording: site, date, time, rough camera height, weather, and anything unusual. |

**Pilot first.** Film one session, cut **one 30–60 s pilot clip**, and annotate it fully (Steps 3–7) before filming the rest. The pilot measures two things that decide the dataset size: how many hours annotation really takes, and **R**, the number of small road users per minute that pass behind a bus or truck. Video needed ≈ 150 ÷ R minutes.

When the pilot's occluder sheet is filled in, run:
```
python tools/pilot_rate.py <clip>_cvat.zip --clip <clip> --sheet <clip>_events.csv --hours <person-hours from the time log>
```
It reports:
- R, with a rough interval, and the minutes of video needed for about 150 such events;
- how many two-wheeler and cycle boxes per minute are near a bus or truck. The detection study needs clips with at least 50 of them each, at least 6 such clips, and 10 are planned;
- the person-hours per minute of video.

Without `--sheet`, it gives a rough first look from the boxes alone.

## Step 3. Labels

Use these 12 labels, spelled exactly like this, plus `ignore_region` (Step 4). Choose the label once per track.

| Label | What it covers (Indian examples) | UVH-26 class | Analysis group |
|---|---|---|---|
| `pedestrian` | a person on foot | none | small road user |
| `cycle` | bicycle **with its rider(s)**, including someone pushing it | Bicycle | small road user |
| `two-wheeler` | motorcycle, scooter, moped, e-scooter, **with all riders and load** | Two-wheeler | small road user |
| `auto-rickshaw` | three-wheeler that looks like an auto: passenger or goods (e.g. Bajaj RE, Ape), including electric autos | Three-wheeler | other |
| `e-rickshaw` | open battery rickshaw with a canopy ("toto"), passenger or goods | Three-wheeler | other |
| `car` | hatchback, sedan, SUV, MUV, jeep, small van (Eeco, Omni), taxi | Hatchback / Sedan / SUV / MUV / Van | other |
| `lcv` | small goods vehicle: Tata Ace, pickup, small tempo, mini-truck | LCV | other |
| `mini-bus` | tempo-traveller, mini-bus, small school bus | Mini-bus / Tempo-traveller | large occluder |
| `bus` | full-size bus: city, private, school, inter-city | Bus | large occluder |
| `truck` | lorry, tipper, tanker, container truck, JCB, crane, road roller | Truck | large occluder |
| `animal` | cow, buffalo, dog, goat, and so on | none | other |
| `other` | anything else moving on the road: tractor, cycle-rickshaw, handcart, animal cart | Others | other |

- **Riders go inside the vehicle's box.** One box covers a two-wheeler or cycle together with everyone on it and everything carried. Never box a rider as a `pedestrian`. UVH-26 uses the same rule.
- When a rider gets off and walks, the vehicle keeps its track, and the person gets a new `pedestrian` track from the first frame they are on foot.
- People inside buses, cars and autos are not labelled.
- If you can't tell `auto-rickshaw` from `e-rickshaw`, pick `auto-rickshaw` and add a note. For a car versus a small van, pick `car`.

## Step 4. Boxes

1. **Box the whole object, including any hidden part.** The box covers where the whole object is, not only the part you can see. Keep its size consistent with the frames where it is fully visible.
2. **Keep the box while the object is hidden.** If a two-wheeler goes behind a bus and comes out again, the track continues through the hidden frames with the same ID. Put keyframes at the last frame where it is visible and the first frame where it is visible again, and let CVAT fill the frames between. If it clearly changed lanes, add a keyframe where you judge it was.
3. **Hidden but never seen again.** If the object never comes back before the clip ends, end its track at the last frame where it was visible.
4. **Leaving the picture.** At the image edge the box stops at the border. Once the object is fully out of the picture, mark **Outside** (O). If it comes back, it gets a **new** ID. Use Outside **only** for leaving the picture, never for being hidden.
5. **Size limit.** Label every road user whose whole-object box is at least **20 pixels tall**. Smaller ones are not labelled. If one area keeps having them (the far end of a road), cover it with an ignore region.
6. **Ignore regions.** Use the `ignore_region` label: a rectangle track that stays in place for the whole clip. Cover the far field, crowds too dense to separate, and flyover decks. Nothing inside it is labelled or scored. Keep ignore regions few and small: aim for under 15% of the picture.
7. **Parked and stopped vehicles** in the scored area are labelled, because they hide other road users. A vehicle that never moves needs only two keyframes.
8. **Not labelled:** reflections, shadows, vehicles on posters or screens, and people inside vehicles.

## Step 5. IDs: the most important rule

**One object, one ID, for as long as it is in the picture.** An ID must survive every occlusion.

| Problem | Fix in CVAT |
|---|---|
| One object split into two IDs (the usual case after an occlusion) | select both tracks → **Merge** (M) |
| Two objects sharing one ID | **Split** the track at the frame where it jumps |
| Wrong label | change the track's label |
| Missed object | draw a new track; keyframes about every 10 frames and wherever it changes speed or direction |

When two people split a clip into two jobs, open the whole task together at the end and check that every ID carries across the hand-over frame.

## Step 6. The `scene_hidden` tick box

The code works out how hidden each object is from the boxes. That catches objects hidden by other boxed objects, but not objects hidden by **poles, trees, signs, pillars, walls or banners**, which have no boxes.

- **Tick** `scene_hidden` at the first frame where at least **half** of the object is hidden by such a thing.
- **Untick** it at the first frame where it is mostly visible again.
- Then scrub through the clip to check that it is ticked only in between.

Don't tick it for objects hidden by other road users; the code handles those. You don't need to judge how hidden every object is in every frame.

## Step 7. Export, then the occluder sheet

**Export.** When all IDs are final (no more merges or splits), export the task twice, with "Save images" unticked:
- **MOT 1.1** → name it `<clip>_mot.zip`;
- **CVAT for video 1.1** → name it `<clip>_cvat.zip`.

**The occluder sheet (last pass).** `tools/occluder_sheet.py` reads your export and lists every **proposed occlusion**: a run of frames where an object is at least half hidden, either worked out from your boxes or ticked `scene_hidden`, with the object visible just before and just after.
- An object leaving the picture at its edge does not count, and neither does one inside an ignore region.
- For each occlusion, it draws a strip of frames (before, first hidden, most hidden, last hidden, after). Every box's ID is shown, and the object's own box is yellow.
- It also writes a row in `<clip>_events.csv` for you to fill in.

```
python tools/occluder_sheet.py <clip>_cvat.zip --frames annotate_kit/frames.zip --clip <clip> --out <private folder>
```

`--frames` is the folder or zip the CVAT task was made from.

| Column | What to write |
|---|---|
| `verdict` | `occlusion` (it really was mostly hidden), `not hidden` (the list is wrong), `box error` (a box or ID is wrong: fix it in CVAT, re-export, and the list is regenerated) |
| `occluder_id` | the ID of the object hiding it most at its most-hidden moment; `scene` if a pole, tree, sign and so on; `unknown` if you really can't tell |
| `notes` | anything odd |

- **The `occluder_id` column starts empty on purpose.** Decide from the pictures; don't guess from positions in a table.
- If you saw an occlusion that the list missed, add a row for it.
- After fixing a box error, run the tool again. Answers you already gave are kept for occlusions whose object and frames did not change. Rows that no longer match are kept at the end for you to check. The previous sheet is saved as `<clip>_events.prev.csv`.

## Step 8. Quality checks

1. **Self-check.** Play the clip at normal speed with only IDs shown. Every ID should stay on one object.
2. **Blind second annotation, about 10% of the video.** For one clip, a second person annotates from scratch, without pre-labels and without seeing the first version. Agreement between the two (HOTA, IDF1 and MOTA, with the first annotator as ground truth) goes in the paper.
   ```
   python tools/agreement.py boxes <clip>_cvat.zip <clip>_B_cvat.zip --clip <clip>
   ```
   - Add `--frames 301-600` if the second person did only part of the clip.
   - Add `--b-offset` if their CVAT task starts later in the clip.
   - The tool also reports how often the two gave a matched object the same label and the same `scene_hidden` tick.
3. **Occluder agreement.** Both people fill in the occluder sheet for the same 30 occlusions, without talking. We report how often they agree.
   - For the second person, run `tools/occluder_sheet.py` again with another `--out` folder. That gives a blank sheet with the same occlusions and pictures.
   - Then compare the two sheets:
     ```
     python tools/agreement.py occluders <clip>_events.csv <clip>_events_B.csv --cvat <clip>_cvat.zip --clip <clip>
     ```
   - It reports agreement on the verdict, on the occluder's ID and on its label, and each person against the code's own guess (Eq. 1).
4. **Time log.** Log the hours for every clip and every pass (boxes and IDs, `scene_hidden`, occluder sheet). The paper needs it, and so does the dataset-size plan.

## Pre-labels (optional)

You may start from machine-drawn boxes only if they come from a model that is **not** one of the detectors we benchmark and **not** trained on UVH-26.
- v1's kit (RT-DETR-L with COCO weights, plus ByteTrack) meets that rule.
- Every box must be checked by a person. Expect to fix:
  - every two-wheeler and cycle: COCO boxes the rider apart from the vehicle. The kit folds riders into the vehicle box automatically, with the same rule as the detection study, but check each one: a person standing just behind a parked two-wheeler can be folded in by mistake;
  - every auto-rickshaw and e-rickshaw: COCO has no such class.
- We report the share of pre-label boxes that people changed.
- Record in the clip's `clip.json` whether its pre-labels were used: `"prelabels": true` or `false`. The pre-label model is trained on COCO, like one of the two detectors the detection study compares, so that study reports clips with and without pre-labels apart.
- Starting from scratch is fine too: another sports-tracking dataset team (TeamTrack, 2024) found that pre-labels often cost as much fixing as they save.

## Frame rate

Recording is at 30 fps; **annotation is at 10 frames per second.** The time budget assumes 10 fps: about 7.5–10 person-hours per minute of video. The 30 fps original is kept privately, in case a denser subset is wanted later. If the pilot shows you are much faster than budgeted, raise this with the team before changing it.

## Where files go

| File | Where |
|---|---|
| Raw video | encrypted team drive only |
| `<clip>_mot.zip`, `<clip>_cvat.zip`, `<clip>_events.csv`, clip info (`.json`) | private project folder, **not** the public GitHub repo, until release |
| For the detection study and the tracking evaluation: `<clip>_cvat.zip`, the kit's `frames.zip` the CVAT task was made from, `clip.json` (the kit's `own_clip.json`, with `"prelabels"` added), and, for tracking, the filled-in occluder sheet `<clip>_events.csv` | `data/own/<clip>/`, one folder per clip, holding every annotated clip and nothing else (`data/` is never committed). Make the CVAT task from the whole `frames.zip`, with no frame step and no start frame. See `docs/v2_detection_own_clips.md` and `docs/v2_protocol_own_clips.md`. |
| Time log | private project folder |

## To do before the pilot (Claude)

1. Done (23 Dec 2026): the kit (`tools/pre_annotate.py`, `p23/data.py`) uses the 12 labels plus `ignore_region`, cuts frames at 10 fps, maps COCO classes to the new labels, and folds riders into two-wheeler and cycle boxes.
2. Done (23 Dec 2026): the Step 0 checker, `tools/check_cvat_export.py`. It has been tested on made-up exports only, so the real Step 0 export is its first real test.
3. Done (23 Dec 2026): `p23/cvat.py` reads "CVAT for video 1.1" files (Outside, `scene_hidden`, ignore regions) into a sequence. The detection study's stages for our clips (`tools/detstudy_own.py`) use it, and they are stamped before any clip exists. Still to do: connect it to the tracking pipeline once the pilot clip exists.
4. Done (23 Dec 2026): `tools/occluder_sheet.py` writes the event list and the picture strips. It has been tested on made-up exports (`tools/test_occluder_sheet.py`), and on Korean ground truth turned into a CVAT export.
5. Done (23 Dec 2026): `tools/agreement.py` covers the second annotation (TrackEval scores, plus label and `scene_hidden` agreement) and the occluder sheet (verdict, occluder ID and label, and each person against Eq. 1). It has been tested on made-up exports (`tools/test_agreement.py`).
6. Done (23 Dec 2026): `tools/pilot_rate.py` turns the pilot's export and occluder sheet into R, the video needed, near boxes per minute and person-hours per minute. It has been tested on made-up exports (`tools/test_pilot_rate.py`).
7. Done (23 Dec 2026): `tools/track_own.py` scores trackers on our clips by the rules in `docs/v2_protocol_own_clips.md`. It refuses a sheet with rows still open, and counts events with `tools/own_events.py`, as the pilot tool does. It has been tested on made-up exports (`tools/test_track_own.py`).
