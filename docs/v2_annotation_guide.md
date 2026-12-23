# Annotation guide v2: our Indian junction clips

Status: 23 Dec 2026, a draft for the pilot. It replaces version 1's annotation guide. It is written for one person, with a helper on filming days and for the second annotation (Step 8).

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

CVAT's documentation does not say how it exports hidden frames, frames marked "outside", or track IDs. Its source code does: we read version 2.87.0 on 23 Dec 2026, and our tools are built on what it says. This test checks that the real program does the same. Any public video will do, so it needs no approval.

1. Make a test task from 20 frames, as in "Making the labelling task" below:
   ```
   python tools/pre_annotate.py VIDEO.mp4 --clip test --duration 2 --no-prelabels
   ```
2. Draw two tracks that cross, so that one hides the other for a few frames, and keep both boxes through the crossing.
3. Make one track leave the picture: mark it **Outside** (O).
4. On one track, move the box a little at frames 5, 10 and 15, which makes three keyframes. Save, close the job and open it again. Tick `scene_hidden` at frame 7. We expect the tick to go off by itself at frame 10 (Step 6 says why). Write down every frame on which you see it on.
5. Export twice, both times with "Save images" unticked: **MOT 1.1**, and **CVAT for video 1.1**.
6. Run `python tools/check_cvat_export.py <mot.zip> <cvat.zip>`. It checks the two files for:
   - a row on every hidden-but-present frame;
   - no row, or a clearly flagged one, after Outside;
   - the same track IDs in both exports;
   - `scene_hidden` on exactly the frames you wrote down;
   - no turned boxes and no deleted frames.

Start real annotation only after this test passes.

---

## Step 1. Before filming

- Get the **ethics committee's approval, or a written exemption,** first.
- Get **written permission** from whoever owns each filming spot (building owner, or the municipal, metro or railway authority for a foot-over-bridge), and tell the traffic police. Carry the institute's letter.
- Never film police, the military or notified prohibited places. No drones. Stop and leave if anyone objects.
- **Raw footage is private.** Only you and your helper may open it. Keep it on an encrypted drive with one encrypted backup, and never upload it: not to a website, a cloud service or an online AI tool.
- **Claude is an online AI tool.** It may run programs on the clips on your computer, but it must never open a picture from them. That includes the picture strips of the occluder sheet.
- Before anything is shown or released, faces and number plates are blurred in every frame, and you look through every blurred clip from start to end.

## Step 2. Filming

| Setting | Rule |
|---|---|
| Where | 2–3 junctions, from a high, fixed spot (second floor or higher, or a foot-over-bridge) looking down at the junction. Higher means less overlap, and faces and plates too small to read. |
| When | Busy hours, when two-wheelers pass behind buses and trucks. Film by day; film at night only where the junction is well lit. |
| Camera | Landscape, 1080p, 30 fps. On a tripod or clamp: the camera must not move. Lock focus and exposure. Turn off zoom, HDR video and video stabilisation. |
| Length | Record 5–10 minutes per session. The clips (30–60 s each) are cut from it later. |
| Phone | Switch off its automatic photo backup before filming. Record without sound. Delete each recording from the phone once it is copied. |
| Log | For each recording: site, date, time, rough camera height, weather, and anything unusual. |

**Choosing a clip.** Watch the recording and choose by eye a stretch of 30–60 s in which buses or trucks drive through the junction. Write the recording, the start time and the reason in the log. Do this before any program has looked at the recording, and don't switch to another stretch because of what a detector finds. That could favour one of the two detectors the study compares.

**Pilot first.** Film one session, cut **one 30–60 s pilot clip**, and annotate it fully (Steps 3–7) before filming the rest. The pilot measures two things that decide the dataset size: how many hours annotation really takes, and **R**, the number of small road users per minute that pass behind a bus or truck. Video needed ≈ 150 ÷ R minutes.

When the pilot's occluder sheet is filled in, run:
```
python tools/pilot_rate.py annotate_kit/C01/C01_cvat.zip --clip C01 --sheet annotate_kit/C01/C01_events.csv --hours <person-hours from the time log>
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

## Making the labelling task (once per clip)

**Setting up CVAT (once).** CVAT is the labelling program. It runs on your own computer, so the frames stay there. These steps come from its installation page and have not been tried on our Mac yet.
1. Install Docker Desktop and Google Chrome, the only browser CVAT supports.
2. In a folder outside this project:
   ```
   git clone --depth 1 --branch v2.87.0 https://github.com/cvat-ai/cvat
   cd cvat
   CVAT_VERSION=v2.87.0 docker compose up -d
   docker exec -it cvat_server bash -ic 'python3 ~/manage.py createsuperuser'
   ```
   The last command asks for a username, an email address and a password. Use a neutral username such as `labeller` and leave the email empty, because every export contains both.
3. Open http://localhost:8080 in Chrome and log in with that account. Keep this version for every clip.

**1. Cut the clip.** This cuts 45 s, starting 125 s into the recording:
```
python tools/pre_annotate.py VIDEO.mp4 --clip C01 --start 125 --duration 45
```
It writes three files into `annotate_kit/C01/`, a folder Git ignores, next to the same frames unzipped:
- `frames.zip`: the frames;
- `prelabels_cvat.zip`: first boxes, drawn by a program. Add `--no-prelabels` to go without them;
- `clip.json`: how the clip was cut.

**2. Create the task.** In CVAT: Tasks → **+** → Create new task.
- **Name:** the clip's name.
- **Labels:** open the **Raw** tab, replace what is there with the whole text of [cvat_labels.json](cvat_labels.json), and press **Done**. You should see 13 labels.
- **Select files:** `frames.zip`, as it is. Don't unzip it.
- **Advanced configuration:** set **Image quality** to 100, so that small road users stay sharp. Leave segment size, start frame, stop frame and frame step empty: our tools need the whole clip in one job.
- Press **Submit & Open**.

**3. Upload the first boxes,** if you use them: open the task → Actions → **Upload annotations** → **CVAT 1.1** → `prelabels_cvat.zip`. Do this before you draw anything, because an upload deletes what is already in the task.

**4. Open the job** and check the first and the last frame before you start.

**Back up after every session.** The labels live inside Docker, not in this project. Use Actions → **Backup Task**. The file holds your labels and the unblurred frames, so it belongs on the encrypted drive only.

**How a track works in CVAT.** Draw every new box with **Track**, never **Shape**: a shape exists on one frame only. You set a box on some frames, called keyframes, and CVAT moves it in a straight line between them. The first boxes come the same way, with a keyframe at least once a second. To correct one, move the box at a keyframe and the frames around it follow. If it is still off in between, move it there too, which makes a new keyframe.

## Step 4. Boxes

1. **Box the whole object, including any hidden part.** The box covers where the whole object is, not only the part you can see. Keep its size consistent with the frames where it is fully visible.
2. **Keep the box while the object is hidden.** If a two-wheeler goes behind a bus and comes out again, the track continues through the hidden frames with the same ID. Put keyframes at the last frame where it is visible and the first frame where it is visible again, and let CVAT fill the frames between. If it clearly changed lanes, add a keyframe where you judge it was.
3. **Hidden but never seen again.** If the object never comes back before the clip ends, end its track at the last frame where it was visible.
4. **Leaving the picture.** At the image edge the box stops at the border. Once the object is fully out of the picture, mark **Outside** (O). If it comes back, it gets a **new** ID. Use Outside **only** for leaving the picture, never for being hidden.
5. **Size limit.** Label every road user whose whole-object box is at least **20 pixels tall**. Smaller ones are not labelled. If one area keeps having them (the far end of a road), cover it with an ignore region.
6. **Ignore regions.** Use the `ignore_region` label: a rectangle track that stays in place for the whole clip. Cover the far field, crowds too dense to separate, and flyover decks. Nothing inside it is labelled or scored. Keep ignore regions few and small: aim for under 15% of the picture.
7. **Parked and stopped vehicles** in the scored area are labelled, because they hide other road users. A vehicle that never moves needs only two keyframes.
8. **Not labelled:** reflections, shadows, vehicles on posters or screens, and people inside vehicles.
9. **Never turn a box** with its round handle, and **never delete a frame** in CVAT. Our tools cannot read either one, and they refuse the export until it is undone.

## Step 5. IDs: the most important rule

**One object, one ID, for as long as it is in the picture.** An ID must survive every occlusion.

| Problem | Fix in CVAT |
|---|---|
| One object split into two IDs (the usual case after an occlusion) | give both the same label, then select both tracks → **Merge** (M). Go to the first frame after the first track ended. If the box is gone there, switch **Outside** off (O): CVAT can leave the gap between the two marked as Outside, which would mean the object had left the picture |
| Two objects sharing one ID | **Split** the track at the frame where it jumps |
| Wrong label | change the track's label |
| Missed object | draw a new track; keyframes about every 10 frames and wherever it changes speed or direction |

- **Merge only tracks that follow each other.** The first one's last keyframe must come before the second one's first. If they overlap, CVAT refuses, or mixes the two boxes into a zigzag. Remove the extra keyframes of one track first.
- **Finish all merges before Step 6.** In CVAT 2.87.0, merging two tracks removes their `scene_hidden` ticks without a word. If you have to merge later, tick again.

## Step 6. The `scene_hidden` tick box

The code works out how hidden each object is from the boxes. That catches objects hidden by other boxed objects, but not objects hidden by **poles, trees, signs, pillars, walls or banners**, which have no boxes.

- **Tick** `scene_hidden` at the first frame where at least **half** of the object is hidden by such a thing.
- **Untick** it at the first frame where it is mostly visible again.
- **Don't trust a tick to stay on, or to go off.** It runs on until the next keyframe that has a value of its own:
  - Keyframes that came with the first boxes, or that you saved and reopened, all have one. There the tick goes off by itself, so tick again at each of them until the object is visible.
  - Keyframes you have just made by moving the box have none. The tick runs past them, to the end of the track if you never untick it.
- So step through the whole stretch afterwards, frame by frame. Every frame in between must be ticked, and no other.

Don't tick it for objects hidden by other road users; the code handles those. You don't need to judge how hidden every object is in every frame.

## Step 7. Export, then the occluder sheet

**Export.** When all IDs are final (no more merges or splits), export the task twice, with "Save images" unticked, and save both files in the clip's folder, `annotate_kit/C01/`:
- **MOT 1.1** → name it `C01_mot.zip`;
- **CVAT for video 1.1** → name it `C01_cvat.zip`.

**The occluder sheet (last pass).** This tool reads your export and lists every **proposed occlusion**: a run of frames where an object is at least half hidden, either worked out from your boxes or ticked `scene_hidden`, with the object visible just before and just after.
```
python tools/occluder_sheet.py annotate_kit/C01/C01_cvat.zip --clip C01
```
An object leaving the picture at its edge does not count, and neither does one inside an ignore region. The tool takes the frames from `frames.zip` in the same folder, and writes there:
- `C01_events.csv`: the sheet, with one row per occlusion for you to fill in;
- `C01_strips/`: a strip of frames for each one (before, first hidden, most hidden, last hidden, after). Every box's ID is shown, and the object's own box is yellow;
- `C01_events_export.zip`: a copy of the export the sheet was made from. Keep it next to the sheet.

| Column | What to write |
|---|---|
| `verdict` | `occlusion` (it really was mostly hidden), `not hidden` (the list is wrong), `box error` (a box or ID is wrong: fix it in CVAT, export again, and run the tool again) |
| `occluder_id` | the ID of the object hiding it most at its most-hidden moment; `scene` if a pole, tree, sign and so on; `unknown` if you really can't tell. Every `occlusion` row needs one of these |
| `notes` | anything odd |
| `export` | nothing. It says which export the row's IDs come from |

- **The `occluder_id` column starts empty on purpose.** Decide from the pictures; don't guess from positions in a table.
- **Take IDs from the pictures, never from CVAT's screen.** CVAT shows other numbers there.
- **If you saw an occlusion that the list missed, add a row for it.** Fill in `track`, `first_frame`, `last_frame`, `verdict` and `occluder_id`, and leave `event` and `export` empty. The sheet counts frames from 1 and CVAT from 0, so add 1 to CVAT's number. To see the IDs, draw the whole picture of a CVAT frame, here 124:
  ```
  python tools/occluder_sheet.py annotate_kit/C01/C01_cvat.zip --clip C01 --show 124
  ```
- **After every new export, run the tool again before you touch the sheet.** Deleting, merging or splitting a track shifts the IDs of the tracks after it. The tool finds each object again by its boxes, corrects the IDs on your rows and keeps your answers. Never change IDs by hand for this. Rows that no longer match are kept at the end for you to check. The previous sheet is saved as `C01_events.prev.csv`.

**When the sheet is complete,** copy the clip's four final files to where the evaluation looks for them:
```
mkdir -p data/own/C01
cp annotate_kit/C01/C01_cvat.zip annotate_kit/C01/C01_events.csv annotate_kit/C01/frames.zip annotate_kit/C01/clip.json data/own/C01/
```

## Step 8. Quality checks

1. **Self-check.** Play the clip at normal speed with only IDs shown. Every ID should stay on one object.
2. **Blind second annotation, about 10% of the video.** For one clip, a second person annotates from scratch, in a second task made from the same `frames.zip`, without pre-labels and without seeing the first version. Agreement between the two (HOTA, IDF1 and MOTA, with the first annotator as ground truth) goes in the paper.
   ```
   python tools/agreement.py boxes annotate_kit/C01/C01_cvat.zip annotate_kit/C01/C01_B_cvat.zip --clip C01
   ```
   - Add `--frames 301-600` if the second person did only part of the clip.
   - Add `--b-offset` if their CVAT task starts later in the clip.
   - The tool also reports how often the two gave a matched object the same label and the same `scene_hidden` tick.
3. **Occluder agreement.** Both people fill in the occluder sheet for the same 30 occlusions, without talking. We report how often they agree.
   - For the second person, make a blank sheet with the same occlusions and pictures, from the same export file:
     ```
     python tools/occluder_sheet.py annotate_kit/C01/C01_cvat.zip --clip C01 --out annotate_kit/C01/second
     ```
   - Then compare the two sheets:
     ```
     python tools/agreement.py occluders annotate_kit/C01/C01_events.csv annotate_kit/C01/second/C01_events.csv --cvat annotate_kit/C01/C01_cvat.zip --clip C01
     ```
   - It reports agreement on the verdict, on the occluder's ID and on its label, and each person against the code's own guess (Eq. 1).
4. **Time log.** Log the hours for every clip and every pass (boxes and IDs, `scene_hidden`, occluder sheet). The paper needs it, and so does the dataset-size plan.

## Pre-labels (optional)

You may start from machine-drawn boxes only if they come from a model that is **not** one of the detectors we benchmark and **not** trained on UVH-26.
- The kit (`tools/pre_annotate.py`: RT-DETR-L with COCO weights, plus ByteTrack) meets that rule.
- Every box must be checked by a person. Expect to fix:
  - every two-wheeler and cycle: COCO boxes the rider apart from the vehicle. The kit folds riders into the vehicle box automatically, with the same rule as the detection study, but check each one: a person standing just behind a parked two-wheeler can be folded in by mistake;
  - every auto-rickshaw and e-rickshaw: COCO has no such class.
- We report the share of pre-label boxes that people changed, so keep `prelabels_cvat.zip`.
- The clip's `clip.json` says whether its pre-labels were used: `"prelabels": true` or `false`. The kit writes `true` when it draws them. If you don't upload them, change it to `false`. The pre-label model is trained on COCO, like one of the two detectors the detection study compares, so that study reports clips with and without pre-labels apart.
- Starting from scratch is fine too: another sports-tracking dataset team (TeamTrack, 2024) found that pre-labels often cost as much fixing as they save.

## Frame rate

Recording is at 30 fps; **annotation is at 10 frames per second.** The time budget assumes 10 fps: about 7.5–10 person-hours per minute of video. The 30 fps original is kept privately, in case a denser subset is wanted later. If the pilot shows you are much faster than budgeted, write down the new plan and its reason before you change it.

## Where files go

| File | Where |
|---|---|
| Raw video, and CVAT's task backups | the encrypted drive and its encrypted backup, nowhere else |
| Everything made while labelling a clip | `annotate_kit/<clip>/` on your computer |
| The clip's four final files: `<clip>_cvat.zip`, `<clip>_events.csv`, `frames.zip`, `clip.json` | `data/own/<clip>/`, one folder per clip, holding every annotated clip and nothing else |
| Filming log and time log | your computer, not in this repository |

Git ignores `annotate_kit/` and `data/`, so none of this reaches GitHub. The labels are made public only with the release.

The rules for `data/own/` are in [v2_detection_own_clips.md](v2_detection_own_clips.md) and [v2_protocol_own_clips.md](v2_protocol_own_clips.md).

## The tools have not met a real export yet

On 23 Dec 2026 we read the source code of CVAT 2.87.0 and corrected what did not fit. We also rehearsed the whole way, from cutting a clip to the last table, on three public videos that are not part of the detection study ([which ones, and what ran on them](v2_detection_deviations.md)). CVAT's own import and export functions stood in for the program, and the videos' public labels for the annotator. Every step ran. Some labels were wrong on purpose (cars called two-wheelers), so the rehearsal gave no result, only this check. But no tool here has seen an export from a running CVAT. Step 0 is that test, so do it before anything else.

**One known fault:** the loader of the detection study would still refuse every real clip. It is described in [v2_detection_deviations.md](v2_detection_deviations.md) and will be fixed after Step 0. The rehearsal ran on a copy with the fix in place.
