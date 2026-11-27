# Annotating our own Indian clip

This clip is our **new data slice**: the only Indian traffic video with track identities in the study.
Budget about **one evening for two people** (30 s at 15 fps = 450 frames).

## 1. Record (30 minutes)

* **Where:** somewhere high, looking down on a busy chowk or crossing: a footbridge, a rooftop, an upper-floor
  window. Higher is better, because vehicles overlap less (but still overlap) and faces and plates are too small
  to read.
* **When:** daylight, at a busy time, so that two-wheelers pass behind buses, autos and trucks.
* **Phone settings:** landscape, 1080p, 30 fps. Turn off zoom and HDR video. Tap and hold to lock focus and exposure.
* **Hold it still:** use a tripod, or rest the phone firmly on a railing. A moving camera breaks every tracker for
  reasons that have nothing to do with occlusion.
* Record **2–3 minutes**; afterwards, choose the busiest 30 seconds.
* Stay safe. Don't film police, the military or private property, and leave if anyone objects.

## 2. Make the annotation kit (Colab, 5 minutes)

1. Upload the video to Google Drive. Use *Share → General access → Anyone with the link* and copy the link.
2. Open `colab/P23_annotate_kit.ipynb` in Colab, paste the link and the start time of the busiest 30 s, and run all
   cells. It runs:
   ```bash
   python tools/pre_annotate.py video.mp4 --start <seconds> --duration 30 --fps 15 --video-url "<drive link>"
   ```
   and downloads three files. It also prints a rough count of occlusion events in the pre-annotations. If it is
   well under 50, choose a busier 30 s (another `--start`) **before** you annotate.

   The three files are:
   * `frames.zip`: the 450 frames to annotate;
   * `preannotations_mot.zip`: boxes and track IDs drawn by RT-DETR + ByteTrack, a starting point only;
   * `own_clip.json`: how the frames were cut, plus the video's checksum. Commit it to `data_annotations/`.

The starting boxes come from **RT-DETR**, not from YOLOv8, the detector we evaluate. If YOLOv8 drew the ground
truth, objects that YOLOv8 misses would also be missing from the ground truth, and YOLOv8 would look better than
it is.

## 3. Annotate in CVAT (3–5 hours)

1. Make a free account at [app.cvat.ai](https://app.cvat.ai).
2. **Create a task.** Name it `P23-own-clip`. Add these 6 labels, spelled exactly like this:
   `pedestrian`, `two-wheeler`, `three-wheeler`, `car`, `bus-truck`, `cycle`.
   Under *Select files*, upload `frames.zip`. Under *Advanced configuration*, set **Segment size 225** and
   **Overlap size 5**. This makes two jobs (one per person); on export, CVAT joins the tracks that overlap at the
   hand-over. Leave everything else at its defaults (in particular, no frame step).
3. Open the job, then *Menu → Upload annotations → MOT 1.1* and choose `preannotations_mot.zip`.
4. **Correct every track.** Go through the whole clip with the track (interpolation) tools:

   | Fix | How |
   |---|---|
   | one object split into two IDs (the usual case after an occlusion) | select both tracks → **Merge** (shortcut M) |
   | two objects sharing one ID | **Split** the track at the frame where it jumps |
   | wrong class (every auto-rickshaw needs fixing: COCO has no class for it) | change the label of the track |
   | missed object | draw a new track; add keyframes every ~10 frames, and CVAT interpolates between them |
   | box only around the visible part | **draw the whole object, including the hidden part** (amodal box); keep it through the occlusion |
   | object fully hidden for a moment | keep the track and let CVAT interpolate across the gap, so the ID stays the same |
   | object leaves the frame | mark it **Outside** (O) from that frame on |
   | false box (shadow, poster, parked object you don't want) | delete the track; keep parked vehicles only if they occlude others |

   Rules: **one object = one ID for the whole clip**. Annotate every road user taller than about 20 pixels.
   Each person corrects one job; at the end, open the whole task together and check that IDs carry across the
   hand-over (around frame 225).
5. **Check:** play the clip at normal speed with only the IDs shown. Every ID should stay on one object.
6. *Menu → Export task dataset → MOT 1.1*, **untick "Save images"**. Rename the file to `own_clip_mot.zip`.

## 3b. Blind second annotation of 10 seconds (1–2 hours, promised in the proposal)

The proposal promised a check of how far a second annotator agrees with the first. To do it:
1. **Before looking at the corrected tracks,** the person who did *not* annotate frames 1–150 makes a new CVAT task
   from the same `frames.zip`, with the same labels. This time, **don't** upload the pre-annotations.
2. That person annotates frames **1–150** (10 s) from scratch, following the same rules, and
   exports them as MOT 1.1 without images. Rename the file to `own_clip_reannot_mot.zip`.
3. Commit it to `data_annotations/`. `run_all.sh` then scores the second pass against the first with TrackEval and
   reports IDF1 and identity switches between the annotators. If you skip this step, the report says that
   agreement was not measured.

## 4. Commit and run

```bash
cp ~/Downloads/own_clip_mot.zip data_annotations/
cp ~/Downloads/own_clip.json   data_annotations/
git add data_annotations && git commit -m "Own clip: annotations" && git push
```

Then run `bash run_all.sh` (Colab: `colab/P23_run_all.ipynb`). It downloads the video from the link in
`own_clip.json`, checks its checksum, cuts the same 450 frames and evaluates them. The log reports the number of
tracks, boxes and occlusion events. The study needs **at least 50 occlusion events** (Gate 1 of the proposal).
If there are fewer, the report says so, and the clip results are read as a case study rather than as statistics.

Do not commit the video or the frames. Only the annotation zip and `own_clip.json` belong in the repository.
