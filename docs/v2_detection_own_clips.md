# Detection study on our own clips: the loader stage

Written on 23 Dec 2026, before any of our clips exists, so before any detector has seen one. It adds only what the pre-registration (`docs/v2_detection_preregistration.md`, Section 11) left open: how our clips are loaded, and which clips are used. Every rule and number of the pre-registration applies unchanged.

**Code:**
- `tools/detstudy_own.py`: the stages for our clips.
- `tools/test_detstudy_own.py`: tests on made-up clips.

**Stamp:** `runs/v2/detstudy_own/prereg_hashes.txt` holds:
- the 18 entries of the FastTracker stamp. They were checked against `runs/v2/detstudy/prereg_hashes.txt` when this stamp was written: the pre-registration, `p23/detstudy.py`, the FastTracker runner and its tests, the 13 shared functions, and the config section with every decision number, are all unchanged;
- this note and the two new code files;
- the source of the CVAT reader functions the loader uses (`read_cvat_video`, `_read_member`, `frame_step` and `to_sequence` in `p23/cvat.py`), the label list, and the column list.

Every stage except `stamp` refuses to start if either stamp no longer matches.

## 1. The same code, not a copy

- The stamped stages `detect`, `evaluate_all` and `analyse` of `tools/detstudy_run.py` are called unchanged. Only the loading of a clip is new.
- They are given a copy of the config section that differs in two places only:
  - the video list is our clips;
  - the ground-truth classes are the stamped `own` entry, put where those stages read the FastTracker classes. That entry is: two-wheeler and cycle; bus, truck and mini-bus; no person class and no left-out class.
- **Riders.**
  - Riders are inside our ground-truth boxes, so nothing is joined on the ground-truth side: `own` has no person class.
  - On the detector side, COCO's person detections are still joined to its two-wheeler detections, as the stamped code does on every dataset. COCO boxes a rider apart from the vehicle. Without the join, its boxes would miss our rider-inclusive boxes at IoU 0.5, and that would favour UVH-26.
  - This is on purpose. Don't "fix" it.

## 2. Which clips

- Each clip is a folder `data/own/<clip>/` with three files:
  - `<clip>_cvat.zip`: the final "CVAT for video 1.1" export (annotation guide, Step 7);
  - `frames.zip`: the kit's `frames.zip` that the CVAT task was made from (`tools/pre_annotate.py`);
  - `clip.json`: the kit's clip record, with `"prelabels": true` or `false` added, saying whether the kit's pre-labels were loaded into the task.
- **Every clip annotated under the guide is used, the pilot included.** No clip is left out because of what it shows or how the detectors do on it. `data/own/` must hold exactly these clips.
- The only clips left out are those that fail a check in Section 3. That is recorded in `frames.json` before detection.
- **One confirmatory run.** It is done after the last clip is annotated. No confirmatory result is worked out on part of the set. The `manifest` stage is refused once detection has started, so no clip can be added after the first detector run.

## 3. Checks before detection (the `manifest` stage)

For each clip, all of these must hold:
1. The three files exist. `clip.json` says whether pre-labels were used, and gives the frame rate, frame count and image size.
2. The export loads with the guide's labels only. A misspelt label stops the load.
3. The CVAT task uses the whole `frames.zip`, with no frame step and no start frame. Then our frame f is exactly the image numbered f (CVAT's frame f − 1).
4. `frames.zip` holds `000001.jpg`, `000002.jpg`, … with no gaps. There are as many as the CVAT task has frames, and as many as `clip.json` says. No box lies after the last image.
5. The first and last images have the size given in the export and in `clip.json`.

**What gets recorded:**
- A clip that passes has its frames unpacked into `data/own/<clip>/frames_detstudy/`.
- `frames.json` records the sha256 of the export, of `frames.zip`, of `clip.json` and of the unpacked frames.
- Every later stage checks the export and the unpacked frames against these hashes before using a clip.

No detector-based alignment check is used. The annotators drew their boxes on these exact images, so the count, size and hash checks are enough. The FastTracker alignment check also has the tie flaw described in `docs/v2_detection_deviations.md`.

## 4. Device and frame step

- **Device:**
  - If torch, Ultralytics, Python and the platform are the same as in `runs/v2/detstudy/timing.json`, its device and per-frame times are used.
  - Otherwise the stamped timing stage runs again on `task_tunnel`. That needs this Mac and the FastTracker frames.
- **Frame step k:** the stamped rule, applied to our clips' frame count: the smallest k for which the estimated run fits in 12 hours, with both detectors at both sizes. At the FastTracker speed, k = 1 up to about 57,000 frames, which is 95 minutes of video at 10 fps.

## 5. Exploratory checks, planned now

These are reported next to the result and labelled exploratory. They have no verdict.

1. **The `scene_hidden` tick.**
   - The hidden share stays Eq. 1 from the boxes, as pre-registered, so a pole or sign hiding a two-wheeler is not counted in it.
   - Check (a): ticked boxes are counted as at least partly hidden. A tick means at least half hidden, which lies in the partly band. This moves some boxes from near-visible to near-partly. It cannot change the primary result, which pools both bands.
   - Check (b): the primary comparison without ticked boxes.
2. **Pre-labels.**
   - The primary comparison is worked out separately for clips with and without the kit's pre-labels.
   - The reason: the pre-labels come from RT-DETR-L. That model is neither of the two compared detectors, but it is trained on COCO, like one of them.
3. **The blind second annotation** (guide, Step 8).
   - The primary comparison is repeated on the frames the second person annotated: once with their boxes as ground truth, and once with the first person's.
   - The code for this will be written when that annotation exists.

## 6. Changes after this stamp

Any change after this stamp is a deviation. That includes a fix to the CVAT reader after the team's real Step 0 export. It goes into `docs/v2_detection_deviations.md` with its reason and its effect on the numbers, as the pre-registration's Section 10 asks.

A reader fix made before any detector has seen our clips cannot have been shaped by results. It is still recorded.
