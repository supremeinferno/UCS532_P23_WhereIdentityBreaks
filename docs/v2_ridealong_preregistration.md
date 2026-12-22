# Ride-along prototype test: settings fixed before the first run

Written 22 Dec 2026, before any ride-along result was seen. Nothing below is tuned on the test data.

## Question
Does ride-along keep more identities through occlusions where a small object (a person, bicycle, motorbike or e-scooter) is hidden behind a bus or truck? The comparison is with the same tracker at the same track lifetime.

## Method (fixed)
While a track is lost, it is attached to an occluder if all three conditions hold:
- the occluder is a track matched in this frame;
- its bottom edge is lower in the image than the lost track's bottom edge, i.e. it is nearer the camera;
- its area is at least 2.0 times the lost track's area, and it covers at least 30% of the lost track's predicted box.

Attachment is tried only in the first 3 frames after the track is lost (3 frames at any frame rate). "Matched in this frame" means the track had a detection in this frame and had one before, so a track born in this frame cannot be an occluder. If several tracks qualify, the one covering the largest share of the lost track wins. At attachment, two things are recorded: the offset `d` between the two centres, and the relative velocity `u` (the track's own velocity minus the occluder's).

There are three variants, all fixed before any run:
- **Ride-along (primary).** While attached, the offset keeps changing with the relative velocity (`d ← d + u`). The track's centre is the occluder's centre plus `d`, its velocity is the occluder's velocity plus `u`, and its scale velocity is 0. On each axis, once the centre is at or past the occluder's edge and still moving outwards, it stops at that edge and that component of `u` becomes 0. It then waits there, moving with the occluder, so the object is looked for where it must come out. A centre that is still outside the occluder but moving inwards, i.e. an object just going behind, is left alone.
- **Locked (ablation).** The same, with `u = 0` and no edge rule: the track keeps a fixed offset from the occluder. This is the idea of Huang & Essa (CVPR 2005), and the primary variant is what goes beyond it.
- **Free (ablation).** The same as ride-along, without the edge rule. Over a constant-velocity stretch this is almost the tracker's own prediction. It adds only the occluder's changes of speed, and it freezes the box size, as all three variants do. It shows whether a gain comes from the edge rule.

The attachment ends when any of these happens:
- the track is matched again;
- the occluder's track is deleted;
- the track reaches its lifetime and is deleted by the tracker, as usual.

The tracker code is used as published. Ride-along only edits the Kalman state of hidden tracks between frames. It never reads ground-truth occlusion or occluder labels.

*Changed before any run:*
- The first draft of this note had only the locked variant. While writing the code it became clear that locking drags a pedestrian who crosses behind a bus along with the bus. So the relative-motion variant became primary and locked became the ablation.
- The free ablation, the tie-break rule and the 15 fps rule below were added at the same stage.
- A code review then found that the first edge rule also stopped an object at the edge it went in by, since a detector loses an object before half of it is hidden. That is the same failure. The rule above, which stops only an object moving outwards, replaced it.
- The review also fixed the order in which chained attachments are moved, gave the "switched" guard its tolerance, made the McNemar test exact and named it as the gate, and added the ignore-region rule for events.

No ride-along outcome had been seen when any of these changes was made.

*What was looked at before the run.* These checks used test data, but no event outcome or metric was computed:
- **Equality checks:** on the first 600 frames of task_day_occlusion, with the YOLOv8 input, both hosts with ride-along off, and with an impossible attach threshold, reproduce the published trackers exactly.
- **Mechanics check:** the same 600 frames printed how many attachments were made (about 55), how they ended (about half matched again) and whether track IDs changed.
- **Synthetic scenes:** these confirmed the intended behaviour. Base loses a motorbike when a bus brakes, and the three variants keep it. Locked loses a pedestrian crossing behind a bus, and ride-along keeps it.

The sha256 of this note and of the two code files was recorded in `runs/v2/prereg_hashes.txt` before the first run.

## Arms
Each host is run at the two lifetimes, L = 30 and L = 90 frames. Both values were fixed in v1: 30 is ByteTrack's default and 90 is v1's `sweep_long_life`. L is counted at 30 fps, so the two 15 fps videos use 15 and 45 frames; ByteTrack scales its buffer the same way.

| Host | Base arm | Ride-along arms (same L) |
|---|---|---|
| OC-SORT (primary host) | OC-SORT, L | + ride-along; + locked; + free |
| SORT | SORT, L | + ride-along; + locked; + free |

Reference arm: ByteTrack at its default settings.

Results are also reported by how long the object was hidden: 1–5, 6–15, 16–30, 31–90 and more than 90 frames. These bins are for reporting only and are not part of the decision.

## Inputs
1. **YOLOv8m detections** (v1's cached files, conf 0.1). This is the primary input: detections are really missing here.
2. **Oracle**: ground-truth boxes only while the hidden fraction is below 0.5. This is an upper bound only. It hides boxes using the same bottom-edge geometry that ride-along uses to choose the occluder.

## Data and events
- **Data:** FastTracker-MOT, all 12 videos, ground truth from Fleyderer/FastTracker-Benchmark-MOT, which is identical to the official March 2026 files.
- **Ignore regions:** each video has one fixed ignore box (class 9). It is removed from the ground truth. GT boxes and tracker boxes whose centre falls inside it are left out of TrackEval, the usual don't-care rule.
- **Events:** v1's Eq. 1 and event rule (hidden fraction ≥ 0.5), recomputed after the fixes. Two kinds of event are excluded: one that contains absent frames next to the image border (an object leaving the frame, 5 events), and one whose box centre enters the ignore box (2 events, none of them target events).
- **Target events:** the occluded object is class 1, 7, 8 or 14 (person, bike, motorbike, pm) and the main occluder is class 2, 3, 4, 5 or 13 (buses, trucks, heavy equipment). Labels are used for evaluation only.
- **Outcome:** kept, switched or lost, with v1's rule, w = 5 frames.

## Primary comparison
OC-SORT + ride-along against OC-SORT at L = 90, on the YOLOv8 input and the target events. The test is paired: only events tracked at entry by both arms count. Statistics:
- difference in survival;
- exact McNemar test, a two-sided binomial test on the discordant pairs at any sample size. This is the gate in the decision rule. It treats events as independent, which they are not.
- 95% interval from a video-level bootstrap (10,000 resamples), reported beside the test as the honest measure of uncertainty. It is not part of the gate.

## Decision rule
Fixed in advance.

| Verdict | Condition |
|---|---|
| **Promising** | Paired difference on target events ≥ +0.05 and exact McNemar p < 0.05, while the guards hold |
| **Weak** | Difference > 0 but short of that, guards hold |
| **No-go** | Difference ≤ 0, or a guard fails |

The guards are measured on all events and all ground truth:
- paired survival over all events drops by no more than 0.01;
- HOTA drops by no more than 0.5;
- IDSW rises by no more than 2%;
- the number of paired target events that end "switched" rises by no more than max(1, 5% of the paired target events).

The same rule is applied to every variant, host, lifetime and input, but only the primary comparison counts; the rest are exploratory.

After the fixes there are 993 events, and 64 of them are target events. They come from 7 of the 12 videos, so any verdict is a go/no-go signal, not proof. The real test is the team's own Indian clips, with hand-marked occluders.
