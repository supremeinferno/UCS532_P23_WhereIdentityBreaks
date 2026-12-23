# Hidden Behind the Bus: an occlusion-labelled tracking benchmark for Indian junctions, and a pre-registered study of detection near large vehicles

**First draft, 23 Dec 2026.** Author: Pranav Garg.

How to read this draft:
- **[WAITS]** marks what needs our own clips, the ethics approval or an open decision.
- The plan behind it, with the claims we may and may not make, is `docs/v2_paper_skeleton.md`.
- Citations are in square brackets, by short name and year. Every one is in the list at the end, taken from the checked list in `docs/v2_related_work.md`. Work from before 2023 is marked "older": we cite it only where we use it.

## Abstract

[WAITS for the confirmatory result. Written last.]

## 1. Introduction

In dense mixed traffic, a pedestrian, a cyclist or a two-wheeler often passes behind a bus and comes out on the other side. If the tracker gives them a new identity there, one person is counted twice and their path is cut in two. Anything computed from paths, such as turning counts or conflicts at a junction, is then wrong for these road users first. [WAITS: one sentence with road-safety figures for India, with a source.]

Common scores do not show where this happens. HOTA [HOTA 2021, older] and IDF1 [IDF1 2016, older] are computed over whole videos and do not say where an identity was lost. Recent work scores each occlusion event on its own [Generator 2026]. We use that view to ask what limits identity in traffic when a small road user passes behind a large vehicle.

We first tried the obvious remedy, a better guess of where the hidden object is. In a test on FastTracker-MOT [FastTracker 2025] with rules fixed in advance, we moved a hidden track along with the vehicle hiding it, building on an older idea [Huang & Essa 2005, older]. It kept 9 of 27 identities, and the plain tracker kept 16 (Section 7). Tracing single events pointed somewhere else. In 37 of the 64 cases, the road user had never been tracked before it went behind the vehicle. In 31 of those 37, the detector had missed it or scored it too low to be used. That count is exploratory, but it moved our question from tracking to detection:

- **Q1.** Are two-wheelers near a bus or truck missed more often than those far from one, even when they are mostly visible?
- **Q2.** Does a detector trained on Indian traffic miss fewer of them than the same detector trained on everyday photographs?

The public videos we have cannot answer these questions. In FastTracker-MOT, only 3 of the 12 videos have at least 50 boxes of two-wheelers near a bus or truck, so even a result that points the same way in every video could not reach p < 0.05. The Indian clips that are public are very short and have no occlusion labels [TrafficMOT 2024]. Single pictures can answer Q1: BMD-45 [BMD-45 2026] has 1,948 pictures from Bengaluru's traffic cameras that the Indian detector never saw and that show a two-wheeler beside a bus or truck. We tested Q1 on them, with rules fixed in advance (`docs/v2_pictures_preregistration.md`), and the answer was no (Section 8.1). None of four detectors missed two-wheelers beside a bus or truck more often than others of the same size in the same picture. A look that we had not planned suggests that being covered matters much more than being beside. For Q2 these pictures show only the Indian detector's home ground, because it was trained on pictures from the same camera network. The deciding test of Q2, and all of tracking, need new clips.

We contribute:

1. **A benchmark** of [WAITS: number] minutes from [WAITS: number] Indian junctions, filmed by fixed cameras. It has long clips, identities checked by people, and a label for every occlusion that says who hid whom.
2. **An evaluation protocol**, documented and tested with controls, that scores identity per occlusion event.
3. **Two pre-registered detection studies** of two-wheelers near buses and trucks, one on videos and one on 1,948 pictures. They compare one architecture with two sets of training data. In the pictures, a bus or truck beside a mostly visible two-wheeler did not make it harder to find.
4. **A negative result.** Carrying a hidden track along with its occluder did not help, in a test whose rules were fixed in advance.

## 2. Related work

**Identity through occlusion.** [Generator 2026] scores identity recovery for each occlusion event on DanceTrack. [Quo Vadis 2022, older] measured identity before and after an occlusion by its length. We use this way of scoring and do not claim it as new. [CAST 2026] proposes another way to count identity errors, and [GHOST 2023] analyses association by visibility. Two recent studies show how much depends on settings. The abstract of [Hidden or Gone 2026] reports that a tuned track-memory length captures most of the gain from modelling visibility. [Tuning study 2026] gains up to 4.38 HOTA by re-tuning known trackers. We therefore state every track lifetime in seconds, report the full range of lifetimes, and tune nothing on our test clips.

**Using the occluder.** [Huang & Essa 2005, older] let hidden objects move with the object in front. [TCOW 2023] has a "jump to occluder" baseline for segmentation. [OA-SORT 2026] reads depth order from the bottom edges of boxes, as our hidden share does. [TAO-Amodal 2023] labels whole objects, including their hidden parts, which is also our rule for hidden road users.

**Traffic data from India.** [TrafficMOT 2024] is the closest dataset: traffic cameras in 8 Indian cities, with identities on 78 clips of 30 frames, of which 27 are public. It has no occlusion labels. [TrafficCAM 2025] adds segmentation masks to the same footage, without identities. [UVH-26 2025] and [BMD-45 2026] offer large sets of labelled traffic-camera images, without identities. [IDD-PeD 2025] labels occlusion on every box, for pedestrians seen from a car. Other Indian sets are filmed from vehicles [IDD-X 2024; IDD-3D 2023; METEOR 2023; MotoVerse 2026]. [Rathore 2026] learns entry and exit regions from 25 police cameras in Bengaluru. Its identities come from an automatic tracker, and its data was announced but not released when we last checked. [WAITS: check both again before submission.]

**Traffic tracking benchmarks and trackers.** FastTracker-MOT [FastTracker 2025] has 12 public traffic-camera videos with dense ground truth. Its labels carry no occlusion information, so we compute it. Our baselines are online trackers from 2023 onward that need no training on the target data: [OC-SORT 2023], [Deep OC-SORT 2023], [StrongSORT 2023], [Hybrid-SORT 2024] and [BoostTrack++ 2025].

## 3. The benchmark

**Filming.** Two or three junctions are filmed from a raised, fixed spot, by day or where the junction is well lit, at 1080p and 30 frames per second. Clips of 30–60 seconds are cut from longer recordings and annotated at 10 frames per second. [WAITS: sites, minutes, dates.]

**Labels.** There are 12 classes: pedestrian, cycle, two-wheeler, auto-rickshaw, e-rickshaw, car, light commercial vehicle, mini-bus, bus, truck, animal and other. Riders belong inside the box of their cycle or two-wheeler, as in UVH-26. Areas that cannot be labelled reliably are marked as ignore regions.

**Boxes and identities.** A box covers the whole object, including the part that is hidden, and it stays while the object is hidden. An object keeps one identity for as long as it is in the picture, through every occlusion. An object that leaves the picture and returns gets a new one. Every road user at least 20 pixels tall is labelled.

**Who hid whom.** Our code proposes the occlusions: runs of frames in which an object is at least half covered by boxes in front of it, or in which the annotator marked it as hidden by something without a box, such as a pole or a sign. A person then judges each one from a strip of pictures. They confirm that the object was mostly hidden and name what hid it most. The occluder's column starts empty, so the code's own guess cannot lead the annotator. People can also add occlusions that the code missed.

**Quality.** A second person annotates about 10% of the video again, without seeing the first version. We report the agreement on boxes and identities (HOTA, IDF1 and MOTA), and the agreement on the occluders of 30 occlusions that both people judged. [WAITS: the agreement scores, and Table 1 with clips, minutes, boxes, tracks and occlusions.]

## 4. Evaluation protocol

**Hidden share.** For an object with box *B* in one frame, let *F* be the set of boxes whose bottom edge is lower in the image. From a raised camera these are the objects in front. The hidden share is the part of *B* that they cover:

> share(*B*) = area(*B* ∩ ∪*F*) / area(*B*)  (Eq. 1)

The box in *F* that covers most of *B* is its occluder. On our clips, people name the occluder instead.

**Occlusion events.** A frame is hidden if the share is at least 0.5, if the annotator marked the object as hidden, or if the object has no box there. An event is an unbroken run of hidden frames with a visible frame on both sides. Runs in which the object leaves the picture do not count, and neither do runs in which it enters an ignore region. A **target event** is a pedestrian, cycle or two-wheeler hidden by a bus, truck or mini-bus.

**Outcome.** Tracker boxes are matched to the ground truth at an IoU of at least 0.5. The entry identity is the one the tracker gave the object at its last matched frame, at most 5 frames before the event. The event is **kept** if the same identity is on the object in any of the 5 frames after it, **switched** if only another identity is, and **lost** if none is. An event without an entry identity is **untracked**: there was nothing to lose. Survival is the share of kept events among all events that were tracked. Five frames are 0.5 s on our clips and 0.17 s at FastTracker's 30 frames per second.

**Overall scores.** We report HOTA, IDF1 and MOTA [CLEAR MOT 2008, older] from TrackEval at a fixed version. Ground-truth and tracker boxes centred in an ignore region are removed first. On FastTracker-MOT our scores cannot be compared with those in its paper. Its evaluation script counts the ignore region as an object and matches MOTA and IDF1 at an IoU of 0.1.

**Controls.** On every video, the ground truth used as a tracker must score 100, and swapping two identities once must give exactly two identity switches.

**Statistics.** Events in one video share its camera and its traffic, so intervals resample whole videos or clips (10,000 times, fixed seed). Paired comparisons use the events that both trackers were following. Their list was fixed before any clip existed, and they are descriptive.

## 5. Detection study

The questions, data, code and decision rule were written down and stamped with a hash before either detector ran on a FastTracker frame, and the part that loads our clips before any clip existed. The code refuses to run if a stamped file has changed.

**Detectors.** Both are YOLO11-X, trained at an image size of 640. One has COCO weights [COCO 2014, older], the other the released UVH-26 weights, trained on traffic-camera images from Bengaluru [UVH-26 2025]. So the architecture is the same and the training data differs.

**Matching.** FastTracker boxes a rider apart from the vehicle, while UVH-26 and our clips put the rider inside its box. A fixed geometric rule therefore joins riders and vehicles, and a detection counts if it matches either the bare or the joined box at an IoU of at least 0.5. Matching is one-to-one, highest score first.

**Near and far.** A two-wheeler is near a large vehicle if the gap between their boxes is at most the two-wheeler's own height. By hidden share it is visible (below 0.25), partly hidden (0.25 to below 0.9) or mostly hidden (0.9 and above). Mostly hidden boxes are left out of every test, because no detector can be expected to find them.

**Primary test (Q2).** The quantity is UVH-26's recall minus COCO's on near two-wheelers that are visible or partly hidden, at a score of 0.25. The unit is the video, and a video needs at least 50 such boxes. The verdict "UVH-26 higher" needs three things: an exact sign test over videos with p < 0.05, a 95% interval above zero, and a precision no more than 0.05 below COCO's. "COCO higher" needs the same the other way round. Anything else is "no clear difference".

**Secondary analyses** have no verdict of their own. They are the far group, each hidden-share band, equal precision, image size 1280, box height, and Q1: far recall minus near recall for each detector.

**Two datasets.** FastTracker-MOT gives a first look. With 3 eligible videos the smallest possible p is 0.25, so it cannot confirm anything, and we said so before running it. It is not blind either. An older detector with COCO weights, YOLOv8m, had already run on these videos for the test in Section 7, and what it missed there led to our question. Our clips are the confirmatory test, with the same code and the same rules. At least 6 eligible clips are needed for p < 0.05, and we aim for at least 10.

**The picture test.** The same detectors and the same matching run on 1,948 pictures of [BMD-45 2026] that are not in UVH-26 and show a two-wheeler beside a bus or truck. Each mostly visible two-wheeler beside one (hidden share below 0.25) is compared with its partners: two-wheelers in the same picture that are not beside one, with height and width both within a factor of 1.35. The gap is the share of partners found minus the share of these two-wheelers found. Pictures that share a scene form one group, and whole groups are resampled 10,000 times. The two main results, one per detector, use 97.5% intervals. The pictures do not name their cameras, so every verdict uses an interval made 1.5 times wider. "No large difference" means that this wider interval includes zero and stays within 10 points on both sides. Two more networks with COCO weights, YOLO26-X [YOLO26 2026] and RT-DETR-X [RT-DETR 2024], show whether a result belongs to one network only. The rules were in our public repository before we ran any detector on any picture of this test.

**One deviation.** It concerns the videos. The planned check that frames and ground truth line up in time failed for 11 of the 12 videos, because of a flaw in the check: when several time shifts scored the same, it reported the most negative one. A sharper check and pictures of 18 frames showed that the videos line up. The team approved using all 7 study videos before the study had any two-wheeler result. One stretch of 184 frames cannot be judged either way, and we also report the result without it.

## 6. Tracker baselines

All baselines run from one library at one fixed version (BoxMOT 26.0.0) with the settings it ships, and all get the same boxes. There are two exceptions, both fixed before any tracker ran on our clips. The time a lost track is kept is set to 1 s for all of them. BoostTrack++ comes with a rule, made for people, that deletes every box more than 1.6 times as wide as it is tall. In FastTracker's ground truth that would delete 16% of all boxes and 21% of the car boxes, so the rule is off. A second row shows the tracker as shipped.

We checked the library against official code where we run both. At the official settings and on perfect boxes, its OC-SORT and ByteTrack agree with the official versions within 0.2 points of HOTA and IDF1 on each of seven FastTracker-MOT videos. The other four baselines were not compared with their official code.

Every tracker gets three inputs: perfect boxes of the objects that are not hidden, COCO detections and UVH-26 detections. UVH-26 has no pedestrian class, so both detector inputs share the same pedestrian boxes and differ only in the vehicles. We also report lifetimes of 0.5 to 5 s in full. No value is picked from them, because that would be tuning on the test data. [WAITS: the table.]

## 7. A negative result: moving a hidden track with its occluder

**The idea.** While a small road user is hidden behind a bus or truck, its track moves with that vehicle and keeps its own motion relative to it, so that it waits where the road user will come out. We added this to [SORT 2016, older] and [OC-SORT 2023]. The settings and the pass rule were hash-stamped before the first run. The plan was first committed together with the result, so our repository cannot prove that order.

**The result.** On FastTracker-MOT there are 64 target events in 7 videos. In the primary comparison, with detections from YOLOv8m and a lifetime of 90 frames, both versions of OC-SORT were following 27 of them. The new version kept 9 and the plain one 16. The difference in survival is −0.26 (exact McNemar p = 0.016 against the idea; 95% interval over videos −0.43 to 0.00). With perfect boxes it kept 47 of 64, against 59. It never saved a target event that the plain tracker lost.

**Why.** All the losses are in two night videos at 15 frames per second. While attached, the hidden track copied the changes in the bus's speed, and the noise in the tracker's estimate of that speed. The hidden road users there were slow pedestrians, and their tracks were pushed 100 to 300 pixels away. The plain assumption, that a pedestrian keeps their own slow motion, was the right one. For two-wheelers the idea changed nothing.

## 8. Results

### 8.1 Detection in public pictures

The main comparison has 1,374 two-wheelers beside a bus or truck, from 805 pictures.

| Network | Training data | Found beside a bus or truck | Partners found | Gap in points | Verdict |
|---|---|---|---|---|---|
| YOLO11-X | COCO | 48.3% | 45.8% | −2.5 [−6.3, +1.2] | No large difference |
| YOLO11-X | UVH-26 | 90.3% | 84.4% | −5.9 [−8.9, −3.0] | Missed less often |
| YOLO26-X | COCO | 56.0% | 54.3% | −1.7 [−5.1, +1.6] | No large difference |
| RT-DETR-X | COCO | 70.4% | 69.0% | −1.4 [−5.0, +2.1] | No large difference |

**Q1.** Being beside a bus or truck costs the COCO detector less than 10 points, and the UVH-26 detector finds those two-wheelers more often than their partners. The other two networks agree with the first. Both verdicts stay the same at image size 1280, with only the two-wheelers hidden less than 5%, with a stricter and a looser size rule, and with lenient matching. So a bus or truck beside a mostly visible two-wheeler does not make it harder to find. We had expected the opposite. A bus or truck is also within 10 points of any other vehicle, for both detectors.

**Q2.** Of all 4,167 mostly visible two-wheelers beside a bus or truck, UVH-26 found 87.9% and COCO 49.3%, a difference of +38.6 points [+36.9, +40.4]. Its precision was 65.9% against 76.8%. The rule allows at most 5 points less, so we do not call it a win. It is also UVH-26's best case, on its home ground.

**Not planned, looked at afterwards.** We compared 1,751 partly hidden two-wheelers (0.25 to 0.9) with mostly visible ones of the same size in the same picture. COCO found 27.5% against 46.7%, and UVH-26 73.1% against 86.6%. Most of UVH-26's wrong boxes come from one fault: it draws a giant box around a small two-wheeler (3,704 of its 15,727 two-wheeler boxes). Without these its precision would be 86.2%. Both are leads for a new test. All tables are in `docs/v2_pictures_result.md`.

### 8.2 Detection, first look on FastTracker-MOT

Only 3 videos meet the pre-registered minimum of 50 near two-wheeler boxes, so the sign test cannot reach p < 0.05 there (the smallest possible p is 0.25). We report this as a first look. UVH-26's recall on near two-wheelers was 0.316 against COCO's 0.111, a difference of +0.205 (95% interval over videos [+0.153, +0.249]; UVH-26 higher in 3 of 3 videos). Together these videos hold only 10 such two-wheelers. The pre-registered label is "no clear difference", the only one that so few videos allow.

At the same score threshold, precision was 0.235 for UVH-26 and 0.350 for COCO. UVH-26's is lower by more than the 0.05 that the rule allows, which alone would have ruled out a win, however many videos agreed. With both set to the same precision, the recall difference is +0.162: the lead is smaller, so part of it comes with false alarms. At image size 1280 the difference is +0.158 [−0.231, +0.329], with UVH-26 higher in 2 of 3 videos, so the lead is not steady there.

For Q1, far recall minus near recall was +0.051 [−0.052, +0.267] for COCO and −0.142 [−0.302, +0.218] for UVH-26. So only COCO misses a larger share of the two-wheelers near a bus or truck than of those far from one, in these 3 videos. COCO's interval includes zero, so that may be chance. These secondary numbers carry no verdict. All tables, by video, hidden share and box height, are in `docs/v2_detection_result.md`.

### 8.3 Detection on our clips (confirmatory)

[WAITS]

### 8.4 Trackers on our clips

[WAITS]

## 9. Limitations

- **Few places.** Our clips come from [WAITS: number] junctions in one region, by day or in good light. They do not stand for all Indian traffic.
- **A raised camera.** The rule "lower bottom edge means nearer" holds for a raised camera and flat ground. It fails for objects on a slope or a flyover. Annotators correct it on our clips, but nobody has done so on FastTracker-MOT.
- **Two versions of each box.** On FastTracker-MOT, the hidden share uses the vehicle's bare box, while near and far use the box joined with its riders.
- **More than the training data differs.** The two sets of weights share an architecture and an image size, but their class lists differ, and their training recipes may differ too. The study compares two released models. It does not isolate the training images as the cause.
- **Shared pedestrians.** The detector inputs for tracking share pedestrian boxes from the COCO model, so they compare vehicle detection only.
- **Pictures from one city, by day.** The picture test covers Bengaluru's traffic cameras only. "Beside" is measured in the picture, not on the road. Its labels started from a detector's boxes, so a two-wheeler that both this detector and the volunteers missed is not counted. Of the mostly visible two-wheelers beside a bus or truck, a third have a partner of the same size, and Q1 is answered for those.
- **A first look only, and not a blind one.** FastTracker-MOT has 3 eligible videos with 10 two-wheelers near a large vehicle. We chose the question after a COCO-trained detector had missed many of the two-wheelers in these same videos, so the comparison there may lean towards UVH-26.

## 10. Ethics and data release

[WAITS for the approval.] Filming starts only after the institute's ethics committee has approved the study or exempted it in writing, and after each site's owner has given written permission. Only the author and one helper can open the raw footage, and it is never uploaded. The clips are labelled and analysed unblurred on the author's own computer, so every number comes from the original frames. Before anything is shown or released, faces and number plates are blurred in every frame [EgoBlur 2023], and the author looks through every blurred clip from start to end. Blurring can affect vision models [Hukkelås 2023], so results on the released frames may differ. [WAITS: the terms of use of the released clips and the licence of the labels.]

## 11. Use of AI

The code for this project was written by Claude (Anthropic), an AI assistant. Claude also wrote the pre-registrations, the evaluation protocol, the annotation guide and the first draft of this text. It searched the literature with AI research agents; every arXiv number was then checked against arXiv's record, and venues against Crossref or the proceedings page where one exists. Claude alone judged the pictures of the frame check [WAITS: a person's look]. The author approved the project's direction and the deviation in Section 5. All annotation is done or corrected by people. [WAITS: keep only what is true at submission.]

## References

- **[BMD-45 2026]** Sharma et al., BMD-45. CVPR 2026 Findings. [link](https://arxiv.org/abs/2604.24419)
- **[BoostTrack++ 2025]** Stanojević et al., BoostTrack++. Filomat 39(16), 2025. [link](https://doi.org/10.2298/fil2516685s)
- **[CAST 2026]** CAST: Evaluating Multi-Object Trackers with Context-Aware Switch and Transfer Scores. WACV 2026. [link](https://wacv.thecvf.com/virtual/2026/oral/1167)
- **[CLEAR MOT 2008, older]** Bernardin and Stiefelhagen. EURASIP Journal on Image and Video Processing, 2008. [link](https://doi.org/10.1155/2008/246309)
- **[COCO 2014, older]** Lin et al. ECCV 2014. [link](https://doi.org/10.1007/978-3-319-10602-1_48)
- **[Deep OC-SORT 2023]** Deep OC-SORT. ICIP 2023. [link](https://doi.org/10.1109/icip49359.2023.10222576)
- **[EgoBlur 2023]** Raina et al., EgoBlur. arXiv, 2023. [link](https://arxiv.org/abs/2308.13093)
- **[FastTracker 2025]** Hashempoor et al., FastTracker and its benchmark. arXiv, 2025. [link](https://arxiv.org/abs/2508.14370)
- **[Generator 2026]** Yang et al., The generator is the tracker. arXiv, 2026. [link](https://arxiv.org/abs/2607.17120)
- **[GHOST 2023]** Seidenschwarz et al., Simple Cues Lead to a Strong Multi-Object Tracker. CVPR 2023. [link](https://arxiv.org/abs/2206.04656)
- **[Hidden or Gone 2026]** Dasari et al., Hidden or Gone? Research Square preprint, 2026. Only its abstract has been read so far. [link](https://www.researchsquare.com/article/rs-11472618/v1)
- **[HOTA 2021, older]** Luiten et al., HOTA. International Journal of Computer Vision, 2021. [link](https://doi.org/10.1007/s11263-020-01375-2)
- **[Huang & Essa 2005, older]** Tracking multiple objects through occlusions. CVPR 2005. [link](https://doi.org/10.1109/cvpr.2005.350)
- **[Hukkelås 2023]** Hukkelås et al., Does Image Anonymization Impact Computer Vision Training? CVPR Workshops 2023. [link](https://openaccess.thecvf.com/content/CVPR2023W/WAD/papers/Hukkelas_Does_Image_Anonymization_Impact_Computer_Vision_Training_CVPRW_2023_paper.pdf)
- **[Hybrid-SORT 2024]** Yang et al., Hybrid-SORT. AAAI 2024. [link](https://doi.org/10.1609/aaai.v38i7.28471)
- **[IDD-3D 2023]** Dokania et al., IDD-3D. WACV 2023. [link](https://arxiv.org/abs/2210.12878)
- **[IDD-PeD 2025]** Bokkasam et al., IDD-PeD. ICRA 2025. [link](https://doi.org/10.1109/ICRA55743.2025.11128395)
- **[IDD-X 2024]** Parikh et al., IDD-X. ICRA 2024. [link](https://doi.org/10.1109/ICRA57147.2024.10609989)
- **[IDF1 2016, older]** Ristani et al. ECCV 2016 Workshops. [link](https://doi.org/10.1007/978-3-319-48881-3_2)
- **[METEOR 2023]** Chandra et al., METEOR. ICRA 2023. [link](https://doi.org/10.1109/icra48891.2023.10161281)
- **[MotoVerse 2026]** Paturkar et al., MotoVerse. arXiv, 2026. [link](https://arxiv.org/abs/2611.06007)
- **[OA-SORT 2026]** Li et al., Occlusion-Aware SORT. CVPR 2026. [link](https://arxiv.org/abs/2603.06034)
- **[OC-SORT 2023]** Cao et al., OC-SORT. CVPR 2023. [link](https://arxiv.org/abs/2203.14360)
- **[Quo Vadis 2022, older]** Dendorfer et al., Quo Vadis. NeurIPS 2022. [link](https://arxiv.org/abs/2210.07681)
- **[Rathore 2026]** Rathore et al., trajectories from 25 police cameras in Bengaluru. arXiv, 2026. [link](https://arxiv.org/abs/2607.10949)
- **[RT-DETR 2024]** Zhao et al., DETRs Beat YOLOs on Real-time Object Detection. CVPR 2024. [link](https://doi.org/10.1109/CVPR52733.2024.01605)
- **[SORT 2016, older]** Bewley et al. ICIP 2016. [link](https://doi.org/10.1109/ICIP.2016.7533003)
- **[StrongSORT 2023]** Du et al., StrongSORT. IEEE Transactions on Multimedia, 2023. [link](https://doi.org/10.1109/tmm.2023.3240881)
- **[TAO-Amodal 2023]** Hsieh et al., TAO-Amodal. arXiv, 2023. [link](https://arxiv.org/abs/2312.12433)
- **[TCOW 2023]** Van Hoorick et al., Tracking through containers and occluders. CVPR 2023. [link](https://arxiv.org/abs/2305.03052)
- **[TrafficCAM 2025]** Deng et al., TrafficCAM. IEEE Transactions on Intelligent Transportation Systems, 2025. [link](https://doi.org/10.1109/tits.2024.3510551)
- **[TrafficMOT 2024]** Liu et al., TrafficMOT. ACM Multimedia 2024. [link](https://doi.org/10.1145/3664647.3681153)
- **[Tuning study 2026]** Adžemović, re-tuning tracking baselines with a multi-fidelity search. arXiv, 2026. [link](https://arxiv.org/abs/2609.12261)
- **[UVH-26 2025]** Sharma et al., UVH-26. arXiv, 2025. [link](https://arxiv.org/abs/2511.02563)
- **[YOLO26 2026]** Jocher et al., Ultralytics YOLO26. arXiv, 2026. [link](https://arxiv.org/abs/2606.03748)

Software: Ultralytics YOLO11 and YOLOv8, BoxMOT 26.0.0, TrackEval at commit `12c8791`, CVAT.
