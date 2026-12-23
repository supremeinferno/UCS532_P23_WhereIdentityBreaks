# Picture test: pre-registration

**Are two-wheelers beside a bus or truck missed more often than others, in pictures from Indian traffic cameras?**

Written on 23 December 2026, before we ran any detector on any picture of this test.

**Settings:** `configs/pictures.yaml`. The two detectors, the matching and the resampling come from the section `detection_study` of `configs/default.yaml`, which is locked.

**Code:**
- `p23/picstudy.py`: the choice of pictures and the analysis.
- `tools/picstudy_run.py`: runs the stages.
- `tools/test_picstudy.py`: tests on made-up boxes.

**Pictures:** `configs/pictures_list.csv` names all 1,948, with the size and sha256 of each file.

**Stamp:** `runs/v2/pictures/prereg_hashes.txt` holds the sha256 of this document, the settings, the list, the three code files, and everything the first study's stamp covers. Detection and analysis refuse to start if any of them has changed. No detector runs on these pictures before the rules are merged into the public repository.

## 1. Questions

- **Q1, the main question.** In the same picture, are two-wheelers beside a bus or truck missed more often than two-wheelers of the same size that are not beside one? It is answered for two detectors: the same network (YOLO11-X) trained on everyday photos (COCO) and on Indian traffic (UVH-26).
- **Q2.** Is it the bus or truck, or would any vehicle do?
- **Q3.** Does the detector trained on Indian traffic have the smaller gap, and does it find more of the two-wheelers beside a bus or truck?

The first study ([rules](v2_detection_preregistration.md), [result](v2_detection_result.md)) asked similar questions on videos and had too few of them. Pictures have enough. This test does not replace the one on our own clips ([rules](v2_detection_own_clips.md)), which stays as it is.

## 2. What we had seen when this was written

- **The first study.** In 3 videos, COCO's share of missed two-wheelers was 5 points higher near a bus or truck (interval −5 to +27), and UVH-26's was 14 points lower (−30 to +22).
- **Labels.** We read the label files of BMD-45 and UVH-26. The pictures, the size rule, the groups and the limits below were chosen from those labels and from invented detections (Section 6).
- **Twelve pictures** of BMD-45 were opened while planning. They are listed in the settings and take no part.
- **A rehearsal.** All four detectors ran on 30 other BMD-45 pictures, to check the programs. These pictures are also in UVH-26, so they could never be in the test. We looked at the number of boxes per class, at the label check of Section 4 (COCO found 95% of 59 vehicles), and at whether the graphics chip and the processor give the same boxes (they did in all 40 comparisons). We did not look at any share of two-wheelers found.
- **The papers** of BMD-45 and UVH-26 report overall scores. We found none for two-wheelers beside a bus or truck.

## 3. Pictures

The source is the validation part of [BMD-45](https://huggingface.co/datasets/iisc-aim/BMD-45) (Sharma et al., CVPR 2026 Findings, CC BY 4.0). Its pictures come from Bengaluru's traffic cameras, by day, in February 2025, at 1920×1080. The publishers blurred faces.

| Step | Pictures left |
|---|---|
| Labelled pictures | 10,194 |
| Not in UVH-26, neither in its training nor in its validation part | 7,787 |
| With a two-wheeler beside a bus or truck that is less than 90% hidden | 2,088 |
| Not the same scene as a UVH-26 picture | 1,952 |
| Not opened while planning | **1,948** |

- **New to the Indian detector.** UVH-26 holds the pictures labelled in the first week of a five-week campaign, and BMD-45 comes from the whole campaign. The UVH-26 paper says that its detectors were trained on UVH-26, and the record inside the weights file names the first-week set.
- **Still its home ground.** The first study left out UVH-26's own validation pictures, because its detector was chosen on them. The pictures here played no part in that, but they come from the same camera network. This matters for Q3, and every sentence on Q3 will say so. It matters less for Q1, where each detector is compared with itself.
- **The same picture.** The two datasets number their pictures from one common list. We checked this on the labels: of 5,405 pictures with a common number, 5,260 have matching boxes.
- **The same scene.** At least half of a picture's boxes (and it must have at least 3) lie on boxes of the other picture, with IoU 0.7 or more. This is usually one camera with the same parked vehicles. Pictures of the test that share a scene form one group. There are 1,923 groups.
- **Cameras.** The dataset does not say which camera took a picture, so two pictures from one camera can stay unnoticed. Section 6 allows for that.
- **Kept for a repeat.** The training part of BMD-45 has 27,358 pictures that are not in UVH-26. We leave them alone, so that the test can be repeated on them.

## 4. Detectors and matching

Everything is as in the first study ([Sections 5 to 7](v2_detection_preregistration.md)), with the same code:

- Pictures are scaled to 640 for the main result and to 1280 for the second one.
- A two-wheeler is found if a two-wheeler box with a score of at least 0.25 matches its label with IoU 0.5 or more.
- The labels include the rider. COCO boxes the rider apart, so its person boxes are joined to the two-wheeler they ride.
- "Beside" means within one box height of the two-wheeler. The first study calls this "near".
- The hidden share of a box is the part covered by boxes whose bottom edge is lower in the picture.

**Classes.** Two-wheeler: Two-wheeler, Bicycle. Bus or truck: Bus, Truck, Mini-bus. Other vehicle: the other eight.

**Two more networks** trained on COCO, YOLO26-X and RT-DETR-X, run at 640. They show whether a result belongs to one network only.

**Label check, before any two-wheeler result.** COCO must find at least half of the uncovered cars, buses and trucks that are at least 64 pixels tall. If it does not, labels and pictures do not belong together, and the analysis stops.

## 5. Who is compared with whom

- Every two-wheeler in a comparison is mostly visible: its hidden share is below 25%.
- **Partners.** Each two-wheeler beside a bus or truck is compared with its partners: the two-wheelers in the same picture that are not beside one, and whose height and width are both within a factor of 1.35 of its own. A two-wheeler without a partner takes no part.
- **Why the width counts.** Two-wheelers beside a bus are narrower for their height, so they are probably seen from the front or back more often. Without this rule, the viewing direction alone could make a gap.
- **The gap** is the share of partners found minus the share of these two-wheelers found. Each two-wheeler counts once, against the average of its partners. A positive gap means that those beside a bus or truck are missed more often.

| Comparison | What it is for | Two-wheelers | Pictures |
|---|---|---|---|
| **Main** | Q1 | 1,374 | 805 |
| In front of the bus or truck | The bus cannot be covering them, because their bottom edge is not above that of any bus or truck beside them | 975 | 588 |
| Not in front of it | The rest | 399 | 316 |
| Partners beside another vehicle | Q2 | 1,027 | 605 |
| Beside another vehicle, partners clear of any | What any other vehicle does | 466 | 290 |
| Hidden less than 5% | Is it small hidden parts? | 958 | 633 |
| Size within a factor of 1.25 | Is it size? | 983 | 629 |
| Size within a factor of 1.5 | The same, with more two-wheelers | 1,812 | 984 |
| Lenient matching | Is it box shape? A found box also counts if at least 70% of it lies inside the label and it is at least a third as tall | 1,374 | 805 |

## 6. Verdicts

**Intervals.** Whole groups of pictures are resampled 10,000 times, with seed 0. The main comparison uses 97.5% intervals, because there are two main results, one per detector. The others use 95%.

**Every verdict uses the interval made 1.5 times wider.** Pictures from one camera may be alike, and we cannot group them by camera. The factor of 1.5 allows for less than half as many independent pictures as we count.

| Verdict | When |
|---|---|
| Missed more often | The wider interval is above 0, and the gap is 10 points or more: one more in ten is missed |
| Missed slightly more often | The wider interval is above 0, and the gap is below 10 points |
| Missed less often | The wider interval is below 0 |
| No large difference | The wider interval includes 0 and stays within 10 points on both sides |
| Not clear | Anything else |

**Can each verdict come out?** We gave the real two-wheelers invented detections, 600 times per row, with 25%, 50% or 80% of the partners found:

| True gap | Missed more often, or slightly more often | No large difference | Not clear |
|---|---|---|---|
| 0 | 0% | 93–99% | 1–7% |
| 5 points | 20–40% | 20–36% | 25–60% |
| 10 points | 95–100% | 0% | 0–4% |
| 15 points | 100% | 0% | 0% |

So a gap of 10 points is found almost always, and a gap of about 5 points may stay unclear. These runs used 1,500 resamples each, and they did not make pictures from one camera alike.

**What we will say**

*Q1, for each detector, from the main comparison at 640. Every sentence names the detector and gives the gap in points with its interval.*
- **Missed more often, or slightly more often:** "This detector misses two-wheelers beside a bus or truck more often than two-wheelers of the same size in the same picture."
  - We add "even when the bus does not cover them" only if the comparison "in front" gives one of these two verdicts as well.
  - We say that hidden parts are the likely reason only if "not in front" gives one of them and "in front" gives "no large difference".
  - We say that the gap comes from box shape only if lenient matching gives "no large difference". For COCO this means that the two-wheeler was found without its rider, and for UVH-26 that its box was badly placed.
  - If "in front" or lenient matching is "not clear", we say that we cannot tell. Any other mix is reported without a reason.
- **No large difference:** "Being beside a bus or truck costs this detector less than 10 points." The idea behind this project then has no support here for two-wheelers that are mostly visible, and we say so.
- **Missed less often:** we report the opposite of what we expected.
- **Not clear:** we say that these pictures cannot tell.
- Different verdicts for the two detectors are no evidence that the detectors differ. Only Q3 tests that.

*Q2, for each detector, only from the comparison with partners beside another vehicle:*
- **Missed more often, or slightly more often:** beside a bus or truck is worse than beside another vehicle.
- **No large difference:** a bus or truck is within 10 points of another vehicle.
- **Missed less often:** beside another vehicle is worse than beside a bus or truck.
- **Not clear:** these pictures cannot tell whether the kind of vehicle matters.
- That one comparison gives a gap and another does not is no evidence.

*Q3:*
- "The Indian detector finds more of them" looks at all 4,167 mostly visible two-wheelers beside a bus or truck, with or without a partner. We say it if the wider interval of UVH-26 minus COCO is above 0.
- We call this an advantage only if UVH-26's precision (the share of its two-wheeler boxes that are right) is not more than 5 points below COCO's, as in the first study. Otherwise we say that it finds more, but with clearly more wrong boxes, so it is no win.
- "The gap is smaller for the Indian detector" needs two things: a smaller gap in points, and a larger share found relative to the partners. A detector that finds little cannot have a large gap in points, so points alone would mislead.
- Every sentence on Q3 says that UVH-26 is on home ground. It was trained on pictures from the same camera network, from the same month, labelled in the same way. This is its best case, so the deciding test for the two detectors is still the one on our own clips.

The headline is the main comparison at 640. Everything else is reported in full, whatever it shows.

## 7. What this test cannot show

- **Tracking.** Single pictures have no identities. Whether a two-wheeler keeps its identity behind a bus still needs our own clips.
- **Other places and times.** This is one city, by day.
- **Two-wheelers missing from the labels.** A detector trained on Indian pictures drew the first boxes, and volunteers corrected them. A two-wheeler that both missed is not in the labels. If that happens more often beside a bus, the true gap is larger than ours. It also flatters UVH-26 in Q3, because what one Indian detector misses, another may miss too.
- **Real visibility.** The labels do not say what is hidden. We work it out from the boxes.
- **Crowding among two-wheelers.** About as many have another two-wheeler within one box height beside a bus or truck (72%) as elsewhere (71%). Too few stand alone for a comparison of their own.

## 8. Changes

The analysis runs once, and the program refuses a second run. Any departure from these rules will be listed with its reason next to the result, in `docs/v2_pictures_result.md`.
