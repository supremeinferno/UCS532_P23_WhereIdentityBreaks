# Hidden Behind the Bus

**An occlusion-labelled tracking benchmark for Indian junctions, and a pre-registered study of detection near large vehicles**

**Pranav Garg** · UCS532 Computer Vision, topic P23 (Multi-Object Tracking in Dense Traffic) · Thapar Institute of Engineering and Technology

On Indian roads, two-wheelers, cycles and pedestrians keep disappearing behind buses and trucks. When a tracker loses someone there, they come out with a new identity, and every count or path built on it is wrong. This project asks why that happens, and builds the data to measure it.

```mermaid
flowchart LR
  A["Film a busy junction"] --> B["Label boxes and identities"]
  B --> C["List every occlusion: who was hidden, and by what"]
  C --> D["Detection test: is the two-wheeler found?"]
  C --> E["Tracking test: does it keep its identity?"]
```

**Where it stands (23 December 2026).** The first clear result is in, from 1,948 public pictures of Bengaluru's traffic cameras: a bus or truck beside a mostly visible two-wheeler does not make it harder to find. Tracking, and the deciding comparison of the two detectors, need our own junction clips. Those wait for ethics approval and permission to film.

## The main result so far: beside a bus is not the problem

We expected detectors to miss two-wheelers beside a bus or truck more often. So we compared 1,374 of them, all mostly visible, with others of the same size in the same picture. The rules were public before we ran any detector on any picture of this test.

| Detector | Trained on | Found beside a bus or truck | Others of the same size found | Gap in points |
|---|---|---|---|---|
| YOLO11-X | everyday photos (COCO) | 48% | 46% | −2.5 [−6.3, +1.2] |
| YOLO11-X | Indian traffic (UVH-26) | 90% | 84% | −5.9 [−8.9, −3.0] |
| YOLO26-X | everyday photos (COCO) | 56% | 54% | −1.7 [−5.1, +1.6] |
| RT-DETR-X | everyday photos (COCO) | 70% | 69% | −1.4 [−5.0, +2.1] |

None of the four missed those beside a bus or truck more often: that would be a gap above zero. In the words of our rules, being beside a bus or truck costs each of the three detectors trained on everyday photos less than 10 points. The one trained on Indian traffic missed them less often than the others, by 5.9 points. ([result](docs/v2_pictures_result.md), [rules](docs/v2_pictures_preregistration.md))

![The gap in every comparison, for both detectors](runs/v2/pictures/fig_gaps.png)

*Each row is one comparison. Left of 0: those beside a bus or truck were found more often than the others. Right of 0: they were missed more often. Thick line: the interval. Thin line: the wider interval that decides the verdict.*

Two more things came out of this test:

- **The Indian detector finds far more, but it is no win.** Of all 4,167 mostly visible two-wheelers beside a bus or truck, it found 88%, and the same network trained on everyday photos 49%. But only 66% of its two-wheeler boxes were right, against 77%. It was also trained on pictures from the same camera network, so this is its best case.
- **Being covered seems to matter much more.** Partly covered two-wheelers were missed more often than visible ones of the same size. The everyday detector found 28% against 47%, and the Indian one 73% against 87%. We looked at this after the result, so it is a lead for the next test and proves nothing.

So the question moves from *beside* the bus to *behind* it. That is what our own clips will label.

## What the public videos showed

Three earlier findings come from FastTracker-MOT (2025), 12 public traffic-camera videos.

1. **Most of these road users are lost before they are hidden.** A pedestrian, cycle or two-wheeler passed behind a bus or truck 64 times. In 37 of those, the tracker had no track of it beforehand, and in 31 of the 37 that was because the detector had missed it or was unsure of it. This finding is exploratory. ([details](docs/v2_ridealong_result.md))
2. **Carrying a hidden track along with the bus does not help.** The basic idea goes back to Huang and Essa (CVPR 2005); we built our own version of it. In a test whose rules were fixed in advance, it kept 9 of 27 identities and the plain tracker kept 16. We dropped it and report it as a negative result. ([details](docs/v2_ridealong_result.md))
3. **Does a detector trained on Indian traffic find more two-wheelers near buses and trucks?** <!-- one-line result -->In a first look at the 3 videos that have enough of them (10 two-wheelers), the detector trained on Indian traffic (UVH-26) found 31.6% of the boxes near a bus or truck, and the same detector trained on everyday photos (COCO) found 11.1%. UVH-26 was higher in 3 of the 3 videos, and COCO in 0. Precision was 23.5% for UVH-26 and 35.0% for COCO. So few videos cannot settle the question.<!-- end --> By the rule fixed in advance, this counts as "no clear difference". The Indian detector's lower precision alone would have ruled out a win, even with more videos. ([details](docs/v2_detection_result.md))

![Recall of both detectors in every video, in four groups of two-wheelers](runs/v2/detstudy/fig_recall_by_video.png)

*Each line is one video, from the detector trained on everyday photos (COCO) to the one trained on Indian traffic (UVH-26). Blue lines rise: UVH-26 found more. The two panels on the left, near a bus or truck, are the ones the question is about.*

The public videos cannot settle the third question: only 3 of the 12 have enough two-wheelers near a bus or truck. The closest Indian video dataset, TrafficMOT (ACM MM 2024), has released 27 fully labelled clips of 30 frames, without occlusion labels. So we need our own clips.

## Find your way around

| Folder | What is inside |
|---|---|
| [`docs/`](docs) | The results, the paper draft, the rules fixed before each test, and the annotation guide |
| [`tools/`](tools) | Every command, with its tests |
| [`p23/`](p23) | The project's own code |
| [`runs/`](runs) | Saved results, so that every number can be checked |
| [`configs/`](configs) | All settings: `default.yaml`, and `pictures.yaml` with its list of pictures for the picture test |
| [`results/`](results) | Version 1's detections on the public videos, which two tools still read |

Every other folder opens with a short guide to its files. **With only five minutes,** read the [result of the picture test](docs/v2_pictures_result.md), then the [paper draft](docs/v2_paper_draft.md).

## Run it

You need Python 3.12 and git. Tested on macOS.

**1. Install**

```bash
git clone https://github.com/supremeinferno/UCS532_P23_WhereIdentityBreaks.git
cd UCS532_P23_WhereIdentityBreaks
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**2. Check that everything works** (about a minute; no videos and no GPU needed)

```bash
python run_tests.py
```

**3. Remake the result tables and the figures** from the saved results

```bash
python tools/picstudy_report.py           # the picture test
python tools/detstudy_report.py           # the public videos
python tools/detstudy_figure.py
```

**4. Repeat the analysis of the picture test** (14 MB of labels to download; no pictures and no GPU needed, because the detectors' boxes are saved here)

```bash
mkdir -p runs/my_check
cp -R runs/v2/pictures/dets runs/v2/pictures/prereg_hashes.txt runs/my_check/
python tools/picstudy_run.py analyse --out runs/my_check      # about a minute
diff runs/my_check/results.json runs/v2/pictures/results.json # prints nothing: the same numbers
```

**5. Repeat the analysis on the public videos** (15 GB to download; no GPU needed, because the detectors' boxes are saved here)

```bash
python tools/get_data.py                  # download and check everything
python tools/detstudy_run.py prepare      # unpack the videos
python tools/detstudy_run.py analyse      # about 8 minutes
```

To run the detectors on the videos again as well, delete `runs/v2/detstudy/dets` and run the `timing` and `detect` stages first (about 3 hours on an Apple M4). Every tool states its commands at the top of its file.

## How the results are protected

- **Rules first.** The question, the data and the decision rule are written down and hash-stamped before a test runs. For the picture test and the detection study, merge commits signed by GitHub show this order, and the code refuses to run if a rule has changed. For the bus idea (finding 2), the rules and the result were first committed together, so only our own time stamps show it.
- **What we had seen before.** On the public videos the detection study was not blind. Version 1 had already run an older detector on them, and what it missed there led to the question. Our own clips will be the clean test: none has been filmed yet, so no detector has seen one ([details](docs/v2_detection_deviations.md)). For the picture test, Section 2 of its [rules](docs/v2_pictures_preregistration.md) lists what we had seen.
- **Labels.** Every result is marked as pre-registered or exploratory (looked at afterwards).
- **Controls.** A perfect tracker must score 100, and one swapped identity must show up as exactly two switches in each video.
- **Newer trackers.** They run from one library. For the two trackers that we also run from official code, OC-SORT and ByteTrack, the library agrees with it within 0.2 points on seven videos with perfect boxes. The other four were not compared ([details](docs/v2_boxmot_pin.md)).

## What changed since version 1

| Version 1 | This version |
|---|---|
| Compared three known trackers on public videos | Asks one question, and fixes the test before running it |
| The planned Indian clip was not recorded | Indian junction clips are the core, with checked identities and a label for who hid whom |
| Six code errors, found when Claude reviewed the code | Five are fixed, and scores moved by about 1 point. The sixth was in an experiment this version does not use |
| One of the six: error bars treated every track as independent | Whole videos are resampled, which makes the bars 1.5 to 1.8 times wider |
| SORT (2016), ByteTrack (2022) and OC-SORT (2023) | Five trackers published from 2023 to 2025, at one pinned software version |

Version 1, with its report, slides, authors and credits, is kept under the tag [`v1`](https://github.com/supremeinferno/UCS532_P23_WhereIdentityBreaks/tree/v1). Its numbers are from before the fixes.

## What is left

1. **Ethics approval** (or a written exemption) and **permission for the filming spots**. Drafts are in [docs/ethics](docs/ethics).
2. **A pilot clip.** It tells us how much video the tracking test needs.
3. **Filming and annotation.** A second person annotates about 10% again, so that we can report agreement.
4. **The deciding detection test** on our clips, then the tracker comparison. The code for both is written and tested.
5. **The paper.** The target is ICVGIP 2027.

One more step is possible without filming: a second picture test on the 27,358 labelled pictures we have kept untouched. It would test the two leads of the first one, with rules fixed before.

## AI use

Claude (Anthropic), an AI assistant, wrote most of version 1's code, all of this version's code and the documents in `docs/`. It also searched the literature with AI research agents. The author approved the project's direction and the one departure from the detection study's rules ([deviations](docs/v2_detection_deviations.md)). All annotation will be done or corrected by people.

## Licence and credits

Our code is under the MIT licence ([LICENSE](LICENSE)). Reused code, data and weights keep their own licences. They are downloaded, not copied here:

| What | Source | Licence |
|---|---|---|
| SORT (Bewley et al., 2016) | [abewley/sort](https://github.com/abewley/sort) | GPL-3.0 |
| ByteTrack (Zhang et al., 2022) | [ifzhang/ByteTrack](https://github.com/ifzhang/ByteTrack) | MIT |
| OC-SORT (Cao et al., 2023) | [noahcao/OC_SORT](https://github.com/noahcao/OC_SORT) | MIT |
| TrackEval | [JonathonLuiten/TrackEval](https://github.com/JonathonLuiten/TrackEval) | MIT |
| BoxMOT, the newer trackers | [PyPI, version 26.0.0](https://pypi.org/project/boxmot/26.0.0/) | AGPL-3.0 |
| YOLO11, YOLO26, RT-DETR | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | AGPL-3.0 |
| FastTracker-MOT videos | [Hamidreza-Hashemp/FastTracker-Benchmark](https://huggingface.co/datasets/Hamidreza-Hashemp/FastTracker-Benchmark) | bigscience-openrail-m |
| UVH-26 detector | [iisc-aim/UVH-26](https://huggingface.co/iisc-aim/UVH-26) | Apache-2.0 on its page; the file itself carries an AGPL-3.0 mark |
| BMD-45 and UVH-26 pictures and labels (Sharma et al., 2026 and 2025) | [iisc-aim/BMD-45](https://huggingface.co/datasets/iisc-aim/BMD-45), [iisc-aim/UVH-26](https://huggingface.co/datasets/iisc-aim/UVH-26) | CC BY 4.0. The list of pictures and the tables of two-wheelers in this repository are made from the BMD-45 labels |
| CVAT, the labelling program | [cvat.ai](https://www.cvat.ai) | MIT |
