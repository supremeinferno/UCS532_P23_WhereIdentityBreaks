# Hidden Behind the Bus

**A tracker add-on that gives hidden road users their identity back, and the tests that led to it**

**Pranav Garg** · UCS532 Computer Vision, topic P23 (Multi-Object Tracking in Dense Traffic) · Thapar Institute of Engineering and Technology

On Indian roads, two-wheelers, cycles and pedestrians keep disappearing behind buses and trucks. When a tracker loses someone there, they come out with a new identity, and every count or path built on it is wrong. This project builds a small add-on for trackers that gives them the old identity back.

```mermaid
flowchart LR
  A["Video"] --> B["Detector: a box for every road user"]
  B --> C["Any tracker: an identity for every box"]
  C -->|"someone disappears"| D["Waiting list: remember place, speed, size and look"]
  C -->|"someone new appears"| E["Re-match: is it one of those who wait?"]
  D --> E
  E --> F["Yes: the old identity. No: a new one"]
```

The waiting list and the re-match are ours. The detector and the tracker are public work of others.

**Where it stands (23 December 2026).** The add-on works on 12 public traffic videos, on top of five of six recent trackers. We knew these videos before, so this is a development result. The proof needs new videos, best our own clips of Indian junctions, and those wait for ethics approval and permission to film.

## The main result: road users get their identity back

| Tracker, all on the same boxes | Kept behind a bus or truck, of 64 | Kept in other occlusions, of 929 | IDF1 | HOTA | Identity switches |
|---|---|---|---|---|---|
| StrongSORT (IEEE TMM 2023) | 19 | 338 | 47.0 | 42.6 | 1,275 |
| + our waiting list | 25 | 357 | 48.3 | 43.2 | 1,064 |
| BoostTrack++ (arXiv 2024) | 14 | 366 | 54.6 | 47.1 | 455 |
| + our waiting list | 26 | 411 | 57.8 | 49.2 | 310 |
| Deep OC-SORT (ICIP 2023) | 19 | 372 | 52.7 | 46.0 | 536 |
| + our waiting list | 30 | 391 | 54.2 | 47.0 | 392 |
| FastTracker (arXiv 2025) | 29 | 388 | 61.2 | 52.2 | 1,259 |
| + our waiting list | 34 | 425 | 62.5 | 52.8 | 1,084 |
| OC-SORT (CVPR 2023) | 29 | 473 | 62.9 | 53.2 | 958 |
| + our waiting list | 34 | 497 | 63.9 | 53.9 | 876 |
| Hybrid-SORT (AAAI 2024) | 30 | 493 | 57.5 | 50.2 | 1,338 |
| + our waiting list | 30 | 493 | 57.7 | 50.2 | 1,326 |
| **Ours** | 35 | 506 | 63.8 | 54.0 | 1,180 |

*Kept* means that the last identity in the 3 seconds before hiding is the first one in the 3 seconds after. By our older and stricter measure, 5 frames on each side, ours kept 23 and OC-SORT 19.

On top of the six trackers, the list saved 39 identities behind a bus or truck and lost none that the tracker alone had kept. These are the same 64 cases seen through six trackers, 0 to 12 for each. Our own tracker is OC-SORT with the list, and it shows a known road user again at once. ([result, and what it does not show](docs/v2_tracker_result.md), [code](p23/waiting.py))

![Identities kept by six trackers, alone and with the waiting list](runs/v2/waiting/fig_kept.png)

*Each row is one tracker. Grey: alone. Blue: with our waiting list. The numbers are identities kept.*

Four limits matter most:

- **64 cases are few.** Ours kept 6 more than OC-SORT and lost none. Against FastTracker it kept 9 more and lost 3, which could still be chance.
- **39 of the 64 hardly moved,** because they were waiting or parked. Among them are 23 of the 26 two-wheelers, so the test says little about two-wheelers that ride.
- **The scores for tracking as a whole move little:** the list adds 0 to 2 points of HOTA. Ours also has more identity switches than OC-SORT alone (1,180 against 958), because it shows a road user again at once.
- **Hybrid-SORT keeps almost as many identities.** Ours is ahead of it in HOTA and IDF1.

## Second result: beside a bus is not the problem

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

So the question moves from *beside* the bus to *behind* it. That is where the add-on works, and what our own clips will label.

## What the public videos showed

Three earlier findings come from the same 12 public videos, FastTracker-MOT (2025).

1. **Most of these road users are lost before they are hidden.** A pedestrian, cycle or two-wheeler passed behind a bus or truck 64 times. In 37 of those, the tracker had no track of it in the 5 frames before, and in 31 of the 37 that was because the detector had missed it or was unsure of it. This finding is exploratory. ([details](docs/v2_ridealong_result.md))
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

Every other folder opens with a short guide to its files. **With only five minutes,** read the [result of the tracker](docs/v2_tracker_result.md), then the [result of the picture test](docs/v2_pictures_result.md).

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
python tools/waiting_figure.py            # the tracker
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
python tools/waiting_test.py --out runs/my_check_tracker      # the tracker test, about 10 minutes
```

To run the detectors on the videos again as well, delete `runs/v2/detstudy/dets` and run the `timing` and `detect` stages first (about 3 hours on an Apple M4). Every tool states its commands at the top of its file.

## How the results are protected

- **Rules first, except for the tracker.** The tracker test had no rules fixed beforehand, so it is exploratory. For the other tests, the question, the data and the decision rule were written down and hash-stamped before the test ran. For the picture test and the detection study, merge commits signed by GitHub show this order, and the code refuses to run if a rule has changed. For the bus idea (finding 2), the rules and the result were first committed together, so only our own time stamps show it.
- **What we had seen before.** On the public videos the detection study was not blind. Version 1 had already run an older detector on them, and what it missed there led to the question. Our own clips will be the clean test: none has been filmed yet, so no detector has seen one ([details](docs/v2_detection_deviations.md)). For the picture test, Section 2 of its [rules](docs/v2_pictures_preregistration.md) lists what we had seen.
- **Labels.** Every result is marked as pre-registered or exploratory (looked at afterwards).
- **Controls.** A perfect tracker must score 100, and one swapped identity must show up as exactly two switches in each video.
- **Newer trackers.** They run from one library. For the two trackers that we also run from official code, OC-SORT and ByteTrack, the library agrees with it within 0.2 points on seven videos with perfect boxes. The other four were not compared ([details](docs/v2_boxmot_pin.md)).

## What changed since version 1

| Version 1 | This version |
|---|---|
| Compared three known trackers on public videos | Adds a part of its own that improves five of six recent trackers on them |
| Decided how to test while testing | The detection and picture tests were fixed in writing first |
| The planned Indian clip was not recorded | Indian junction clips are the core, with checked identities and a label for who hid whom |
| Six code errors, found when Claude reviewed the code | Five are fixed, and scores moved by about 1 point. The sixth was in an experiment this version does not use |
| One of the six: error bars treated every track as independent | Whole videos are resampled, which makes the bars 1.5 to 1.8 times wider |
| SORT (2016), ByteTrack (2022) and OC-SORT (2023) | Six trackers published from 2023 to 2025, at pinned versions |

Version 1, with its report, slides, authors and credits, is kept under the tag [`v1`](https://github.com/supremeinferno/UCS532_P23_WhereIdentityBreaks/tree/v1). Its numbers are from before the fixes.

## What is left

1. **Ethics approval** (or a written exemption) and **permission for the filming spots**. Drafts are in [docs/ethics](docs/ethics).
2. **A pilot clip.** It tells us how much video the tracking test needs.
3. **Filming and annotation.** A second person annotates about 10% again, so that we can report agreement.
4. **The deciding test of the tracker** on our clips, with everything about it fixed before, and the detection test. The code is written and tested.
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
| FastTracker (Hashempoor et al., 2025) | [Hamidreza-Hashempoor/FastTracker](https://github.com/Hamidreza-Hashempoor/FastTracker) | MIT |
| TrackEval | [JonathonLuiten/TrackEval](https://github.com/JonathonLuiten/TrackEval) | MIT |
| BoxMOT, the newer trackers | [PyPI, version 26.0.0](https://pypi.org/project/boxmot/26.0.0/) | AGPL-3.0 |
| YOLO11, YOLO26, RT-DETR | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | AGPL-3.0 |
| FastTracker-MOT videos | [Hamidreza-Hashemp/FastTracker-Benchmark](https://huggingface.co/datasets/Hamidreza-Hashemp/FastTracker-Benchmark) | bigscience-openrail-m |
| UVH-26 detector | [iisc-aim/UVH-26](https://huggingface.co/iisc-aim/UVH-26) | Apache-2.0 on its page; the file itself carries an AGPL-3.0 mark |
| BMD-45 and UVH-26 pictures and labels (Sharma et al., 2026 and 2025) | [iisc-aim/BMD-45](https://huggingface.co/datasets/iisc-aim/BMD-45), [iisc-aim/UVH-26](https://huggingface.co/datasets/iisc-aim/UVH-26) | CC BY 4.0. The list of pictures and the tables of two-wheelers in this repository are made from the BMD-45 labels |
| CVAT, the labelling program | [cvat.ai](https://www.cvat.ai) | MIT |
