# Picture test: the result

**Are mostly visible two-wheelers beside a bus or truck missed more often than others of the same size? In these pictures, no.**

Status: 23 December 2026. The rules ([v2_pictures_preregistration.md](v2_pictures_preregistration.md)) were merged into the public repository before we ran any detector on any picture of this test. The planned analysis ran once. There was no departure from the rules.

## In short

We compared 1,374 two-wheelers beside a bus or truck with others of the same size in the same picture. The pictures come from Bengaluru's traffic cameras. All of these two-wheelers are mostly visible: less than a quarter of the box is covered.

- **Beside:** the gap between the two boxes is at most the two-wheeler's own height.
- **Same size:** height and width are both within a factor of 1.35. We call these two-wheelers its partners.
- **Found:** a two-wheeler box with a score of at least 0.25 overlaps the label with an IoU of 0.5 or more.

| Detector | Trained on | Found beside a bus or truck | Partners found | Gap in points | Verdict |
|---|---|---|---|---|---|
| YOLO11-X | everyday photos (COCO) | 48% | 46% | −2.5 [−6.3, +1.2] | No large difference |
| YOLO11-X | Indian traffic (UVH-26) | 90% | 84% | −5.9 [−8.9, −3.0] | Missed less often |
| YOLO26-X | everyday photos (COCO) | 56% | 54% | −1.7 [−5.1, +1.6] | No large difference |
| RT-DETR-X | everyday photos (COCO) | 70% | 69% | −1.4 [−5.0, +2.1] | No large difference |

The gap is the share of partners found minus the share of those beside a bus or truck. A positive gap would mean that a bus or truck makes them harder to find. None of the four is positive.

![The gap in every comparison, for both detectors](../runs/v2/pictures/fig_gaps.png)

*Each row is one comparison. Left of 0, those beside a bus or truck were found more often than their partners. Thick line: the interval. Thin line: the interval made 1.5 times wider, which decides the verdict.*

## The answers, by the rules

**Q1. Does a bus or truck beside a two-wheeler make it harder to find?**
- **COCO detector:** being beside a bus or truck costs it less than 10 points. The gap is −2.5 points [−6.3, +1.2], and the wider interval is [−8.2, +3.1]. So the idea behind this project has no support here for two-wheelers that are mostly visible.
- **UVH-26 detector:** it misses them less often than their partners, by 5.9 points. The gap is −5.9 [−8.9, −3.0]. That is the opposite of what we expected.
- These two verdicts differ, but that is no evidence that the detectors differ. Q3 tests that, and it is not clear.
- Two other networks trained on COCO agree with the first: no large difference.
- With pictures scaled to 1280 instead of 640, both verdicts stay the same.

**Q2. Is a bus or truck worse than another vehicle?** No. For both detectors, a bus or truck is within 10 points of another vehicle.

**Q3. Does training on Indian traffic help?** UVH-26 was trained on pictures from the same camera network, from the same month, labelled in the same way. So this is its best case.
- **It finds many more.** Of all 4,167 mostly visible two-wheelers beside a bus or truck, UVH-26 found 88% and COCO 49%. The difference is +38.6 points [+36.9, +40.4].
- **It is no win by our rule,** because it comes with clearly more wrong boxes. 66% of UVH-26's two-wheeler boxes were right, against 77% of COCO's. The rule allows 5 points less, and it is 11.
- **Is its gap smaller?** Not clear. UVH-26's gap minus COCO's is −3.5 points [−7.2, +0.2].
- **Why the two differ, we cannot say for certain.** They share the network and the picture size. Their class lists differ, and their training recipes may differ too, so it need not be the training pictures alone.

The deciding test for the two detectors is still the one on our own clips.

## Every comparison, pictures scaled to 640

| Comparison | Two-wheelers | COCO: gap in points | COCO: verdict | UVH-26: gap in points | UVH-26: verdict |
|---|---|---|---|---|---|
| **Main** | 1,374 | −2.5 [−6.3, +1.2] | No large difference | −5.9 [−8.9, −3.0] | Missed less often |
| In front of the bus or truck | 975 | −2.8 [−6.9, +1.3] | No large difference | −6.1 [−9.0, −3.5] | Missed less often |
| Not in front of it | 399 | −1.7 [−6.6, +3.3] | No large difference | −5.4 [−10.7, −0.0] | Not clear |
| Partners beside another vehicle | 1,027 | −1.6 [−5.5, +2.3] | No large difference | −3.4 [−6.4, −0.5] | No large difference |
| Beside another vehicle, partners clear of any | 466 | −0.5 [−6.9, +6.0] | Not clear | −11.0 [−16.1, −6.3] | Missed less often |
| Hidden less than 5% | 958 | −0.8 [−4.7, +3.0] | No large difference | −5.6 [−8.5, −2.8] | Missed less often |
| Size within a factor of 1.25 | 983 | −1.0 [−4.9, +2.8] | No large difference | −6.2 [−9.0, −3.3] | Missed less often |
| Size within a factor of 1.5 | 1,812 | −2.5 [−5.5, +0.3] | No large difference | −5.0 [−7.3, −2.8] | Missed less often |
| Lenient matching | 1,374 | −1.9 [−4.8, +1.1] | No large difference | −5.8 [−8.3, −3.3] | Missed less often |

The tables for 1280, all shares and all differences are in [`report_tables.md`](../runs/v2/pictures/report_tables.md).

## What we looked at afterwards

**None of this was planned.** We had seen the result, so these are leads for a next test and prove nothing. The numbers are in `runs/v2/pictures/exploratory.json`, made by `tools/picstudy_explore.py`.

**Could something hide the effect of the bus?**
- **Parked two-wheelers.** Those away from a bus may be parked more often, and harder to find. A person was found on 79% of those beside a bus or truck, on 75% of those beside another vehicle, and on 61% of the rest. With ridden ones only (891), the gap is −3.5 points for COCO and −3.9 for UVH-26. Both verdicts stay the same. UVH-26's gap shrinks, so parking may explain part of it.
- **A loose meaning of "beside".** We measure it in the picture, and the bus can be further away on the road. With only the 366 two-wheelers that touch the bus or truck in the picture, the gap is +0.4 points for COCO and −6.7 for UVH-26. COCO's verdict stays the same, and UVH-26's becomes "not clear". We also split the others by distance into three groups. No group came out as "missed more often", for either detector.

**What does make a two-wheeler hard to find?**
- **Being partly covered.** We compared 1,751 partly hidden two-wheelers (25% to 90% covered) with mostly visible ones of the same size in the same picture. COCO found 28% against 47%, a gap of +19.2 points [+16.5, +21.9]. UVH-26 found 73% against 87%, a gap of +13.5 [+11.1, +15.9]. Part of this may be box shape, because a detector may draw only the visible part.
- **Being small.** COCO found 2% of the mostly visible two-wheelers below 48 pixels in height and 77% of those from 192 pixels. For UVH-26 it is 56% and 97%.

**Why does UVH-26 have so many wrong boxes?**
- Most of them are one fault. It draws a giant box around a small two-wheeler, often on top of a correct small box. 3,704 of its 15,727 two-wheeler boxes hold a much smaller one. COCO has 3.
- It is not our software. The version its authors used (Ultralytics 8.3.212) gives exactly the same boxes on 120 pictures.
- Without these giant boxes, 86% of UVH-26's boxes would be right, against 77% for COCO, and it would still find 88%. We made this filter after seeing the data. It must be tested on new pictures before anyone may call it a win.
- With COCO's threshold lowered until both are right equally often (66%), COCO finds 56% and UVH-26 88%.

## What this changes

- **The question moves from beside the bus to behind it.** In these pictures, two-wheelers next to a bus were found at least as often as the others. Being covered seems to cost a lot. Our own clips will label who was hidden, by what, and for how long.
- **A second picture test is possible.** We have kept 27,358 labelled pictures of the same dataset untouched. The two leads above, partly covered two-wheelers and UVH-26 without its giant boxes, could be tested on them, with rules fixed first.

## What this test cannot show

[Section 7 of the rules](v2_pictures_preregistration.md) lists the limits: no tracking, one city by day, two-wheelers that may be missing from the labels, and hidden parts that we work out from the boxes. Two more:

- **"Beside" is measured in the picture,** not on the road. The bus can be further away than it looks.
- **Only some have a partner.** 4,167 mostly visible two-wheelers are beside a bus or truck, and 1,374 of them have a partner of their size in the same picture. Q1 is about those.

## What ran

- **Order.** The rules were merged at 18:58 (Indian time) on 23 December 2026, as [pull request 6](https://github.com/supremeinferno/UCS532_P23_WhereIdentityBreaks/pull/6). The detectors ran from 19:46 to 20:28, and the analysis followed at 20:29.
- **Pictures.** All 1,948 matched the sha256 in the list.
- **Label check.** COCO found 90.5% of 3,934 tall, uncovered cars, buses and trucks. The rules ask for half.
- **Software.** Ultralytics 8.4.254 and PyTorch 2.16.0, on the graphics chip of an Apple M4.
- **Saved boxes.** Every box of every detector is in `runs/v2/pictures/dets/`. Their fingerprints were taken before the analysis.
- **One analysis.** The planned analysis ran once, at 20:29. Later we repeated the same command on the same saved boxes, in a separate folder, only to test the steps on the front page. It gave exactly the same file.
- **Pictures we opened.** After the analysis we opened 26 of the test pictures, to look for errors. `tools/picstudy_example.py` draws the comparison on any of them; the pictures themselves are not in this repository.
