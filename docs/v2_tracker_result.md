# Result: a road user who comes back gets the old identity

Date: 23 December 2026. Exploratory: these public videos were known to us before (see "What this does not show").

**In short.** We built a small add-on for trackers, a *waiting list*. When a road user disappears, their identity waits. When someone new appears, the list decides whether it is the same road user, from place, size, time and look. On 12 public traffic videos it helped five of six recent trackers and changed almost nothing for the sixth. Our own tracker is OC-SORT with this list. Behind a bus or truck it kept 35 of 64 identities. OC-SORT alone kept 29, and ours lost none of those.

## How it works

1. **Wait.** An identity that is no longer seen waits for up to 10 seconds, with its last place, speed, size and look.
2. **Compare.** A new track is compared with everyone who waits. A small rule (logistic regression on eight numbers) gives the chance that both are the same road user.
3. **Give back.** Above 50%, the new track takes the old identity. Otherwise it gets a new one.

It works frame by frame and never looks ahead. The look comes from an early layer of a YOLO11-X detector and from colours, and it is needed only when somebody vanishes or appears. In 600 frames of one video that was 466 of 21,886 boxes (2%), and the list added about 11 ms per frame on an Apple M4.

Our own tracker is the public OC-SORT code, with its option for low-score boxes on, plus this list and one more change: it shows a known road user again at once, not after three frames.

## The result

A road user was hidden 993 times: 64 times it was a pedestrian or two-wheeler behind a bus or truck, and 929 times something else, mostly pedestrians behind pedestrians, and cars behind other vehicles. *Kept* means that the last identity in the 3 seconds before hiding is the first one in the 3 seconds after.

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

![Identities kept by six trackers, alone and with the waiting list](../runs/v2/waiting/fig_kept.png)

- **On top of the six trackers,** the list saved 39 identities behind a bus or truck and lost none that the tracker alone had kept (0 to 12 per tracker). In the other occlusions it saved 158 and lost 14. These are the same occlusions seen through six trackers, so they are not independent cases.
- **Right or wrong?** In our tracker the list gave back 67 identities that we can check: 51 to the right road user and 16 to a wrong one.
- **Against OC-SORT alone,** ours kept 9.4 points more behind a bus or truck (interval over the videos: 1.4 to 20.3) and 3.6 points more in the other occlusions (1.8 to 5.0).
- **The scores for tracking as a whole move little.** The list adds 0.0 to 2.1 points of HOTA. OC-SORT with a lower score limit reaches the same HOTA and IDF1 as ours (54.0 and 63.9), but keeps fewer identities (29 and 468). So the list helps with who keeps an identity, not with everything else.
- **Ours has more identity switches than OC-SORT alone,** 1,180 against 958, because showing a road user again at once costs switches. The list itself removes some: OC-SORT with the list has 876. BoostTrack++ and Deep OC-SORT have the fewest, but their MOTA is also lower (42 and 39, ours 50).

What each part brings:

| Step | Kept behind a bus or truck | Kept in other occlusions | IDF1 | HOTA |
|---|---|---|---|---|
| OC-SORT | 27 | 370 | 53.4 | 46.5 |
| + its own option for low-score boxes | 29 | 473 | 62.9 | 53.2 |
| + known road users shown again at once | 29 | 481 | 63.2 | 53.5 |
| + waiting list, by place, size and time | 30 | 487 | 63.4 | 53.6 |
| + look = **ours** | 35 | 506 | 63.8 | 54.0 |

Behind a bus or truck, ours against each tracker alone:

| Tracker | Kept only by ours | Kept only by the other | The other, by our older and stricter measure (ours: 23) |
|---|---|---|---|
| StrongSORT | 18 | 2 | 14 |
| BoostTrack++ | 21 | 0 | 11 |
| Deep OC-SORT | 17 | 1 | 13 |
| FastTracker | 9 | 3 | 17 |
| OC-SORT | 6 | 0 | 19 |
| Hybrid-SORT | 13 | 8 | 19 |

The stricter measure asks for the same identity within 5 frames on each side.

## How the test was done

- **Same boxes for all:** YOLOv8m, saved in this repository.
- **Fair learning:** the rule used on a video was learned from the other 11 videos, and never from one of the 64.
- **Settings:** for every tracker, ours included, we took the setting that kept most of the 929 other occlusions. OC-SORT had 12 to choose from (score limit, memory, and its own option for low-score boxes), FastTracker 6, and the four others 2 memory lengths, with the score limit as shipped. The newer trackers otherwise ran with the settings of [this note](v2_boxmot_pin.md). FastTracker ran without its road areas, because the shipped ones belong to another camera.
- **The 64 and our choices:** we saw how trackers without a re-match did on the 64 while we built ours, but every choice followed the other occlusions. The re-match was fixed before it was scored on the 64 and did not change afterwards. After a review we gave OC-SORT its low-score option, which made it stronger, and ran everything again.

## What this does not show

1. **It is a development result.** We had studied these 12 videos for days, and we chose the features on them (without the 64). It needs new videos, best our own Indian clips.
2. **64 is a small number.** Against FastTracker, ours kept 9 that it lost, and lost 3 that it kept. That alone could be chance (p = 0.15). With one other setting, a memory of 10 seconds, OC-SORT keeps 31 of the 64, but fewer of the other occlusions.
3. **Hybrid-SORT keeps almost as many identities.** The difference behind a bus or truck is 7.8 points, with an interval from −9.2 to 22.6. Ours is ahead of it in HOTA and IDF1.
4. **Many of the hidden road users stood still:** 39 of the 64 moved less than half their own size, because they were waiting or parked. Among them are 23 of the 26 two-wheelers, so the test says little about two-wheelers that ride. Of the 25 that moved, ours kept 16 and OC-SORT 14.
5. **The videos are from Korea.** Indian traffic is denser and has far more two-wheelers.

## What still fails

Of the 64, 16 had no identity in the 3 seconds before hiding. Another 11 came out with another one. In 7 of these 11, OC-SORT had moved the old identity to someone or something close by, so it never came to our list. In 3, our list gave it to somebody else. In 1 it waited and was not chosen. The last 2 were not found again within 3 seconds.

**Two that look the same.** A road user who never had an identity can take one that belongs to somebody else. Say bike 103 goes behind a truck, and a bike that looks just like it, but never had an identity, comes out where and when 103 was expected. Then it gets 103, the real 103 gets a new identity when it comes out, and nothing corrects this later. We replayed this with made-up boxes on 26 December 2026, and it happened as described. If the other bike comes out much earlier than 103 could, it usually gets a new identity, as it should. In the 12 videos, 1 of the 16 identities given to a wrong road user went to somebody who had not been tracked before. With many similar two-wheelers, as in Indian traffic, we expect this more often, but have not measured it.

## What we tried and left out

| Idea | What happened |
|---|---|
| Ask whether a vehicle covers the place | The choice did not get better |
| DINOv2 features (TMLR 2024) for the look | No better than those of YOLO11-X |
| Boxes from three detectors together, 8 videos | More of the other occlusions kept (330 of 555, not 305), but no more behind buses (33, not 35) |
| Notice from the look that an identity was stolen | It found 16 of 182, with 17 false alarms |
| Take an identity back when somebody who fits it better turns up later (26 December) | It did so 3 times: 2 were wrong, 1 could not be checked. The identities kept did not change (35 and 506) |
| Give an identity back only above 70%, not 50% (26 December) | Wrong ones fell from 16 to 5, but right ones from 51 to 20, and fewer identities were kept (33 and 488) |
| Move the hidden track along with the bus | Failed its test earlier ([result](v2_ridealong_result.md)) |

## What is new, and what is not

Giving lost tracks a second chance is not new. MotionTrack (CVPR 2023) learns to find lost tracks again. MC-SORT (ECAI 2024) is the closest: it is described as an online add-on that looks back for lost tracks, without learning. Like ours, it could be put on other trackers, and we have not compared with it. AFLink (in StrongSORT, 2023) and GTA (ACCV 2024 workshop) join finished tracks afterwards. LITE (ICONIP 2024) already takes the look from a detector. Ours puts these ideas into one online add-on that fits on any tracker, and tests it on who was hidden behind what. We have not seen this combination published, but we have not searched everything.

## Run it

```bash
python tools/waiting_figure.py                 # the table and the figure, from the saved results
python tools/waiting_test.py                   # the whole test, about 7 minutes on an Apple M4, longer the first time; needs the 12 videos (README, step 5)
```

The code is [p23/waiting.py](../p23/waiting.py) and [p23/look.py](../p23/look.py). To add the five newer trackers to the test, run `tools/waiting_public.py` first (about an hour).
