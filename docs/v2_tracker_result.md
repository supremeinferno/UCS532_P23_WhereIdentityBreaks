# Result: a road user who comes back gets the old identity

Date: 23 December 2026. Exploratory: these public videos were known to us before (see "What this does not show").

**In short.** We built a small add-on for trackers, a *waiting list*. When a road user disappears, their identity waits. When someone new appears, the list decides whether it is the same road user, from place, size, time and look. On 12 public traffic videos it helped five of six recent trackers and changed almost nothing for the sixth. Put on OC-SORT with two small changes, it gives our own tracker, which has the best HOTA and IDF1 of all.

## How it works

1. **Wait.** An identity that is no longer seen waits for up to 10 seconds, with its last place, speed, size and look.
2. **Compare.** A new track is compared with everyone who waits. A small rule (logistic regression on eight numbers) gives the chance that both are the same road user.
3. **Give back.** Above 50%, the new track takes the old identity. Otherwise it gets a new one.

It works frame by frame and never looks ahead. The look comes from an early layer of a YOLO11-X detector and from colours, and it is needed only when somebody vanishes or appears. In 600 frames of one video that was 466 of 21,886 boxes (2%), and the list added about 11 ms per frame on an Apple M4.

Our own tracker is the public OC-SORT code with this list and two changes: it also uses boxes with low scores (an option of that code), and it shows a known road user again at once, not after three frames.

## The result

A road user was hidden 993 times: 64 times it was a pedestrian or two-wheeler behind a bus or truck, and 929 times something else, mostly pedestrians behind people or cars, and cars behind cars. *Kept* means that the last identity in the 3 seconds before hiding is the first one in the 3 seconds after.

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
| OC-SORT (CVPR 2023) | 29 | 442 | 59.5 | 50.6 | 1,407 |
| + our waiting list | 35 | 473 | 60.8 | 51.4 | 1,155 |
| Hybrid-SORT (AAAI 2024) | 30 | 493 | 57.5 | 50.2 | 1,338 |
| + our waiting list | 30 | 493 | 57.7 | 50.2 | 1,326 |
| **Ours** | 35 | 506 | 63.8 | 54.0 | 1,180 |

![Identities kept by six trackers, alone and with the waiting list](../runs/v2/waiting/fig_kept.png)

- **On top of the six trackers,** the list saved 40 identities behind a bus or truck and lost none that the tracker alone had kept. In the other occlusions it saved 165 and lost 14. These are the same occlusions seen through six trackers, so they are not independent cases.
- **Our own tracker** has the best HOTA and IDF1. Its HOTA is higher than that of every other tracker in all 12 videos, except FastTracker, which is ahead in 3 videos (and in 6 by IDF1).
- **Identity switches** are fewer in BoostTrack++ and Deep OC-SORT, but these two also follow fewer road users: their MOTA is 42 and 39, ours is 50.

Behind a bus or truck, ours against each tracker alone:

| Tracker | Kept only by ours | Kept only by the other | The other, by our older and stricter measure (ours: 23) |
|---|---|---|---|
| StrongSORT | 18 | 2 | 14 |
| BoostTrack++ | 21 | 0 | 11 |
| Deep OC-SORT | 17 | 1 | 13 |
| FastTracker | 9 | 3 | 17 |
| OC-SORT | 9 | 3 | 17 |
| Hybrid-SORT | 13 | 8 | 19 |

The stricter measure asks for the same identity within 5 frames on each side.

## How the test was done

- **Same boxes for all:** YOLOv8m, saved in this repository.
- **Fair learning:** the rule used on a video was learned from the other 11 videos, and never from one of the 64.
- **Fair settings:** for every tracker, ours included, we tried several settings and took the one that kept most of the 929 other occlusions. The newer trackers otherwise ran with the settings of [this note](v2_boxmot_pin.md). FastTracker ran without its road areas, because the shipped ones belong to another camera.
- **The 64 decided nothing:** our tracker was fixed before its re-match was scored on them, and it did not change afterwards.

## What this does not show

1. **It is a development result.** We had studied these 12 videos for days, and we chose the features on them (without the 64). It needs new videos, best our own Indian clips.
2. **64 is a small number.** Against OC-SORT and FastTracker, ours kept 9 that they lost, and lost 3 that they kept. That alone could be chance (p = 0.15).
3. **Hybrid-SORT keeps almost as many identities.** Ours is ahead of it in HOTA and IDF1, not clearly in identities kept.
4. **Many of the hidden road users stood still:** 39 of the 64 moved less than half their own size, because they were waiting or parked. Of the 25 that moved, ours kept 16 and OC-SORT 14.
5. **The videos are from Korea.** Indian traffic is denser and has far more two-wheelers.

## What still fails

Of the 64, 16 had no identity in the 3 seconds before hiding. Another 11 came out with another one. In 10 of these, the old identity had moved to someone or something close by, which happens inside OC-SORT, before our list is asked. The last 2 were not found again within 3 seconds.

## What we tried and left out

| Idea | What happened |
|---|---|
| Ask whether a vehicle covers the place | The choice did not get better |
| DINOv2 features (TMLR 2024) for the look | No better than those of YOLO11-X |
| Boxes from three detectors together, 8 videos | More of the other occlusions kept (330 of 555, not 305), but no more behind buses (33, not 35). OC-SORT on the same boxes kept 276 and 29 |
| Notice from the look that an identity was stolen | It found 16 of 182, with 17 false alarms |
| Move the hidden track along with the bus | Failed its test earlier ([result](v2_ridealong_result.md)) |

## What is new, and what is not

Giving lost tracks a second chance is not new. MotionTrack (CVPR 2023) learns to find lost tracks again, MC-SORT (ECAI 2024) looks back for them online, and AFLink (in StrongSORT, 2023) and GTA (ACCV 2024 workshop) join finished tracks afterwards. LITE (ICONIP 2024) already takes the look from a detector. Ours puts these ideas into one online add-on that fits on any tracker, and tests it on who was hidden behind what. We have not seen this combination published, but we have not searched everything.

## Run it

```bash
python tools/waiting_figure.py                 # the table and the figure, from the saved results
python tools/waiting_test.py                   # the whole test, about 15 minutes; needs the 12 videos (README, step 5)
```

The code is [p23/waiting.py](../p23/waiting.py) and [p23/look.py](../p23/look.py). To add the five newer trackers to the test, run `tools/waiting_public.py` first (about an hour).
