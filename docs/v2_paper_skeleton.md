# Paper skeleton (v2), written 23 Dec 2026 before the detection analysis ran

This fixes the paper's story and its result sentences **before** the detection study's numbers exist, so the numbers cannot shape the story. When it was written, the analysis stage had not run: `runs/v2/detstudy/results.json` did not exist, and no one had read the detection caches. The detectors' runs on FastTracker were still going. Each section says what goes in it, which file supplies it, and whether that file exists yet.

Updated later on 23 Dec 2026, after the analysis: status lines, the author and the to-do list only. Section 4, the result sentences, is unchanged since commit 663b1ff.

Updated again the same day, after the picture test: sentence 4 of the story, claim C3b, the exploratory list, the table of sections and the list of figures. The picture test's own result sentences were fixed in its rules (`docs/v2_pictures_preregistration.md`, Section 6).

**Working title:** *Hidden Behind the Bus: an occlusion-labelled tracking benchmark for Indian junctions, and a pre-registered study of detection near large vehicles.*
**Author:** Pranav Garg. **Affiliation:** [Institute].

## 0. Rules for writing it

1. **No hand-typed result numbers.** Detection-study tables come from `tools/detstudy_report.py` (`<run>/report_tables.md`), and sentences quote `<run>/results.json`. Below, `{ft.primary.diff}` means the `primary.diff` field of `runs/v2/detstudy/results.json` (FastTracker), and `{own.…}` means `runs/v2/detstudy_own/results.json` (our clips). Numbers already fixed in the docs are quoted with their source next to them.
2. **Every result is labelled pre-registered or exploratory.** Only the primary comparison has a verdict. Secondary results say "for comparison only" (pre-registration §9). Anything not in the pre-registration is exploratory (§10).
3. **References from 2023 onward.** Older work appears only where we use it, and is marked as older work we cannot avoid (Section 7 below).
4. **Plain claims.** Say what the data show, with the interval and the number of videos or clips. A label like "no clear difference" from 3 videos is not evidence of no effect.

## 1. The story in five sentences

1. In dense mixed traffic, trackers lose small road users (pedestrians, cycles, two-wheelers) when they pass behind buses and trucks.
2. Our pre-registered test of a method that carries hidden tracks along with the vehicle hiding them failed (`docs/v2_ridealong_result.md`, Part 2). The exploratory follow-up in the same doc ("What actually limits identity here") pointed to two other causes: most small road users were never tracked *before* they went behind the vehicle, and lost tracks were dropped too early. The motion model while hidden was not the bottleneck. Keeping tracks longer is already known (related work §A), so we study detection.
3. So we ask, pre-registered: does a detector trained on Indian traffic (UVH-26) find more two-wheelers near buses and trucks than the same architecture trained on COCO? (Q2.) Are two-wheelers near large vehicles missed more often than those far from them, even when mostly visible? (Q1.)
4. Public videos cannot settle this: on FastTracker-MOT only 3 videos have enough near two-wheelers (pre-registration §2). Public pictures answered Q1: in 1,948 pictures from BMD-45 that UVH-26's detector never saw, a bus or truck beside a mostly visible two-wheeler did not make it harder to find (`docs/v2_pictures_result.md`). So the question moves from beside the bus to behind it. The pictures come from the camera network UVH-26's detector was trained on, so for Q2 they show only its best case. The deciding test of Q2, and tracking, need our own video, so we built an Indian junction benchmark with long clips, human-checked IDs and per-occlusion labels, including who hid whom.
5. The confirmatory test runs on our clips, with code and rules hash-stamped before any clip existed.

## 2. What we claim, and what we must cite instead

| Claim | Evidence | Status on 23 Dec 2026 |
|---|---|---|
| C1. The first Indian fixed-camera junction benchmark with long clips, human-checked IDs and per-occlusion labels, including who hid whom | `data/own/`, `docs/v2_annotation_guide.md`, agreement scores (`tools/agreement.py`) | waiting for ethics approval, filming permission and filming |
| C2. A fixed, documented evaluation protocol, with the v1 errors corrected | `docs/v2_protocol_fasttracker.md` | done |
| C3. A pre-registered detection study: UVH-26 against COCO YOLO11-X on two-wheelers near buses and trucks | `docs/v2_detection_preregistration.md`, the two hash stamps, `results.json` | FastTracker first look done (`docs/v2_detection_result.md`); the confirmatory test waits for our clips |
| C3b. A pre-registered picture test: a bus or truck beside a mostly visible two-wheeler does not make it harder to find, for four detectors | `docs/v2_pictures_preregistration.md`, its stamp, `runs/v2/pictures/results.json` | done (`docs/v2_pictures_result.md`) |
| C4. A pre-registered negative result: carrying hidden tracks with their occluder does not help (open decision, Section 8) | `docs/v2_ridealong_result.md` | done |

**Not new, so cite instead of claiming** (copied from `docs/v2_related_work.md`, "What this means for v2's claims"):
- per-occlusion identity scoring (The generator is the tracker; Quo Vadis);
- "track lifetime matters most" (Hidden or Gone?; the tuning study);
- "first Indian tracking dataset" (TrafficMOT);
- Indian CCTV detection data (UVH-26, BMD-45);
- bottom-edge depth order (OA-SORT, SparseTrack).

**Exploratory only. Never write these up as results:**
- the never-tracked counts before occlusion (`docs/v2_ridealong_result.md`, "What actually limits identity here");
- the longer track lifetime that kept many more target events on FastTracker (protocol §6). It was found on the test data, so it cannot be chosen there and then reported there. Fix it on our pilot clip first, or report the full sweep;
- the side result without frames 487–670 of `task_night_right_turn_pedestrian_occlusion` (`tools/detstudy_explore.py`; deviations doc §1);
- the looks after the picture test: partly covered against visible two-wheelers, size, ridden only, distance to the bus, equal precision and UVH-26's giant boxes (`tools/picstudy_explore.py`; `docs/v2_pictures_result.md`, "What we looked at afterwards");
- the own-clip checks planned in `docs/v2_detection_own_clips.md` §5: ticked boxes counted as partly hidden, the primary without ticked boxes, and the primary by pre-labels;
- per-object intervals (pre-registration §9.7).

## 3. Section by section

| # | Section | What goes in | Source | Status |
|---|---|---|---|---|
| 1 | Abstract | Five sentences from Section 1 above, plus the primary result sentence (Section 4) | this doc | write last |
| 2 | Introduction | The problem; why junctions in India; the story; contributions C1–C4 | Sections 1–2 above | can start now |
| 3 | Related work | Closest work, all of it discussed; Indian and South Asian data; benchmarks; trackers; detectors and annotation | `docs/v2_related_work.md` §A–E | can start now |
| 4 | The benchmark | Filming (raised spots, 10 fps); the 12 labels plus `ignore_region`; riders inside the vehicle box; ID rules; the `scene_hidden` tick; the occluder sheet; quality checks and the second annotation; a dataset table (clips, minutes, boxes and tracks per label, events, target events, R) | `docs/v2_annotation_guide.md`; the dataset table from `tools/dataset_table.py` | method can be written now; numbers wait for annotation |
| 5 | Evaluation protocol | Hidden share (Eq. 1); hidden frames and events; dropped events; target events; per-event outcome (kept, switched, lost, untracked) and survival; TrackEval settings; statistics (video bootstrap, exact McNemar) | protocol §3–§7 | can be written now |
| 6 | Detection study | Q1 and Q2; the detectors table; rider joining; near and far; hidden-share bands; the primary test and its verdict rule; the secondary analyses; FastTracker as a first look; the picture test for Q1; our clips as the confirmatory test; the deviation | pre-registration §1–§11; deviations doc; `report_tables.md` | method, FastTracker numbers and the picture test are written; confirmatory after our clips |
| 7 | Tracker baselines | 2023+ trackers at a pinned BoxMOT version, on three inputs (oracle, COCO, UVH-26 with the same pedestrians), at published defaults with a 1 s lifetime, plus the full lifetime sweep; HOTA, IDF1 and MOTA, and survival on all events and on targets | `docs/v2_protocol_own_clips.md`; related work §D | rules and code ready (`tools/track_own.py`); BoxMOT 26.0.0 pinned; its OC-SORT and ByteTrack agree with their official code, the other four were not compared (`docs/v2_boxmot_pin.md`); numbers after the dataset |
| 8 | Negative result (if kept) | Ride-along: the idea, the pre-registered test and the NO-GO verdict, with the reason found by tracing single events | `docs/v2_ridealong_result.md` Part 2 | can be written now |
| 9 | Limitations | protocol §10; Eq. 1 is computed on bare boxes while "near" uses joined boxes (pre-registration §7); the frame-check deviation; FastTracker has 3 eligible videos; our clips come from [N] junctions in [city] | protocol §10; pre-registration §7; deviations doc | can start now |
| 10 | Ethics and data release | Approval or exemption; site notice; faces and plates blurred before release; licence of the released data; UVH-26 weights licence | `docs/ethics/`; related work §E (EgoBlur; Hukkelås et al.) | waits for approval |
| 11 | AI-use statement | Section 6 below | this doc | text ready; final after the eye check |
| A | Supplement | Every per-video table; the deviation in full; the protocol's checks (perfect tracker, swap control); `env_lock.txt`; both hash stamps | `report_tables.md`; deviations doc; protocol §8 | grows as results come |

**Figures and tables planned:**
- Fig. 1: one of our frames (blurred) with a two-wheeler going behind a bus, its occluder marked.
- Fig. 2: the event definition on a timeline: visible, hidden run, visible, and the outcome window.
- Table: the dataset.
- Table: the detection study's primary comparison and secondary groups (generated).
- Fig. 3: recall by hidden-share band, near against far, one line per video from COCO to UVH-26 (made by `tools/detstudy_figure.py` from `results.json`).
- Fig. 4: the gap in every comparison of the picture test (made by `tools/picstudy_report.py`).
- Table: tracker baselines.

## 4. Result sentences, written before the results

**FastTracker (first look).** It has 3 eligible videos, so the smallest possible sign-test p is 0.25 (pre-registration §2). The pre-registered label is therefore "no clear difference" **by design**, whatever the size of the effect. Write it like this:

> On FastTracker-MOT, only {ft.primary.videos} videos meet the pre-registered minimum of 50 near two-wheeler boxes, so the sign test cannot reach p < 0.05 there (the smallest possible p is 0.25). We report this as a first look. UVH-26's recall on near two-wheelers was {ft.primary.recall_a} against COCO's {ft.primary.recall_b}, a difference of {ft.primary.diff} (95% interval over videos {ft.primary.ci_videos}; UVH-26 higher in {ft.primary.videos_a_higher} of {ft.primary.videos} videos).

Show the per-video table next to it. Don't call it a null result.

**Our clips (confirmatory).** The verdict rule is pre-registration §8. Keep the one sentence that matches, and delete the others:

- **UVH-26 higher:**
  > On our {own.primary.videos} clips, the Indian-trained detector found more near two-wheelers: recall {own.primary.recall_a} against {own.primary.recall_b}, a difference of {own.primary.diff} (95% interval {own.primary.ci_videos}; higher in {own.primary.videos_a_higher} of {own.primary.videos} clips, sign test p = {own.primary.sign_p}), with precision {own.precision.UVH-26} against {own.precision.COCO}.
- **COCO higher:**
  > Against our hypothesis, the COCO-trained detector found more near two-wheelers on our clips … (the same numbers).
- **No clear difference because of precision.** The sign test and the interval favour UVH-26, but its precision is more than 0.05 below COCO's. Mirror the wording if it is the other way round.
  > UVH-26's recall was higher ({own.primary.diff}, {own.primary.ci_videos}), but its precision was more than 0.05 below COCO's ({own.precision.UVH-26} against {own.precision.COCO}). So by the pre-registered rule this is no clear difference: it may trade false alarms for hits. The equal-precision comparison (secondary) shows {own.secondary.equal_precision.near.diff}.
- **No clear difference**, any other case:
  > We found no clear difference: {own.primary.diff} (95% interval {own.primary.ci_videos}, p = {own.primary.sign_p}).

  Then say what the interval rules out, and nothing more.
- **Descriptive only** (fewer than 3 clips or 200 boxes):
  > Too few clips met the minimum, so the result is descriptive only.

**Q1 (secondary, both datasets):**
> Far recall minus near recall was {own.secondary.near_far_gap_visible+partly.COCO.gap} for COCO and {own.secondary.near_far_gap_visible+partly.UVH-26.gap} for UVH-26. COCO's gap minus UVH-26's was {own.secondary.near_far_gap_visible+partly.gap_difference.value}.

For FastTracker, use the same keys with `ft.`. The `visible` and `partly` bands work the same way. These numbers come from the generated Q1 table, and they carry no verdict.

## 5. Planning numbers for the confirmatory test

- **Clips needed.** A clip counts if it has at least 50 near two-wheeler boxes, visible or partly hidden. Every annotated clip counts, the pilot included (`docs/v2_detection_own_clips.md` §2). `tools/pilot_rate.py` gives near boxes per minute from the pilot.
- **How many clips must agree** (exact two-sided sign test, p < 0.05; checked with `scipy.stats.binomtest`). A clip where both detectors have exactly the same recall is dropped from the test (`p23/detstudy.py`, `sign_test`), so "eligible clips" below means clips whose recalls differ:

  | Eligible clips | Must favour the same detector |
  |---|---|
  | 6 | 6 |
  | 7 | 7 |
  | 8 | 8 |
  | 9 | 8 |
  | 10 | 9 |
  | 12 | 10 |
  | 15 | 12 |

  With 10 clips, one clip can disagree; with 12, two can. If the effect may differ from junction to junction, aim for 12 or more. A larger number of clips does not change the stamped test.
- **Fix the clip list before the detectors run on any of our clips.** The `timing` stage records the list, and `detect` refuses a different one. Adding clips after seeing a result would be optional stopping. Proposed: clips that arrive after the run are reported as a second, separate run, labelled exploratory (pre-registration §10), with both results shown. The stamped own-clip doc (§2) says only that every annotated clip counts, so this proposal is recorded in `docs/v2_detection_deviations.md` before any clip of ours exists. If the two ever disagree, the stamped doc wins.

## 6. AI-use statement (draft)

> The code for this project was written by Claude (Anthropic), an AI assistant. Claude also wrote the pre-registrations, the evaluation protocol, the annotation guide and [which parts of this paper's text]. It ran the literature search with AI research agents. Every arXiv ID was then checked against arXiv's record, and venues against Crossref or the proceedings page where one exists; [list any reference not checked]. Claude made the first judgement of the frame-alignment check on FastTracker-MOT, from pictures; [name] then checked the same pictures [only if done]. The authors [chose the project's direction on 23 Dec 2026; approved the frame-check deviation; reviewed …; keep only what is true]. All annotation was done or corrected by people. [If pre-labels were used: boxes proposed by the detectors were corrected by hand.]

Fill in the brackets with what really happened, and delete any that did not happen. On 23 Dec 2026 no person had checked the eye-check pictures or any result yet.

## 7. Older references we cannot avoid (mark them as such)

| Work | Year | Needed because | Checked? |
|---|---|---|---|
| HOTA (Luiten et al., IJCV) | 2021 | our main metric | yes (related work §G) |
| Quo Vadis (Dendorfer et al., NeurIPS) | 2022 | prior art for per-occlusion scoring | yes |
| TrackEval (software) | 2020 | the scoring tool; cite the repository | software |
| CLEAR MOT (Bernardin & Stiefelhagen) | 2008 | only if we report MOTA | yes |
| IDF1 (Ristani et al., ECCV 2016 Workshops) | 2016 | only if we report IDF1 | yes, Crossref (23 Dec 2026) |
| Huang & Essa, CVPR | 2005 | only if the ride-along section stays | yes |
| SORT (Bewley et al., ICIP) | 2016 | only if the ride-along section stays: it was one of the two trackers tested | yes, Crossref (23 Dec 2026) |
| ByteTrack (Zhang et al., ECCV) | 2022 | only if we name its 1-second default lifetime (protocol §6) | yes, Crossref (23 Dec 2026) |
| COCO (Lin et al., ECCV) | 2014 | the COCO-trained detector is half of the detection study | yes, Crossref (23 Dec 2026) |

DanceTrack is not used in v2, so it is not cited.

## 8. Open decisions

1. **Report MOTA and IDF1?** Recommendation: yes. Every tracking benchmark reports them, so cite CLEAR MOT and IDF1 as older work.
2. **Keep the ride-along section (C4)?** Recommendation: yes, short. The detection study's question comes from that test (pre-registration §1), so the paper reads better with it. A pre-registered negative result also shows the method was not tuned until it worked. It needs Huang & Essa and SORT as older citations.
3. **Venue.** The 22 Dec research check chose ICVGIP 2027 as the main target, WACV 2028 as a stretch and IEEE Access as the backup. The page limit, format and deadline: **to be taken from the official call for papers**, not guessed.
4. **Terms for the released clips, and a licence for the labels.** The ethics form promises research use only and no attempt to identify anyone. No Creative Commons licence says that, and one with extra terms may no longer be called a Creative Commons licence ([their FAQ](https://creativecommons.org/faq/)). Recommendation: a short terms-of-use page that people accept before they download the clips, and CC BY 4.0 for the boxes, types and track numbers, which show nobody.
5. **Author.** Decided on 23 Dec 2026: Pranav Garg.

## 9. Before submission: these block it

- [ ] A person looks at the eye-check pictures in `runs/v2/detstudy/eye_check/`. The approved deviation rests on Claude's look alone so far.
- [ ] Ethics approval or a written exemption, and written permission for the filming spots (drafts in `docs/ethics/`).
- [ ] Faces and number plates blurred in every released frame and figure.
- [ ] The UVH-26 weights licence: the repository says Apache-2.0, but the file carries Ultralytics' AGPL-3.0 stamp. Settle which applies to our use and release.
- [ ] Every number in the paper regenerated from the result files at the submission commit, and both stamp checks passing (`tools/detstudy_run.py`, `tools/detstudy_own.py`).
- [x] The four older references that were unchecked (IDF1, SORT, ByteTrack, COCO) checked against Crossref by DOI on 23 Dec 2026, and added to related work §G.
- [ ] TrafficMOT and the Bengaluru police-CCTV dataset (related work §A) checked again: has either released data that overlaps C1?
- [ ] The AI-use statement matches what happened.

**Still to build (Claude):**
- the fix of the detection study's loader, prepared but not applied (`docs/v2_detection_deviations.md`, "Known fault");
- the tool that blurs faces and number plates, before any frame of ours is shown. It needs the EgoBlur model files, which Meta gives out after a sign-up.

Done on 23 Dec 2026:
- the program that runs the pinned BoxMOT trackers (`tools/boxmot_run.py`), checked against the official OC-SORT and ByteTrack (`docs/v2_boxmot_pin.md`, Section 7);
- the paired comparisons for our clips (`tools/track_own_pairs.py`), with their list fixed before any clip;
- the link from CVAT exports to the tracking evaluation, `tools/track_own.py`, with its rules in `docs/v2_protocol_own_clips.md`;
- the dataset table, `tools/dataset_table.py`: clips, minutes, boxes and tracks per label, occlusions, targets, R and near two-wheeler boxes. It counts events with `tools/own_events.py`, as the evaluation does.
- the BoxMOT pin, `docs/v2_boxmot_pin.md`: BoxMOT 26.0.0, five 2023+ trackers, their settings and lifetimes, and the ReID weights' sha256.
