# BoxMOT pin: the 2023+ tracker baselines

**Fixed on 23 Dec 2026, before any clip of ours exists and before any BoxMOT tracker has run on real data.**

The own-clip protocol (`docs/v2_protocol_own_clips.md`, Section 6) says the 2023+ baselines from BoxMOT are pinned to one version in a later change, before any tracking run on our clips. This is that change. It fixes:

- the version;
- which trackers run;
- their settings;
- what "lifetime" means for each tracker;
- the ReID weights;
- the checks to run before any use.

The program that runs them (the runner) comes in a later change.

## 1. The version

- **BoxMOT 26.0.0** from PyPI (released 27 Oct 2026), under the AGPL-3.0 licence.
- **Wheel:** `boxmot-26.0.0-py3-none-any.whl`, sha256 `7802ab588f5ca350dc444ed807337cccf6da2c977c4f89b50aad3e1b27d3d6a0`.
  - We downloaded it and its hash matches PyPI's.
  - It is pure Python, so this one hash holds on every machine (Mac or Colab).
- **Its own environment.**
  - BoxMOT needs pandas < 3 and opencv-python 4.11.0.86. Our main environment has pandas 3.1.2 and opencv 5.1, so BoxMOT gets a separate venv. Never install it into the main one.
  - The trackers run as a separate program that writes track files. `tools/track_own.py` then scores those files the same way it scores the official trackers.
- **Every package version** in that venv is in `docs/v2_boxmot_lock.txt` (from `pip freeze`, Python 3.12.15).
  - Main packages: torch 2.16.0, torchvision 0.29.2, numpy 2.5.5, pandas 2.3.3, opencv-python 4.11.0.86, scipy 1.18.1.
  - These lines pin versions only, without hashes. The torch and opencv files differ by platform, so a hash taken on the Mac would not match on Colab.

## 2. Which trackers

The rule has three parts:
- the tracker has a 2023+ paper (the team's rule for references);
- it is on our planned list (`docs/v2_related_work.md`, Section D);
- BoxMOT 26.0.0 ships it.

**In:**

| Tracker (BoxMOT name) | Paper | Needs, at BoxMOT's settings |
|---|---|---|
| OC-SORT (`ocsort`) | CVPR 2023 | boxes only |
| Deep OC-SORT (`deepocsort`) | ICIP 2023 | frames and ReID |
| StrongSORT (`strongsort`) | IEEE TMM 2023 | frames and ReID; cannot run without ReID |
| Hybrid-SORT (`hybridsort`) | AAAI 2024, [doi](https://doi.org/10.1609/aaai.v38i7.28471) | frames and ReID: BoxMOT's version is Hybrid-SORT-ReID |
| BoostTrack++ (`boosttrack`) | Filomat 2025, [doi](https://doi.org/10.2298/fil2516685s); BoostTrack: Machine Vision and Applications 2024 | frames and ReID |

- **Why it counts as BoostTrack++:** BoxMOT's `boosttrack` switches on `use_rich_s`, `use_sb` and `use_vt` by default. These are the three BoostTrack++ additions, so we cite BoostTrack++.
- **Crossref check:** both DOIs above were looked up on Crossref on 23 Dec 2026. Titles and venues match.

**Out:**

| Tracker in BoxMOT | Why it is left out |
|---|---|
| ByteTrack (`bytetrack`) | Its official code already runs (protocol Section 6). BoxMOT's copy is used only for the bridge check (Section 7). |
| BoT-SORT (`botsort`) | Only a 2022 preprint ([arXiv 2206.14651](https://doi.org/10.48550/arXiv.2206.14651), checked on DataCite). Crossref has no peer-reviewed record (checked 23 Dec 2026), so it fails the 2023+ rule. |
| SFSORT (`sfsort`) | No Crossref record, and not on our planned list. |
| OccluBoost (`occluboost`) | BoxMOT's own mix of BoostTrack, BoT-SORT and StrongSORT parts. Its code names no paper. |
| MAF-HDA (`maf_hda`) | Needs segmentation masks. |
| EagerMOT (`eagermot`) | Needs 3D boxes and camera data. |

**Not in BoxMOT 26.0.0:** UCMCTrack (AAAI 2024) and TrackTrack (CVPR 2025) from the planned list, plus FastTracker, which has its own code. Whether to run any of them from their own code is a later decision.

## 3. Settings: BoxMOT's own settings, with only the lifetime changed

- **What "published defaults" means here.** Protocol Section 6 runs every tracker at its published defaults. For these five trackers, that means the values BoxMOT 26.0.0 ships for each one. Only the lifetime changes (Section 4).
- **Why we use BoxMOT's values:**
  - It is one rule, fixed by a version number, that anyone can rerun.
  - Taking each paper's own settings would mean reading five papers and their code by hand. BoxMOT's code also differs from the official code in places anyway.
- **What the paper must say about this.** Some of BoxMOT's values are its own tuned numbers, not the papers'. Hybrid-SORT, for example, ships `det_thresh` 0.3863… and `max_age` 230. BoxMOT's ByteTrack and OC-SORT settings also differ from our runs of the official code:

| Setting | Our runs of the official code (`p23/core.py`) | BoxMOT 26.0.0 |
|---|---|---|
| ByteTrack `track_thresh` | 0.5 | 0.6 |
| ByteTrack `match_thresh` | 0.8 | 0.9 |
| OC-SORT `det_thresh` | 0.5 | 0.6 |
| OC-SORT `inertia` | 0.2 | 0.1 |

- **Everything else stays as BoxMOT ships it**, including:
  - **BoxMOT's Python versions of the trackers**, its default, not its optional C++ versions.
  - **Matching ignores class** (`per_class` false), as the official trackers do.
  - **Camera-motion compensation stays on** wherever BoxMOT switches it on by default. It estimates camera movement from the frames. Our cameras do not move, so it should change little, but it is part of the shipped setup.
  - **Track start:** most of these trackers wait for 3 hits before a track counts (`min_hits` or `n_init` 3). Hybrid-SORT ships 1.
  - **Each tracker keeps its own score thresholds.** The boxes they receive are the same as the official trackers get (score ≥ 0.1, protocol Section 7).

## 4. Lifetime: which setting it is in each tracker

- The lifetime in frames is round(seconds × frame rate), as for the official trackers.
  - The main table uses 1 s: 10 frames on our 10 fps clips, or 30 on FastTracker's 30 fps videos.
  - The sweep covers 0.5, 1, 2, 3 and 5 s.
- BoxMOT never adjusts these settings for the frame rate, so we set them in frames.

| Tracker | Set to the lifetime | Left as shipped |
|---|---|---|
| OC-SORT, Deep OC-SORT, BoostTrack++ | `max_age` | `max_obs` (BoxMOT raises it to `max_age` + 5 when needed) |
| StrongSORT | `max_age` | `geometric_recovery_max_age` = 1 (a one-frame recovery step, not the lifetime) |
| Hybrid-SORT | `max_age` (ships 230) | `max_obs` 90 |
| ByteTrack (bridge check only) | `max_lost_frames`, and `max_age` set to the same value (in ByteTrack it changes only how lost tracks are drawn) | – |

**Tested on 23 Dec 2026.** One made-up box was hidden once, with a fresh tracker for every gap length. The table gives the longest gap after which the box kept its ID. The official trackers ran from our pinned code (`p23/core.py`) at settings from 2 to 50 frames, and the BoxMOT ones at 3, 9 and 10 frames with the network blocked.

| Tracker | Longest gap kept at a setting of L | After that longest gap |
|---|---|---|
| SORT, OC-SORT (official) | L frames | the track carries on as normal |
| BoxMOT OC-SORT; Deep OC-SORT, Hybrid-SORT, BoostTrack++ (no ReID) | L frames | the track carries on as normal |
| ByteTrack, official and BoxMOT | **L + 1 frames** | **the track is broken:** the next gap, even of one frame, gives a new ID |

- **For every gap of up to L frames, all of them behave the same.** The first difference comes at a gap of exactly L + 1 frames.
- **Why ByteTrack differs.** The cause is in the pinned official `byte_tracker.py`; BoxMOT's copy behaves the same way.
  - Line 283 takes tracks off the lost list only if they were removed in an earlier frame. So a track removed in this frame can still be matched on the next one (line 204).
  - Such a track then stays on the "removed" list for good (line 284 only ever adds). The next time it is lost, it is dropped at once.
- **ByteTrack stays at L, like the others.** This was Claude's choice on 23 Dec 2026; the team can change it before any clip is tracked.
  - An earlier version of this note offered L − 1 as a way to make all trackers match. That would be worse: every gap of exactly L frames would then go through the faulty path and leave a broken track, which does not happen to SORT or OC-SORT.
  - The "ByteTrack" row is always the official code, unmodified. It is the baseline.
- **What the paper does about it.** It states the extra frame, and gives every comparison with ByteTrack a second time with "ByteTrack (exact)", a row in `tools/track_own.py`.
  - This is our own variant, with one change made while it runs: after each frame, the tracks just removed also leave the lost list. It is reported as a check and never as the ByteTrack baseline.
  - It keeps a track through exactly L missing frames, and the track carries on as normal afterwards, like SORT and OC-SORT.
- **It can matter.** On FastTracker with perfect boxes, ByteTrack's lead over OC-SORT is no longer clear once the extra frame is removed (`docs/v2_ridealong_result.md`, note under "Rechecked paired comparisons").
- `tools/test_track_own.py` checks the behaviour of the official trackers and of the corrected ByteTrack.

## 5. ReID weights

- **What BoxMOT uses by default:** `osnet_x0_25_msmt17.pt`, an OSNet model trained on MSMT17, which is a dataset of people.
  - BoxMOT downloads it from Google Drive (file id `1sSwXSUlj4_tHZequ_iZ8w_Jh0VaRQMqF`) and checks no hash.
- **Pinned:** sha256 `6f57607fed9f502b9efed546108132ee715df5a5b6e6932c6269bacb47f59f99`, 3,057,863 bytes, downloaded 23 Dec 2026.
  - Kept at `data/weights_reid/osnet_x0_25_msmt17.pt`. The `data/` folder is not in git, so keep a copy in the team drive too: the Drive link may disappear one day, and the hash only helps while a copy exists.
- **Why the file needs care.**
  - BoxMOT opens ReID files with `torch.load(weights_only=False)`, which runs any code hidden in the file.
  - PyTorch's safe mode cannot open this file at all, because it uses the format from before PyTorch 1.6.
  - So we checked it without running it. We scanned every pickle in the file. It names only `collections.OrderedDict`, `torch.FloatStorage`, `torch.LongStorage` and `torch._utils._rebuild_tensor_v2`: plain weights, nothing else. The other pickles hold only text and numbers.
- **Rules for the runner:**
  - Check this sha256 before every run and give BoxMOT the local file.
  - Block the network, so BoxMOT can neither download nor choose a different file.
- **What the paper must say.** A ReID model trained on people is used on vehicles and two-wheelers. This is how the trackers ship, and it may help little on our clips.
- **A second comparison, fixed now:**
  - Deep OC-SORT, Hybrid-SORT and BoostTrack++ also run with `use_embeddings` false, labelled "(no ReID)".
  - This runs at the 1 s lifetime only, on all three inputs.
  - It shows whether the ReID model helps on our clips.
  - StrongSORT cannot run without ReID, so it has no such row.
  - We ran all three with ReID off on made-up boxes with the network blocked. They ran and downloaded nothing.

## 6. Frames

- **Four of the five trackers need the video frames**, for ReID, camera-motion compensation or both. OC-SORT needs only boxes.
- **Our clips:** the frames from `frames.zip` (`000001.jpg`, …).
  - These are the same images the detectors saw, and `tools/detstudy_own.py` checks their hash.
  - Frame numbers match the ground truth's; both start at 1.
- **FastTracker:** its `img1` folders.
- Each frame goes to BoxMOT as an 8-bit BGR image, the format BoxMOT expects.

## 7. Output, and checks before any use

- **Output format.** BoxMOT returns one row per box: `[x1, y1, x2, y2, id, conf, cls, det_ind]`.
  - IDs start at 0. The runner adds 1 and writes the usual MOT text format.
  - The boxes are the trackers' own estimates, as with the official trackers.
  - **Tested (Section 4 test):** no tracker, official or BoxMOT, outputs a box for an object while it is hidden. So BoxMOT's output follows the same rule as the official trackers' and is used as it comes.
  - **After an object comes back,** the official SORT and OC-SORT wait for 3 hits before showing its track again, and so do BoxMOT's OC-SORT, Deep OC-SORT and BoostTrack++. Hybrid-SORT ships `min_hits` 1, and ByteTrack (official and BoxMOT) shows a found-again track at once. StrongSORT was not in this test.
- **Bridge check.** We set BoxMOT's OC-SORT and ByteTrack to the official runs' settings (table in Section 3) and run them on one sequence's oracle input.
  - HOTA and IDF1 should agree with the official code's within 1 point.
  - A bigger gap must be explained before any BoxMOT number is used.
  - This one check tests the file hand-over, the column order and the lifetime mapping together.
  - **Which settings to match.** Section 3's table lists only settings with the same name in both. BoxMOT's ByteTrack also has `min_hits` and its own duplicate-removal and matching settings. So the bridge run matches every setting, from a full comparison made when the runner is written, not only the four rows shown.
- **Same checks as the official trackers.** `tools/track_own.py` runs the perfect-tracker and swap checks on every clip, for BoxMOT trackers too.
- **No downloads during a run.** The runner blocks the network, as the test runs did.
- **The runner's own tests repeat the hidden-box test** of Section 4 (lifetimes and output rule), so a later BoxMOT version cannot change them unnoticed.

## 8. What the test run showed (23 Dec 2026)

We ran every BoxMOT 26.0.0 tracker at its shipped settings on made-up boxes, with the network blocked.

| What it needs | Trackers |
|---|---|
| Boxes only | ByteTrack, OC-SORT |
| Boxes and the frame size | SFSORT |
| Frames and ReID; each tried to download the ReID model and was stopped | Deep OC-SORT, StrongSORT, Hybrid-SORT, BoostTrack++, BoT-SORT, OccluBoost |
| Segmentation masks | MAF-HDA |
| 3D boxes and camera data | EagerMOT |

- **With ReID switched off** (`use_embeddings` false), Deep OC-SORT, Hybrid-SORT and BoostTrack++ ran on a black frame and downloaded nothing. StrongSORT refuses that setting.
- **The hidden-box test** is in Sections 4 and 7.

## 9. Not decided here

- **The FastTracker benchmark.** Its pre-registered analysis uses the official SORT, ByteTrack and OC-SORT only. Any BoxMOT run on it is exploratory and labelled so.
- **UCMCTrack and TrackTrack:** whether to run them from their own code.
