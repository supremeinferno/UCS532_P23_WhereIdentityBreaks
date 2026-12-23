# Related work for v2 (2023 onwards), checked 22 Dec 2026

The rows come from the five research reports of 22 Dec 2026. Each one was then checked again, programmatically:
- **every arXiv ID** against arXiv's own record, comparing titles;
- **venues** against arXiv's venue notes, Crossref DOIs, or the proceedings page itself (CVF, PMLR, WACV).

A year means the year of the published venue. For example, OC-SORT counts as CVPR 2023, although its preprint is from 2022.

**Check column:**
- **✓✓**: paper and venue both confirmed;
- **✓**: paper confirmed (arXiv preprint, no venue found);
- **~**: venue taken from a research report and not re-checked;
- **!**: details taken from the abstract only.

Older papers that must still be cited are listed separately in Section G.

## A. Closest work: the paper must discuss these

| Work | Venue | Link | What it is | What it means for v2 | Check |
|---|---|---|---|---|---|
| TrafficMOT (Liu et al.) | ACM MM 2024 | [arXiv 2311.18839](https://arxiv.org/abs/2311.18839) · [doi](https://doi.org/10.1145/3664647.3681153) | Indian CCTV tracking dataset from 8 cities with 10 Indian classes, including auto and e-rickshaw. Only 78 clips of 30 frames have IDs. The labels of all clips are public, but the pictures of only 27 of the 78 are. No occlusion labels. CC BY-NC-ND licence. | We cannot claim "first Indian tracking dataset". Our claim: long junction clips, hand-checked IDs, occlusion labels and who hid whom. | ✓✓ |
| TrafficCAM (Deng et al.) | IEEE T-ITS 2025 | [arXiv 2211.09620](https://arxiv.org/abs/2211.09620) · [doi](https://doi.org/10.1109/tits.2024.3510551) | Same footage as TrafficMOT, with segmentation masks and no track IDs | Cite alongside TrafficMOT | ✓✓ |
| Bengaluru police-CCTV trajectories (Rathore et al.) | arXiv 2026 | [2607.10949](https://arxiv.org/abs/2607.10949) | Entry and exit regions learned from trajectories on 25 police cameras. IDs come from an automatic tracker. The dataset is announced but not yet released. | **The closest new dataset.** Our difference is human-checked IDs and occlusion labels. | ✓ |
| FastTracker (Hashempoor et al.) | arXiv 2025 | [2508.14370](https://arxiv.org/abs/2508.14370) | A tracker with an occlusion module, plus the 12-video traffic benchmark we use as our test set | Benchmark source; a baseline for occlusion handling. Its published numbers can't be compared with ours (see the protocol). | ✓ |
| The generator is the tracker (Yang et al.) | arXiv 2026 | [2607.17120](https://arxiv.org/abs/2607.17120) | Scores identity recovery for each occlusion event: 383 events on DanceTrack val, gap-length bins, Wilson intervals, McNemar tests, per-video bootstrap | **v1's per-occlusion scoring is already published.** We use it as our measuring tool and cite this. | ✓ |
| MD-KF (Nagy et al.) | arXiv 2025 | [2505.07254](https://arxiv.org/abs/2505.07254) | "Towards Accurate State Estimation: Motion Dynamics Kalman Filter for 3D Multi-Object Tracking". Includes a study that deletes detections for 10 or 20 frames on KITTI val. | Earlier work on injecting gaps | ✓ |
| Hidden or Gone? (Dasari et al.) | Research Square preprint, Nov 2026 | [rs-11472618](https://www.researchsquare.com/article/rs-11472618/v1) | Measures how much visibility and persistence beliefs help ByteTrack and OC-SORT through occlusions. Its abstract says a tuned track-memory length captures most of the gain. | **Overlaps with our "track lifetime is the bottleneck" finding,** so we can't claim it as new | ✓ ! |
| Tracker tuning study (Adžemović) | arXiv 2026 | [2609.12261](https://arxiv.org/abs/2609.12261) | Re-tunes tracking baselines with multi-fidelity hyper-parameter search: up to 4.38 HOTA over hand-tuned settings | Baselines should be tuned fairly, and the lifetime finding isn't new | ✓ |
| CAST | WACV 2026 | [WACV page](https://wacv.thecvf.com/virtual/2026/oral/1167) | "CAST: Evaluating Multi-Object Trackers with Context-Aware Switch and Transfer Scores", a new way to count identity errors | The closest new evaluation metric; cite it in the evaluation section | ✓✓ |
| OA-SORT (Li et al.) | CVPR 2026 | [2603.06034](https://arxiv.org/abs/2603.06034) | "Occlusion-Aware SORT". Uses box bottom edges for depth order to compute an occlusion coefficient for matching. | The same depth cue as our Eq. 1; cite it for the rule | ✓✓ |
| TCOW (Van Hoorick et al.) | CVPR 2023 | [2305.03052](https://arxiv.org/abs/2305.03052) | Tracking through containers and occluders (segmentation). Its "jump to occluder" baseline follows the occluder. | Cite for hidden-object tracking; relevant to ride-along | ✓✓ |
| TAO-Amodal (Hsieh et al.) | arXiv 2023 | [2312.12433](https://arxiv.org/abs/2312.12433) | Amodal (whole-object) boxes and visibility for tracking any object | Precedent for our rule of boxing the whole object while hidden | ✓ |
| GHOST (Seidenschwarz et al.) | CVPR 2023 | [2206.04656](https://arxiv.org/abs/2206.04656) | "Simple Cues Lead to a Strong Multi-Object Tracker", with association analysed by visibility | Cite for analysis by visibility | ✓✓ |
| MOTE | ICML 2025 | [PMLR v267](https://proceedings.mlr.press/v267/galoaa25a.html) | "More Than Meets the Eye: Enhancing Multi-Object Tracking Even with Prolonged Occlusions": learned reasoning about disocclusion | Cite for long occlusions | ✓✓ |
| Tracking the Unseen (Mohammed et al.) | arXiv 2026 | [2609.17427](https://arxiv.org/abs/2609.17427) | Kalman coasting plus re-identification under full, long occlusion | The plain-coasting baseline idea | ✓ |

## B. Indian and South Asian traffic data

| Work | Venue | Link | What it is | Relation to v2 | Check |
|---|---|---|---|---|---|
| UVH-26 (Sharma et al.) | arXiv 2025 | [2511.02563](https://arxiv.org/abs/2511.02563) | 26,646 Bengaluru CCTV images, 14 classes, released detector weights (YOLO11, RT-DETRv2). Images only, no IDs. | The Indian detector for the detection study. Its class map is now fixed in our code. Data CC BY 4.0; weights Apache-2.0 by the repository, though the file carries Ultralytics' AGPL-3.0 stamp; trained at image size 640. Both pinned to a commit with a checked sha256. The paper leaves two-wheelers and cycles out of its comparison with COCO, because COCO boxes them without the rider. Our rider rule makes that comparison possible | ✓ |
| BMD-45 (Sharma et al.) | CVPR 2026 Findings | [2604.24419](https://arxiv.org/abs/2604.24419) | 45,986 CCTV images with the same 14 classes; detection only | The pictures of our picture test (`docs/v2_pictures_result.md`). Also shows the cost of domain shift for detectors trained elsewhere. Its labels were pre-drawn by a detector and corrected by volunteers | ✓✓ |
| IDD-X (Parikh et al.) | ICRA 2024 | [2404.08561](https://arxiv.org/abs/2404.08561) · [doi](https://doi.org/10.1109/ICRA57147.2024.10609989) | Car-camera clips; tracks for important objects only | Different viewpoint (from a car) | ✓✓ |
| IDD-PeD (Bokkasam et al.) | ICRA 2025 | [2506.22111](https://arxiv.org/abs/2506.22111) · [doi](https://doi.org/10.1109/ICRA55743.2025.11128395) | Pedestrian tracks with an occlusion label on every box (car view) | The only Indian occlusion labels we found, and for pedestrians only | ✓✓ |
| IDD-3D (Dokania et al.) | WACV 2023 | [2210.12878](https://arxiv.org/abs/2210.12878) | LiDAR plus cameras on a car; 3D tracking | Different sensor and view | ✓✓ |
| METEOR (Chandra et al.) | ICRA 2023 | [2109.07648](https://arxiv.org/abs/2109.07648) · [doi](https://doi.org/10.1109/icra48891.2023.10161281) | Dashcam video from Hyderabad with rare behaviours | Different view; track IDs not documented | ✓✓ |
| DriveIndia (Kumar et al.) | ITSC 2025 | [2507.19912](https://arxiv.org/abs/2507.19912) | Detection images from car cameras, 24 classes | Detection only | ✓✓ |
| MotoVerse (Paturkar et al.) | arXiv 2026 | [2611.06007](https://arxiv.org/abs/2611.06007) | Two-wheeler rider-view benchmark with track IDs | Different view | ✓ |
| UAV trajectories, Delhi and Noida (Ali et al.) | arXiv 2025 | [2512.11898](https://arxiv.org/abs/2512.11898) | Drone trajectories in metres, no image boxes | Not image tracking | ✓ |
| Chennai drone trajectories (Agrawal et al.) | arXiv 2026 | [2608.00602](https://arxiv.org/abs/2608.00602) | "Beyond Lanes": traffic flow from drone trajectories | Not image tracking | ✓ |

## C. Benchmarks

| Work | Venue | Link | What it is | Relation to v2 | Check |
|---|---|---|---|---|---|
| SportsMOT (Cui et al.) | ICCV 2023 | [2304.05170](https://arxiv.org/abs/2304.05170) · [CVF](https://openaccess.thecvf.com/content/ICCV2023/html/Cui_SportsMOT_A_Large_Multi-Object_Tracking_Dataset_in_Multiple_Sports_Scenes_ICCV_2023_paper.html) | Sports tracking; the only 2023+ tracking benchmark with a live test server | Use it instead of DanceTrack if v2 proposes a tracker | ✓✓ |
| HoloVIC (Ma et al.) | CVPR 2024 | [2403.02640](https://arxiv.org/abs/2403.02640) | Multi-sensor intersection dataset | Related traffic benchmark; access not confirmed | ✓✓ |
| TSBOW (Huynh et al.) | AAAI 2026 | [2602.05414](https://arxiv.org/abs/2602.05414) | Occluded vehicles in traffic surveillance under various weather; detection only | Related; no IDs | ✓✓ |
| MMOT (Li et al.) | arXiv 2025 (NeurIPS 2025 per report) | [2510.12565](https://arxiv.org/abs/2510.12565) | Drone multispectral tracking | Drone view; one line only | ✓ ~ |

## D. Trackers

**Baselines we plan to run.** All are 2023+. Five are in BoxMOT 26.0.0 and are pinned in `docs/v2_boxmot_pin.md`: OC-SORT, Deep OC-SORT, StrongSORT, Hybrid-SORT and BoostTrack++. UCMCTrack and TrackTrack are not in BoxMOT, and FastTracker has its own code.

| Tracker | Venue | Link | Check |
|---|---|---|---|
| OC-SORT (Cao et al.) | CVPR 2023 | [2203.14360](https://arxiv.org/abs/2203.14360) | ✓✓ |
| Deep OC-SORT | ICIP 2023 | [doi](https://doi.org/10.1109/icip49359.2023.10222576) | ✓✓ |
| StrongSORT (Du et al.) | IEEE TMM 2023 | [2202.13514](https://arxiv.org/abs/2202.13514) · [doi](https://doi.org/10.1109/tmm.2023.3240881) | ✓✓ |
| Hybrid-SORT (Yang et al.) | AAAI 2024 | [2308.00783](https://arxiv.org/abs/2308.00783) · [doi](https://doi.org/10.1609/aaai.v38i7.28471) | ✓✓ |
| BoostTrack | Machine Vision and Applications 2024 | [doi](https://doi.org/10.1007/s00138-024-01531-5) | ✓✓ |
| BoostTrack++ (Stanojević et al.) | Filomat 39(16), 2025 | [2408.13003](https://arxiv.org/abs/2408.13003) · [doi](https://doi.org/10.2298/fil2516685s) | ✓✓ |
| UCMCTrack (Yi et al.) | AAAI 2024 | [2312.08952](https://arxiv.org/abs/2312.08952) | ✓✓ |
| TrackTrack (Shim et al.), "Focusing on Tracks for Online Multi-Object Tracking" | CVPR 2025 | [CVF](https://openaccess.thecvf.com/content/CVPR2025/papers/Shim_Focusing_on_Tracks_for_Online_Multi-Object_Tracking_CVPR_2025_paper.pdf) | ✓✓ |
| FastTracker | arXiv 2025 | see A | ✓ |
| BoxMOT (software library, AGPL-3.0) | — | github.com/mikel-brostrom/boxmot | 26.0.0, pinned in `docs/v2_boxmot_pin.md` |

**Literature rows only.** These need per-dataset multi-GPU training, are too heavy for a T4, or are related designs.

| Tracker | Venue | Link | Check |
|---|---|---|---|
| MOTRv2 (Zhang et al.) | CVPR 2023 | [2211.09791](https://arxiv.org/abs/2211.09791) | ✓✓ |
| MotionTrack (Qin et al.) | CVPR 2023 | [2303.10404](https://arxiv.org/abs/2303.10404) | ✓✓ |
| DiffMOT (Lv et al.) | CVPR 2024 | [2403.02075](https://arxiv.org/abs/2403.02075) | ✓✓ |
| MASA (Li et al.) | CVPR 2024 | [2406.04221](https://arxiv.org/abs/2406.04221) | ✓✓ |
| MOTIP (Gao et al.) | CVPR 2025 | [2403.16848](https://arxiv.org/abs/2403.16848) | ✓✓ |
| SambaMOTR (Segu et al.) | arXiv 2024 (ICLR 2025 per report) | [2410.01806](https://arxiv.org/abs/2410.01806) | ✓ ~ |
| SAM2MOT (Jiang et al.) | AAAI 2026 | [2504.04519](https://arxiv.org/abs/2504.04519) · [doi](https://doi.org/10.1609/aaai.v40i7.37455) | ✓✓ |
| SparseTrack (Liu et al.): pseudo-depth layers | IEEE TCSVT 2025 | [2306.05238](https://arxiv.org/abs/2306.05238) · [doi](https://doi.org/10.1109/tcsvt.2024.3524670) | ✓✓ |
| PD-SORT (Wang et al.): pseudo-depth in the Kalman state | arXiv 2025 | [2501.11288](https://arxiv.org/abs/2501.11288) | ✓ |
| OccluTrack (Gao et al.) | IEEE T-ITS 2025 | [2309.10360](https://arxiv.org/abs/2309.10360) · [doi](https://doi.org/10.1109/tits.2025.3565334) | ✓✓ |
| CAMELTrack (Somers et al.) | arXiv 2025, venue not found | [2505.01257](https://arxiv.org/abs/2505.01257) | ✓ |
| MeMoSORT (Wang et al.) | arXiv 2025 | [2508.09796](https://arxiv.org/abs/2508.09796) | ✓ |

## E. Detectors, annotation and privacy

| Work | Venue | Link | Use in v2 | Check |
|---|---|---|---|---|
| YOLO11 (Ultralytics, software, AGPL-3.0) | 2024 | docs.ultralytics.com/models/yolo11 | The detector, with COCO weights and with UVH-26 weights | software |
| YOLO26 (Jocher et al., Ultralytics, AGPL-3.0) | arXiv 2026 | [2606.03748](https://arxiv.org/abs/2606.03748) | A second network in the picture test, with COCO weights | ✓ |
| RT-DETR (Zhao et al.) | **CVPR 2024** | [2304.08069](https://arxiv.org/abs/2304.08069) · [doi](https://doi.org/10.1109/CVPR52733.2024.01605) | A third network in the picture test, with COCO weights | ✓✓ |
| SAM 2 (Ravi et al.) | arXiv 2024 | [2408.00714](https://arxiv.org/abs/2408.00714) | Possible pre-labelling | ✓ |
| SAM 3 (Carion et al.) | arXiv 2025 | [2511.16719](https://arxiv.org/abs/2511.16719) | Possible pre-labelling | ✓ |
| SPAM (Cetintas et al.) | **ECCV 2024** | [2404.11426](https://arxiv.org/abs/2404.11426) | Cheaper track annotation | ✓✓ |
| TeamTrack (Scott et al.) | CVPR Workshops 2024 | [2404.13868](https://arxiv.org/abs/2404.13868) · [doi](https://doi.org/10.1109/cvprw63382.2024.00340) | Annotation-effort figures; pre-labels "often offset" by fixes | ✓✓ |
| Anjum et al. | arXiv 2024 | [2405.03643](https://arxiv.org/abs/2405.03643) | Annotation time per box | ✓ |
| EgoBlur (Raina et al.) | arXiv 2023 | [2308.13093](https://arxiv.org/abs/2308.13093) | Face and plate blurring before release | ✓ |
| Does Image Anonymization Impact Computer Vision Training? (Hukkelås et al.) | CVPR Workshops 2023 | [CVF](https://openaccess.thecvf.com/content/CVPR2023W/WAD/papers/Hukkelas_Does_Image_Anonymization_Impact_Computer_Vision_Training_CVPRW_2023_paper.pdf) | Effect of blurring on vision models | ✓✓ |
| CVAT (software) | — | cvat.ai | Annotation tool | software |

## F. Statistics practice

- **Per-video paired bootstrap (10,000 resamples) and exact McNemar tests** for per-occlusion outcomes are used in "The generator is the tracker" (A). Cite it as practice.
- No separate methods paper is needed.

## G. Older papers that must still be cited

No venue sets a recency rule. CVPR and WACV both tell authors to cite all work that informed theirs, whenever it appeared, and a paper that leaves out a metric or tool it actually uses gets flagged. **The list is longer than the three papers named so far:**

| Work | Year | Why | Avoidable? |
|---|---|---|---|
| HOTA (Luiten et al., IJCV) | 2021 (online 2020) · [doi](https://doi.org/10.1007/s11263-020-01375-2) | Defines HOTA, DetA and AssA, our main metric. No 2023+ replacement exists. | No |
| Quo Vadis (Dendorfer et al., NeurIPS) | 2022 · [2210.07681](https://arxiv.org/abs/2210.07681) | Already measured identity before and after occlusion, by occlusion length | No: prior art for our measuring tool |
| Huang & Essa, "Tracking multiple objects through occlusions" (CVPR) | 2005 · [doi](https://doi.org/10.1109/cvpr.2005.350) | Hidden objects move with their occluder: the ride-along idea | Only if ride-along is left out of the paper entirely |
| CLEAR MOT (Bernardin & Stiefelhagen, EURASIP JIVP) | 2008 · [doi](https://doi.org/10.1155/2008/246309) | Defines MOTA | Only if we don't report MOTA |
| IDF1 (Ristani et al., ECCV 2016 Workshops) | 2016 · [doi](https://doi.org/10.1007/978-3-319-48881-3_2) | Defines IDF1 | Only if we don't report IDF1 |
| SORT (Bewley et al., ICIP) | 2016 · [doi](https://doi.org/10.1109/ICIP.2016.7533003) | One of the two trackers in the ride-along test, and one of v1's trackers | Only if the paper reports no SORT run, the ride-along test included |
| ByteTrack (Zhang et al., ECCV) | 2022 · [doi](https://doi.org/10.1007/978-3-031-20047-2_1) | The protocol's default track lifetime (1 s) is ByteTrack's public default (protocol §6) | Only if we name neither ByteTrack nor its default |
| COCO (Lin et al., ECCV) | 2014 · [doi](https://doi.org/10.1007/978-3-319-10602-1_48) | The COCO-trained detector is half of the detection study | No |
| TrackEval (software) | 2020 | The scoring tool | Cite the repository |
| DanceTrack (Sun et al., CVPR) | 2022 · [2111.14690](https://arxiv.org/abs/2111.14690) | Only if we use it; v2 has dropped it | Yes |

IDF1, SORT, ByteTrack and COCO were checked against Crossref by DOI on 23 Dec 2026: title, venue and year all match. arXiv's API was rate-limited that day, so only DOI links are given for these four.

**Still open for the team.** Under the 2023+ rule, older work is cited only where we use it, and is marked as older work we cannot avoid. That means:
- HOTA, Quo Vadis and COCO, in any case;
- Huang & Essa and SORT, if the paper keeps the ride-along test;
- ByteTrack, if we name it or its default lifetime;
- CLEAR MOT and IDF1, if we report MOTA and IDF1;
- TrackEval, as software.

Recommendation: report MOTA and IDF1 too, and cite their papers.

Every tracking benchmark still reports MOTA and IDF1, so dropping them would look odd to reviewers.

**Older work reviewers might raise.** Cite these only if relevant: Tracktor (ICCV 2019, [1903.05625](https://arxiv.org/abs/1903.05625)), SoDA ([2008.07725](https://arxiv.org/abs/2008.07725)), and Learning Object Permanence from Video (ECCV 2020, [2003.10469](https://arxiv.org/abs/2003.10469)). The research reports also named TRAF (CVPR 2019) and DensePeds (IROS 2019), older Indian video with IDs; those two were **not** checked.

## H. Corrections found while checking

- **2505.07254.** The ID is right, but the paper is "Towards Accurate State Estimation: Motion Dynamics Kalman Filter for 3D Multi-Object Tracking". The missing-detection study is one part of it, not its title.
- **2612.12224** is **not** a bootstrap-method paper. It is a 3D tracking and point-cloud segmentation paper that happens to use a paired bootstrap. Don't cite it for the method.
- **SPAM** is ECCV 2024, not CVPR 2024.
- **MOTE's** title is "More Than Meets the Eye: …" (ICML 2025).
- **Deep OC-SORT** is confirmed as ICIP 2023 through its DOI; the report had left this unverified.
- **2608.24130** is "Syn2RealTrack", a workshop paper, not the 2026 AI City Challenge summary.
- **HOTA's** journal record says 2020 (online), but it is usually cited as IJCV 2021 (volume 129).

## What this means for v2's claims

**Not new, so cite instead of claiming:**
- per-occlusion identity scoring (The generator is the tracker; Quo Vadis);
- "track lifetime matters most" (Hidden or Gone?; the tuning study);
- "first Indian tracking dataset" (TrafficMOT);
- Indian CCTV detection data (UVH-26, BMD-45);
- bottom-edge depth order (OA-SORT, SparseTrack).

**Still open, so the paper can claim:**
- the first Indian fixed-camera junction benchmark with **long clips, human-checked IDs and per-occlusion labels, including who hid whom**;
- a fixed, documented protocol;
- a study of how detection limits identity for small road users near large vehicles (UVH-26 against COCO weights, same architecture). The team chose this as v2's core on 23 Dec 2026, together with the benchmark.
