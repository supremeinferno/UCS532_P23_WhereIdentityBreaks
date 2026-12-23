Made by `tools/detstudy_report.py` from `detstudy/results.json`. Score threshold 0.25.

Videos used: task_day_occlusion, task_day_right_turn, task_day_right_turn_occlusion, task_night_far_objects, task_night_occlusion, task_night_right_turn_pedestrian, task_night_right_turn_pedestrian_occlusion. Left out: none.

### Primary comparison (Q2)

| Group | Videos | Boxes | Objects | Recall UVH-26 | Recall COCO | UVH-26 minus COCO | 95% CI, videos | 95% CI, objects | Videos higher (UVH-26 / COCO) | Sign test p | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Near, visible or partly hidden | 3 | 1198 | 10 | 0.316 | 0.111 | +0.205 | [+0.153, +0.249] | [+0.000, +0.326] | 3 / 0 | 0.250 | no clear difference |

### The other groups and checks (secondary: no verdict of their own)

| Group | Videos | Boxes | Objects | Recall UVH-26 | Recall COCO | UVH-26 minus COCO | 95% CI, videos | 95% CI, objects | Videos higher (UVH-26 / COCO) | Sign test p | Pre-registered rule, for comparison only |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Near, visible | 3 | 803 | 10 | 0.430 | 0.153 | +0.276 | [+0.235, +0.304] | [+0.000, +0.389] | 3 / 0 | 0.250 | no clear difference |
| Near, partly hidden | 2 | 378 | 7 | 0.069 | 0.026 | +0.042 | [+0.015, +0.057] | [+0.000, +0.128] | 2 / 0 | 0.500 | too few boxes or videos: descriptive only |
| Far, visible or partly hidden | 7 | 12849 | 21 | 0.193 | 0.230 | -0.037 | [-0.211, +0.082] | [-0.140, +0.043] | 4 / 2 | 0.688 | no clear difference |
| Primary group at equal precision (thresholds UVH-26 0.250, COCO 0.140) | 3 | 1198 | 10 | 0.316 | 0.154 | +0.162 | [+0.045, +0.205] | [-0.003, +0.290] | 3 / 0 | 0.250 | – |
| Primary group at image size 1280 | 3 | 1198 | 10 | 0.517 | 0.359 | +0.158 | [-0.231, +0.329] | [-0.220, +0.453] | 2 / 1 | 1.000 | no clear difference |

Precision at 0.25: UVH-26 0.235, COCO 0.350. Equal-precision target 0.235. At image size 1280: UVH-26 0.266, COCO 0.487.

### Primary comparison, video by video

| Video | Boxes, every frame | Boxes, evaluated | Recall UVH-26 | Recall COCO | UVH-26 minus COCO |
|---|---|---|---|---|---|
| task_day_occlusion | 308 | 308 | 0.295 | 0.143 | +0.153 |
| task_day_right_turn | 669 | 669 | 0.315 | 0.102 | +0.214 |
| task_night_right_turn_pedestrian_occlusion | 221 | 221 | 0.344 | 0.095 | +0.249 |

### Q1: far recall minus near recall

| Hidden-share band | Videos | Near boxes | Far boxes | COCO near | COCO far | COCO gap (far minus near) | UVH-26 near | UVH-26 far | UVH-26 gap | COCO gap minus UVH-26 gap |
|---|---|---|---|---|---|---|---|---|---|---|
| visible or partly | 3 | 1198 | 9819 | 0.111 | 0.162 | +0.051 [-0.052, +0.267], p = 1.000 | 0.316 | 0.174 | -0.142 [-0.302, +0.218], p = 1.000 | +0.193 [+0.048, +0.250], p = 0.250 |
| visible | 3 | 803 | 7411 | 0.153 | 0.213 | +0.060 [-0.079, +0.261], p = 1.000 | 0.430 | 0.219 | -0.211 [-0.435, +0.224], p = 1.000 | +0.271 [+0.035, +0.356], p = 0.250 |
| partly | 2 | 378 | 2408 | 0.026 | 0.004 | -0.022 [-0.035, -0.016], p = 0.500 | 0.069 | 0.035 | -0.033 [-0.073, +0.109], p = 1.000 | +0.011 [-0.145, +0.058], p = 1.000 |

### Recall by box height (visible or partly hidden)

| Height (px) | Near or far | Boxes, evaluated | Recall COCO | Recall UVH-26 |
|---|---|---|---|---|
| h<32 | far | 858 | 0.000 | 0.001 |
| h<32 | near | 256 | 0.000 | 0.352 |
| 32<=h<64 | far | 3904 | 0.013 | 0.048 |
| 32<=h<64 | near | 415 | 0.000 | 0.246 |
| h>=64 | far | 8087 | 0.359 | 0.283 |
| h>=64 | near | 566 | 0.276 | 0.355 |

### Recall by video, hidden-share band and near or far

| Video | Hidden-share band | Near or far | Boxes, evaluated | Recall COCO | Recall UVH-26 |
|---|---|---|---|---|---|
| task_day_occlusion | mostly | far | 73 | 0.041 | 0.000 |
| task_day_occlusion | partly | far | 475 | 0.002 | 0.162 |
| task_day_occlusion | partly | near | 133 | 0.038 | 0.053 |
| task_day_occlusion | visible | far | 2704 | 0.413 | 0.476 |
| task_day_occlusion | visible | near | 175 | 0.223 | 0.480 |
| task_day_right_turn | mostly | far | 628 | 0.000 | 0.000 |
| task_day_right_turn | mostly | near | 661 | 0.009 | 0.011 |
| task_day_right_turn | partly | far | 1933 | 0.005 | 0.004 |
| task_day_right_turn | partly | near | 245 | 0.020 | 0.078 |
| task_day_right_turn | visible | far | 4248 | 0.070 | 0.018 |
| task_day_right_turn | visible | near | 424 | 0.149 | 0.453 |
| task_day_right_turn_occlusion | visible | far | 60 | 0.967 | 0.983 |
| task_night_far_objects | partly | far | 16 | 0.000 | 0.000 |
| task_night_far_objects | visible | far | 942 | 0.049 | 0.085 |
| task_night_far_objects | visible | near | 13 | 0.077 | 0.077 |
| task_night_occlusion | partly | far | 59 | 0.000 | 0.000 |
| task_night_occlusion | visible | far | 348 | 0.000 | 0.000 |
| task_night_right_turn_pedestrian | mostly | near | 76 | 0.000 | 0.000 |
| task_night_right_turn_pedestrian | partly | far | 551 | 0.940 | 0.368 |
| task_night_right_turn_pedestrian | partly | near | 19 | 0.842 | 0.632 |
| task_night_right_turn_pedestrian | visible | far | 1054 | 0.704 | 0.408 |
| task_night_right_turn_pedestrian | visible | near | 7 | 0.857 | 0.286 |
| task_night_right_turn_pedestrian_occlusion | partly | near | 17 | 0.000 | 0.412 |
| task_night_right_turn_pedestrian_occlusion | visible | far | 459 | 0.362 | 0.562 |
| task_night_right_turn_pedestrian_occlusion | visible | near | 204 | 0.103 | 0.338 |

### Check: mostly hidden boxes

1438 evaluated boxes; recall COCO 0.006, UVH-26 0.005. Both at or below 0.3, as expected.

### Exploratory: without frames 487–670 of `task_night_right_turn_pedestrian_occlusion`

Image size 1280: 0 ground-truth boxes left out, 0 of them near and visible or partly hidden. Precision without the stretch: UVH-26 0.267, COCO 0.487.

| Group | Videos | Boxes | Objects | Recall UVH-26 | Recall COCO | UVH-26 minus COCO | 95% CI, videos | 95% CI, objects | Videos higher (UVH-26 / COCO) | Sign test p | Pre-registered rule, for comparison only |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Primary | 3 | 1198 | 10 | 0.517 | 0.359 | +0.158 | [-0.231, +0.329] | [-0.220, +0.453] | 2 / 1 | 1.000 | no clear difference |
| Near visible | 3 | 803 | 10 | 0.684 | 0.483 | +0.200 | [-0.434, +0.483] | [-0.394, +0.532] | 2 / 1 | 1.000 | no clear difference |
| Near partly | 2 | 378 | 7 | 0.153 | 0.101 | +0.053 | [+0.038, +0.061] | [-0.056, +0.210] | 2 / 0 | 0.500 | too few boxes or videos: descriptive only |
| Far | 7 | 12849 | 21 | 0.404 | 0.533 | -0.129 | [-0.256, +0.031] | [-0.368, +0.056] | 2 / 4 | 0.688 | no clear difference |

Image size 640: 0 ground-truth boxes left out, 0 of them near and visible or partly hidden. Precision without the stretch: UVH-26 0.236, COCO 0.350.

| Group | Videos | Boxes | Objects | Recall UVH-26 | Recall COCO | UVH-26 minus COCO | 95% CI, videos | 95% CI, objects | Videos higher (UVH-26 / COCO) | Sign test p | Pre-registered rule, for comparison only |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Primary | 3 | 1198 | 10 | 0.316 | 0.111 | +0.205 | [+0.153, +0.249] | [+0.000, +0.326] | 3 / 0 | 0.250 | no clear difference |
| Near visible | 3 | 803 | 10 | 0.430 | 0.153 | +0.276 | [+0.235, +0.304] | [+0.000, +0.389] | 3 / 0 | 0.250 | no clear difference |
| Near partly | 2 | 378 | 7 | 0.069 | 0.026 | +0.042 | [+0.015, +0.057] | [+0.000, +0.128] | 2 / 0 | 0.500 | too few boxes or videos: descriptive only |
| Far | 7 | 12849 | 21 | 0.193 | 0.230 | -0.037 | [-0.211, +0.082] | [-0.140, +0.043] | 4 / 2 | 0.688 | no clear difference |
