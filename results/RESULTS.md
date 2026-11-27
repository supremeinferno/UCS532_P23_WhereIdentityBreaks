# Results

Detector boxes: YOLOv8m (COCO), cached in `results/detections/`. S = share of occlusion events after which the object keeps its identity.

| Data | Arm | MOTA | IDF1 | HOTA | IDSW | S (event survival) [95% CI] |
|---|---|---|---|---|---|---|
| DanceTrack (val subset) | SORT (default) | 82.7 | 33.9 | 36.1 | 364 | 0.62 [0.57, 0.66] |
| DanceTrack (val subset) | SORT, matched lifetime | 83.1 | 33.8 | 36.1 | 280 | 0.72 [0.68, 0.75] |
| DanceTrack (val subset) | ByteTrack | 85.0 | 40.3 | 39.0 | 287 | 0.75 [0.71, 0.79] |
| DanceTrack (val subset) | ByteTrack, no 2nd round | 84.1 | 38.1 | 38.0 | 287 | 0.75 [0.71, 0.78] |
| DanceTrack (val subset) | OC-SORT | 83.1 | 38.9 | 40.8 | 253 | 0.74 [0.70, 0.78] |

**Hardware:** Tesla T4 GPU, 2 CPU cores, 12 GB RAM; Python 3.13.16, PyTorch 2.14.1+cu130, Ultralytics 8.4.220.  
**Runtime of `bash run_all.sh`:** 18 min in total (per stage: `results/logs/runtime.json`). **Seed:** 0 (printed at the top of `results/logs/run_all.log`).

## Pre-declared predictions

- **dancetrack** - P1 ByteTrack beats SORT on MOTA and IDF1: **HELD** (MOTA: b 85.0 vs a 82.7, a' 83.1; IDF1: b 40.3 vs a 33.9, a' 33.8)
- **dancetrack** - P2 advantage concentrated in partial occlusions: **DID NOT HOLD** (S(b)-S(a') partial +0.007 (351 events), full +0.067 (205 events))
- **dancetrack** - P3 advantage vanishes with oracle boxes: **DID NOT HOLD** (S(b)-S(a') YOLOv8 +0.029 (CI low +0.009); oracle +0.138 (95% CI +0.104 to +0.171))
- **dancetrack** - P4 removing the 2nd association lowers survival: **INCONCLUSIVE (95% CI includes 0)** (S(b)-S(c) +0.000 (95% CI -0.015 to +0.016, 553 events))
- **dancetrack** - Pre-registered criterion (b vs a'): **NOT MET** (ByteTrack did not reduce switches against a' (339 vs 320))
