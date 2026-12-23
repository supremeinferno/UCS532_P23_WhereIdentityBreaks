# The project's own code

| File | What it holds |
|---|---|
| `core.py` | Hidden share, occlusion events, outcomes, perfect detector, public tracker code, scoring, intervals |
| `data.py` | Loads the public videos (and stops if a file is not the pinned version), and cuts our clips into frames |
| `cvat.py` | Reads our labels from CVAT, the labelling program |
| `detstudy.py` | The detection study's matching, groups and tests |
| `picstudy.py` | The picture test: which pictures take part, who is compared with whom, intervals and verdicts |
| `ridealong.py` | The idea that failed: moving a hidden track with the vehicle in front |
| `util.py` | Reads the settings and writes json files |

All settings are in [`configs/default.yaml`](../configs/default.yaml). The picture test adds [`configs/pictures.yaml`](../configs/pictures.yaml).
