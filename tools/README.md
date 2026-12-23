# Tools

Run every command from the project's main folder. Each file says at its top what it reads and writes. All tests together: `python run_tests.py`.

**Our tracker: a returning road user gets the old identity back**

| Tool | What it does |
|---|---|
| `waiting_test.py` | Learns the re-match rule and tests our tracker (`p23/waiting.py`) against the public ones |
| `waiting_public.py` | Runs five newer public trackers on the same boxes, for that test |
| `waiting_figure.py` | Prints the main table and draws the figure from the saved results |

**Detection study: does training on Indian traffic help near buses and trucks?**

| Tool | What it does |
|---|---|
| `get_data.py` | Downloads the public videos and both detectors, and checks every file |
| `detstudy_run.py` | Runs the two detectors on the public videos, then the pre-registered analysis |
| `detstudy_report.py` | Makes the result tables from the saved results |
| `detstudy_figure.py` | Draws the figure from the saved results |
| `detstudy_result_doc.py` | Fills the result document. Its sentences were fixed before the analysis ran |
| `detstudy_explore.py` | Repeats the result without the one stretch of video that could not be checked |
| `detstudy_mostly_hidden.py` | The planned check if too many mostly hidden boxes are found |
| `detstudy_own.py` | The same test on our own clips |
| `detstudy_align_diag.py`, `detstudy_align_by_object.py`, `detstudy_eye_check.py` | Check that video frames and ground truth line up in time |

**Picture test: two-wheelers beside a bus or truck, in public pictures from Bengaluru**

| Tool | What it does |
|---|---|
| `picstudy_run.py` | Chooses the pictures, stamps the rules, downloads the pictures (6.3 GB), runs the detectors and the analysis, each as its own stage |
| `picstudy_report.py` | Makes the result tables and the figure from the saved results |
| `picstudy_explore.py` | The looks after the result that were not planned |
| `picstudy_example.py` | Draws one picture with the comparison on it |

**Making our own dataset**

| Tool | What it does |
|---|---|
| `check_cvat_export.py` | Checks that the labelling program (CVAT) exports what we need |
| `pre_annotate.py` | Cuts a clip into frames for the labelling program, and draws first boxes for a person to correct |
| `occluder_sheet.py` | Lists every occlusion with pictures, for a person to confirm and to name what hid the object. With `--show`, draws one whole frame with every object's number |
| `agreement.py` | Compares two people's labels |
| `pilot_rate.py` | Works out from the pilot clip how much video is needed |
| `dataset_table.py` | Counts clips, boxes, tracks and occlusions for the paper |

**Trackers**

| Tool | What it does |
|---|---|
| `track_own.py` | Runs and scores the trackers on our clips |
| `track_own_pairs.py` | Compares pairs of trackers on the same occlusions |
| `own_events.py` | The one place that decides which occlusions count |
| `boxmot_job.py`, `boxmot_run.py` | Run the newer trackers in their own environment |
| `boxmot_bridge.py` | Checks that they agree with the official code |
| `ridealong_test.py` | The test of the idea that failed |
| `byte_extra_frame.py` | A side check on how long ByteTrack keeps a lost track |

`ridealong_test.py` and `byte_extra_frame.py` look for the public videos in `data/traffic`. After `python tools/detstudy_run.py prepare`, make that name with `ln -s fasttracker data/traffic`. The pre-registered run of `ridealong_test.py` used commit 2d43f08.

Files named `test_*.py` are the tests. `cvat_fixtures.py` is the made-up clip they share.
