"""
Entry point:  python -m p23 [--config configs/default.yaml] [--seed 0] [--smoke]

Runs every experiment in order and writes results/. `bash run_all.sh` calls this.
"""
import os, sys, argparse

from .util import load_config, set_seed, get_logger, environment, Timer, dump


def main(argv=None):
    ap = argparse.ArgumentParser(description="P23: occlusion-anchored evaluation of SORT, ByteTrack and OC-SORT")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny offline self-test on stand-in data (tests/)")
    args = ap.parse_args(argv)

    over = {}
    if args.smoke:
        over = {"results_dir": "results_smoke", "data_dir": "data_smoke", "dancetrack.local_dir": "data_smoke/dancetrack",
                "traffic.local_dir": "data_smoke/traffic", "traffic.verify_gt": False,
                "own_clip.meta": "data_smoke/own_clip.json", "own_clip.annotations": "data_smoke/own_clip_mot.zip",
                "own_clip.video_path": "data_smoke/video.mp4",
                "own_clip.reannotation": "data_smoke/own_clip_reannot_mot.zip", "uvh26.enabled": False,
                "detector.weights": "yolov8n.pt", "detector.imgsz": 640, "evaluation.n_boot": 500,
                "write_readme": False}
    cfg = load_config(args.config, over)
    if args.seed is not None:
        cfg["seed"] = args.seed
    rd = cfg["results_dir"]
    os.makedirs(f"{rd}/logs", exist_ok=True)
    log = get_logger(f"{rd}/logs", "pipeline")
    set_seed(cfg["seed"])
    env = environment()
    log.info(f"SEED = {cfg['seed']}  (numpy, random, torch and every resampling use this seed)")
    log.info(f"environment: {env}")
    dump(env, f"{rd}/logs/environment.json")
    dump(cfg, f"{rd}/logs/config_used.json")
    timer = Timer(log)

    from . import core as C, data as D, pipeline as PL, export as EX, figures as F
    with timer.stage("public tracker and metric code (pinned commits)"):
        C.setup_public_code(os.path.join(cfg["data_dir"], "ext"))
        log.info(f"SORT {C.SORT_COMMIT[:10]}, ByteTrack {C.BYTE_COMMIT[:10]}, OC-SORT {C.OCSORT_COMMIT[:10]}, "
                 f"TrackEval {C.TEVAL_COMMIT[:10]}")

    results, occ, extra = [], [], {}
    # 1. DanceTrack: the public benchmark - required, the run stops if it fails
    with timer.stage("DanceTrack: download / locate"):
        seqs = D.get_dancetrack(cfg["dancetrack"], log)
    results.append(PL.analyse_slice("dancetrack", seqs, cfg, log, timer, det_classes=[0]))
    occ.append({**results[-1]["occlusion_stats"], "source": "DanceTrack val (2022)"})

    # 1b. dense urban traffic with public ground truth (FastTracker-MOT, 2025)
    if cfg.get("traffic", {}).get("enabled", True):
        with timer.stage("traffic benchmark: download / locate"):
            tseqs = D.get_traffic(cfg["traffic"], log)
        results.append(PL.analyse_slice("traffic", tseqs, cfg, log, timer, det_classes=[0, 1, 2, 3, 5, 7]))
        occ.append({**results[-1]["occlusion_stats"], "source": "FastTracker traffic CCTV (2025)"})

    # 2. our own Indian clip - runs when its annotations are in the repository
    own = None
    if cfg["own_clip"].get("enabled", True):
        with timer.stage("own clip: video, frames, annotations"):
            own = D.get_own_clip(cfg["own_clip"], log)
        if own is not None:
            results.append(PL.analyse_slice("own_clip", [own], cfg, log, timer, det_classes=[0, 1, 2, 3, 5, 7],
                                            anonymise=True))
            occ.append({**results[-1]["occlusion_stats"], "source": "Own clip, Patiala (2026)"})
            re_p = cfg["own_clip"].get("reannotation")
            if re_p and os.path.exists(re_p):
                extra["annotator_agreement"] = PL.annotator_agreement(own, re_p, cfg, log, timer)
            else:
                log.info(f"annotator agreement: no blind re-annotation at {re_p} -> not measured")

    # 3. UVH-26: Bengaluru CCTV annotations (occlusion statistics) and its detector
    if cfg["uvh26"].get("enabled", True):
        try:
            with timer.stage("UVH-26: annotations and occlusion statistics"):
                useq, fname, rev = D.get_uvh26_annotations(cfg["uvh26"], log)
                C.add_occlusion(useq)
                occ.append({**PL.occlusion_stats("uvh26", [useq]), "source": "UVH-26 val, Bengaluru (2025)"})
                extra["uvh26_file"] = f"{fname} (revision {rev})"
        except Exception as e:
            log.info(f"UVH-26 annotations unavailable: {repr(e)[:300]}")
            extra["uvh26_annotations"] = f"skipped: {repr(e)[:200]}"
        if own is not None:
            w = D.get_uvh26_detector(cfg["uvh26"], log)
            if w:
                extra["uvh26_detector"] = f"{cfg['uvh26']['detector_weights']} (model commit {cfg['uvh26']['detector_revision']})"
                try:
                    extra["indian_detector"] = PL.indian_detector(own, w, cfg, log, timer)
                except Exception as e:
                    log.info(f"Indian-detector comparison failed: {repr(e)[:300]}")
                    extra["indian_detector_error"] = repr(e)[:200]

    with timer.stage("occlusion statistics figure and exports"):
        F.occlusion(occ, f"{rd}/fig_occlusion_statistics.png")
        dump(timer.t, f"{rd}/logs/runtime.json")
        EX.build(results, occ, extra, cfg, env, timer.t)
    dump(timer.t, f"{rd}/logs/runtime.json")
    log.info(f"done in {sum(timer.t.values()) / 60:.1f} min; results in {rd}/ (summary.json, RESULTS.md, tables/, figures)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
