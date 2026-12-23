"""
Run every test of the project: python run_tests.py

The tests use made-up data and need no videos and no GPU. The first run downloads the public code of SORT, ByteTrack,
OC-SORT and TrackEval at fixed versions (git and an internet connection are needed for that).

    python run_tests.py --jobs 2                       # fewer at the same time (default 4)
    python run_tests.py --boxmot PATH/TO/PYTHON        # also test the newer trackers, which need their own environment
                                                       # (docs/v2_boxmot_pin.md, Sections 1 and 5)
"""
import argparse, glob, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.abspath(__file__))


def run(job):
    path, extra = job
    t = time.time()
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, path, *extra], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, encoding="utf-8", errors="replace")
    return os.path.basename(path), r.returncode, r.stdout, time.time() - t


def main():
    ap = argparse.ArgumentParser(description="Run every test of the project.")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--boxmot", metavar="PYTHON", help="python of the BoxMOT environment")
    a = ap.parse_args()
    sys.path.insert(0, ROOT)
    from p23 import core
    print("getting the public tracker and scoring code (first run only) ...", flush=True)
    core.setup_public_code(os.path.join(ROOT, "data", "ext"))
    jobs = [(p, []) for p in sorted(glob.glob(os.path.join(ROOT, "tools", "test_*.py"))) if not p.endswith("test_boxmot.py")]
    if a.boxmot:
        jobs.append((os.path.join(ROOT, "tools", "test_boxmot.py"), [a.boxmot]))
    failed = []
    with ThreadPoolExecutor(a.jobs) as pool:
        for name, code, out, secs in pool.map(run, jobs):
            print(f"{'PASS' if code == 0 else 'FAIL'}  {name:<36} {secs:5.0f} s", flush=True)
            if code:
                failed.append(name)
                print("      " + "\n      ".join(out.strip().splitlines()[-25:]))
    if not a.boxmot:
        print("not run: test_boxmot.py (give --boxmot to include it)")
    print("ALL PASS" if not failed else f"{len(failed)} FAILED: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
