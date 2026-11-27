"""p23/util.py - configuration, seeds, logging and timing (every run leaves a full record)."""
import os, sys, json, time, random, logging, platform, subprocess, contextlib
import numpy as np


def load_config(path, overrides=None):
    import yaml
    cfg = yaml.safe_load(open(path))
    for k, v in (overrides or {}).items():
        cur = cfg
        keys = k.split(".")
        for kk in keys[:-1]:
            cur = cur[kk]
        cur[keys[-1]] = v
    for sec, v in cfg.items():                      # every data section knows where data/ is
        if isinstance(v, dict):
            v["_data_dir"] = cfg["data_dir"]
    return cfg


def set_seed(seed):
    """Fix every random number generator we use, and say so in the log."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def get_logger(log_dir, name="run"):
    os.makedirs(log_dir, exist_ok=True)
    log = logging.getLogger("p23")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s  %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.FileHandler(os.path.join(log_dir, f"{name}.log"), mode="w"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


def _cmd(c):
    try:
        return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return ""


def environment():
    """Hardware and software versions, written to results/logs/environment.json."""
    env = dict(python=sys.version.split()[0], platform=platform.platform(), cpu=platform.processor() or platform.machine(),
               cpu_count=os.cpu_count(), git_commit=_cmd("git rev-parse --short HEAD") or "not a git checkout")
    try:
        import torch
        env["torch"] = torch.__version__
        env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU only)"
    except Exception:
        env["torch"], env["gpu"] = "not installed", "unknown"
    for m in ("numpy", "scipy", "pandas", "ultralytics", "cv2", "huggingface_hub"):
        try:
            env[m] = __import__(m).__version__
        except Exception:
            env[m] = "not installed"
    mem = _cmd("free -g | awk '/Mem:/{print $2}'")
    env["ram_gb"] = mem or "unknown"
    return env


class Timer:
    """Wall-clock time per stage, written to results/logs/runtime.json."""
    def __init__(self, log):
        self.log, self.t = log, {}

    @contextlib.contextmanager
    def stage(self, name):
        t0 = time.time()
        self.log.info(f"=== {name} ===")
        yield
        self.t[name] = round(time.time() - t0, 1)
        self.log.info(f"=== {name} done in {self.t[name]:.0f} s ===")


def dump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
