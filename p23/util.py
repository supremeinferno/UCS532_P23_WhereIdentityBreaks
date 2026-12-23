"""p23/util.py - reading the settings and writing json files."""
import os, json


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


def dump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
