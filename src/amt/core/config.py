"""Load config.yaml and resolve paths against the repo root."""
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]


def load_config(path: str | Path | None = None) -> dict:
    cfg_path = Path(path) if path else REPO_ROOT / "config.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    base = cfg_path.parent
    cfg["paths"] = {k: str((base / v).resolve()) for k, v in cfg["paths"].items()}
    return cfg
