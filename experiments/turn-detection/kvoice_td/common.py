"""Common utilities: config loading, reproducibility, hashing, hardware metadata, JSONL I/O."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import psutil
import yaml

EXP_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = EXP_ROOT.parent.parent
CACHE_DIR = EXP_ROOT / ".cache"
DATA_DIR = EXP_ROOT / "data"
RUNS_DIR = EXP_ROOT / "runs"
ARTIFACTS_DIR = EXP_ROOT / "artifacts"
MODELS_DIR = EXP_ROOT / "models"


def ensure_dirs() -> None:
    for d in (CACHE_DIR, DATA_DIR, RUNS_DIR, ARTIFACTS_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else EXP_ROOT / "configs" / "phase1.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _git_rev(repo_dir: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out or None
    except Exception:
        return None


def collect_env_metadata() -> dict[str, Any]:
    meta: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_count_logical": os.cpu_count(),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "repo_commit": _git_rev(REPO_ROOT),
        "upstream_smart_turn_commit": _git_rev(CACHE_DIR / "upstream" / "smart-turn"),
        "upstream_cuelight_commit": _git_rev(CACHE_DIR / "upstream" / "CueLight"),
    }
    try:
        import torch

        meta["torch"] = torch.__version__
        meta["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            meta["gpu_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            meta["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
            meta["gpu_capability"] = f"{props.major}.{props.minor}"
    except Exception as e:
        meta["torch_error"] = str(e)
    try:
        import onnxruntime as ort

        meta["onnxruntime"] = ort.__version__
    except Exception:
        pass
    try:
        import transformers

        meta["transformers"] = transformers.__version__
    except Exception:
        pass
    return meta
