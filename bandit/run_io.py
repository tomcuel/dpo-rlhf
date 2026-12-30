"""Config loading and run bookkeeping (CLAUDE.md §7: every run driven by a config file,
logs saved with config + git commit hash)."""
import json
import platform
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def seed_everything(seed: int) -> np.random.Generator:
    """Seed python + numpy (+ torch if installed) and return a dedicated numpy Generator.
    torch is imported lazily so that the CPU bandit does not need it."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)            # also seeds CUDA and MPS generators
    except ImportError:
        pass
    return np.random.default_rng(seed)


def pick_device(requested: str = "auto") -> str:
    """'auto' -> cuda (Kaggle T4) > mps (Apple laptop) > cpu."""
    if requested != "auto":
        return requested
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def environment_info() -> dict:
    """What the hardware can do, logged next to every W2 run (CLAUDE.md §3: check the accelerator
    and VRAM at runtime, do not assume bf16)."""
    info = {}
    try:
        import torch
        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info.update(gpu=props.name, vram_gb=round(props.total_memory / 2**30, 2),
                        bf16_supported=torch.cuda.is_bf16_supported())
        else:
            info["mps"] = torch.backends.mps.is_available()
        import transformers
        info["transformers"] = transformers.__version__
    except ImportError:
        pass
    return info


def load_config(path, overrides=None) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for key, value in (overrides or {}).items():
        cfg[key] = value
    return cfg


def git_info() -> dict:
    """Commit hash + whether the working tree has uncommitted changes.
    A result produced from a dirty tree is flagged, so we know it may not be reproducible."""
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True,
                                  text=True, check=True).stdout.strip()
        except Exception:
            return None
    commit = run("rev-parse", "--verify", "-q", "HEAD")   # on Kaggle: the commit that was cloned
    status = run("status", "--porcelain")
    return {"commit": commit or "no-commit-yet", "dirty": bool(status)}


def write_run_metadata(run_dir: Path, cfg: dict) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    meta = {
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_info(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "machine": platform.platform(),
        **environment_info(),
    }
    with open(run_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
