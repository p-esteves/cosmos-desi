"""
epinn.utils - Configuration, version tracking, and experiment serialization.
"""

from typing import Dict, Any, Optional
import json
import subprocess
import time
from pathlib import Path
import numpy as np
import yaml


def load_config(config_path: str) -> Dict[str, Any]:
    """Loads a YAML configuration file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config or {}


def get_git_hash() -> str:
    """Retrieves current git commit hash."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def save_experiment_results(
    output_dir: str,
    tag: str,
    summary: Dict[str, Any],
    losses: np.ndarray,
    samples: Dict[str, np.ndarray],
    config: Optional[Dict[str, Any]] = None,
    elapsed_time: float = 0.0,
    device: str = "cpu",
) -> Dict[str, str]:
    """Serializes experiment summary, raw losses, and posterior sample arrays."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    metadata = {
        "tag": tag,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_hash": get_git_hash(),
        "elapsed_seconds": round(elapsed_time, 2),
        "device": device,
        "config": config or {},
    }

    # 1. Summary JSON
    summary_file = out_path / f"results_{tag}.json"
    full_summary = {**metadata, "summary": summary}
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2)

    # 2. Losses JSON
    losses_file = out_path / f"losses_{tag}.json"
    with open(losses_file, "w", encoding="utf-8") as f:
        json.dump(losses.tolist(), f)

    # 3. Samples NPZ
    samples_file = out_path / f"samples_{tag}.npz"
    npz_data = {k: v for k, v in samples.items() if isinstance(v, np.ndarray)}
    np.savez_compressed(samples_file, **npz_data)

    return {
        "summary": str(summary_file),
        "losses": str(losses_file),
        "samples": str(samples_file),
    }
