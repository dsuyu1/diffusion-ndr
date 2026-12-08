"""Shared helpers: config loading, hashing, run records, logging."""
from __future__ import annotations

import hashlib
import json
import logging
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

LOG = logging.getLogger("ndr")


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")


def load_config(path: str | Path) -> dict:
    with open(path, "r") as fh:
        return yaml.safe_load(fh)


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    """Stream the file so multi GB CSVs do not need to fit in memory."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def git_commit(root: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return None


def environment_record() -> dict:
    import pandas as pd
    import sklearn
    rec = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "argv": sys.argv,
        "utc_time": datetime.now(timezone.utc).isoformat(),
    }
    try:
        import lightgbm
        rec["lightgbm"] = lightgbm.__version__
    except ImportError:
        pass
    return rec


def write_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=default)


def read_json(path: str | Path):
    with open(path) as fh:
        return json.load(fh)


def rng_for(*keys) -> np.random.Generator:
    """Deterministic generator from a tuple of keys, e.g. (seed, 'M1', realization).

    Using a hash of the keys means a mask is reproducible from its spec alone,
    independent of the order in which conditions are generated.
    """
    digest = hashlib.sha256(json.dumps([str(k) for k in keys]).encode()).hexdigest()
    return np.random.default_rng(int(digest[:16], 16))
