"""Archive finished runs with the exact code that produced them.

    python -m src.archive --root .              # every results/<run_id> not archived yet
    python -m src.archive --root . --run_id nn8_main

For each run, copies into archive/<run_id>/:
- results/<run_id>/ (run_record.json with the full config and environment,
  summary and per fold CSVs, imputation errors, plots, masks)
- a snapshot of src/, configs/, tests/ and the notebook as they are now
and appends one line to archive/INDEX.csv (run id, archive time, code version,
condition set, label, neural methods, delays, realizations, stride).

Run it right after a run finishes. The project zip overwrites src/ each time a
new version is unzipped, so archiving later would pair old results with newer
code; the snapshot's VERSION file and the run record's code_version catch that.
Trained imputers stay in work/models/ (large) and are not copied.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

FIELDS = ["run_id", "archived_utc", "code_version", "condition_set", "label_mode", "neural_methods",
          "delays", "realizations", "neural_realizations", "eval_stride", "backend", "pypots_version"]


def _version(root: Path) -> str:
    p = root / "src" / "VERSION"
    return p.read_text().strip() if p.exists() else "unknown"


def archive_run(root: Path, run_id: str) -> dict:
    src_dir = root / "results" / run_id
    rec_path = src_dir / "run_record.json"
    if not rec_path.exists():
        raise SystemExit(f"{src_dir} has no run_record.json (unfinished run?)")
    rec = json.loads(rec_path.read_text())
    dst = root / "archive" / run_id
    if dst.exists():
        raise SystemExit(f"{dst} exists already; not overwriting an archive")
    shutil.copytree(src_dir, dst / "results")
    snap = dst / "code"
    for d in ("src", "configs", "tests"):
        if (root / d).exists():
            shutil.copytree(root / d, snap / d, ignore=shutil.ignore_patterns("__pycache__"))
    nb = root / "notebooks"
    if nb.exists():
        shutil.copytree(nb, snap / "notebooks")
    row = {"run_id": run_id, "archived_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
           # Runs before run 8 did not record their code version; never guess it.
           "code_version": rec.get("code_version") or f"not recorded (snapshot is {_version(root)})",
           "condition_set": rec.get("condition_set"), "label_mode": rec.get("label_mode", "period"),
           "neural_methods": "+".join(rec.get("neural_methods") or []), "delays": rec.get("delays"),
           "realizations": rec.get("realizations"), "neural_realizations": rec.get("neural_realizations"),
           "eval_stride": rec.get("eval_stride"), "backend": rec.get("backend"),
           "pypots_version": rec.get("pypots_version")}
    if row["code_version"] != _version(root):
        print(f"NOTE {run_id}: produced by code {row['code_version']}; the code snapshot is {_version(root)}, "
              "so it is not the code that produced these results")
    idx = root / "archive" / "INDEX.csv"
    new = not idx.exists()
    with idx.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--run_id", default=None)
    a = ap.parse_args(argv)
    root = Path(a.root)
    if a.run_id:
        runs = [a.run_id]
    else:
        done = {p.name for p in (root / "archive").glob("*") if p.is_dir()}
        runs = sorted(p.name for p in (root / "results").glob("*")
                      if (p / "run_record.json").exists() and p.name not in done)
    for r in runs:
        row = archive_run(root, r)
        print(f"archived {r}: code {row['code_version']}, {row['condition_set']}, label {row['label_mode']}")
    if not runs:
        print("nothing new to archive")


if __name__ == "__main__":
    main()
