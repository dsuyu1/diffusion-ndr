"""Turn an executed Colab notebook into a plain markdown record of a run.

    python -m src.notebook_record path/to/executed.ipynb --out records/run08.md \
        --title "Run 8: ..." --include nn8 cv_stress

Keeps, for every code cell whose source matches one of --include (all cells
if none given): the command, its printed output with progress noise removed
(per fold progress lines, PyPOTS banners and epoch logs, pip chatter), and the
text form of any displayed table. Images are skipped. The header records the
notebook file, its modification time, the code version and the check count
printed by the notebook, so the record says which code produced the numbers.
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

NOISE = [
    r"INFO L=\d+ fold ",                      # per fold progress
    r"\[INFO\]: Epoch \d+",                   # PyPOTS epoch losses (first and last kept)
    r"saving_path not given",
    r"absl::InitializeLog",
    r"^\s*[█╗╔║╚═╝ ]+$",                      # banners
    r"ai4ts v",
    r"━━━", r"Preparing metadata", r"Building wheel", r"eta \d+:\d+",
    r"PyPOTS Ecosystem", r"Wrote new configs",
    r"^\s*$",
]
_ansi = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_noise = re.compile("|".join(NOISE))
_epoch = re.compile(r"\[INFO\]: Epoch (\d+)")


def _clean(text: str, max_lines: int) -> str:
    lines, epochs = [], []
    for ln in _ansi.sub("", text).splitlines():
        if _epoch.search(ln):
            epochs.append(ln)
            continue
        if _noise.search(ln):
            continue
        if epochs:  # keep the first and last epoch of each training block
            lines += [epochs[0]] + ([epochs[-1]] if len(epochs) > 1 else [])
            epochs = []
        lines.append(ln.rstrip())
    if epochs:
        lines += [epochs[0]] + ([epochs[-1]] if len(epochs) > 1 else [])
    if len(lines) > max_lines:
        lines = lines[: max_lines // 2] + [f"... ({len(lines) - max_lines} lines cut) ..."] + lines[-max_lines // 2:]
    return "\n".join(lines)


def record(nb_path: Path, include: list[str], title: str, max_lines: int = 400) -> str:
    nb = json.loads(nb_path.read_text())
    all_text = "".join("".join(o.get("text", [])) for c in nb["cells"] for o in c.get("outputs", [])
                       if o.get("output_type") == "stream")
    ver = re.search(r"code version: (\S+)", all_text)
    checks = re.findall(r"(\d+/\d+) passed", all_text)
    mtime = datetime.fromtimestamp(nb_path.stat().st_mtime, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    out = [f"# {title}", "",
           f"- Source notebook: `{nb_path.name}` (file time {mtime})",
           f"- Code version printed by the notebook: {ver.group(1) if ver else 'not printed (before run 6)'}",
           f"- Correctness checks: {checks[-1] if checks else 'not run'}",
           f"- Cells included: {', '.join(include) if include else 'all'}", ""]
    for c in nb["cells"]:
        if c["cell_type"] != "code" or not c.get("outputs"):
            continue
        src = "".join(c["source"])
        if include and not any(k in src for k in include):
            continue
        out += ["## Cell", "", "```", src.strip(), "```", ""]
        for o in c["outputs"]:
            if o.get("output_type") == "stream":
                t = _clean("".join(o["text"]), max_lines)
                if t.strip():
                    out += ["```text", t, "```", ""]
            elif o.get("output_type") == "error":
                out += ["```text", f"ERROR {o.get('ename')}: {o.get('evalue')}", "```", ""]
            elif "data" in o and "text/plain" in o["data"] and "image/png" not in o["data"]:
                t = "".join(o["data"]["text/plain"])
                if not t.startswith("<IPython"):
                    out += ["```text", t.rstrip(), "```", ""]
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("notebook")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="Run record")
    ap.add_argument("--include", nargs="*", default=[], help="keep cells whose source contains any of these")
    ap.add_argument("--max_lines", type=int, default=400)
    a = ap.parse_args(argv)
    text = record(Path(a.notebook), a.include, a.title, a.max_lines)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text)
    print(f"wrote {a.out} ({len(text) // 1000} KB)")


if __name__ == "__main__":
    main()
