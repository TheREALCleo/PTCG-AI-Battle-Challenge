#!/usr/bin/env python3
"""Assemble a submission archive with the cg SDK bundled, then verify it.

    python3 tools/build_submission.py agents/dragapult-finalv2 \
        --sdk /path/to/uploaded/sample_submission

The runtime does NOT provide the cg package. A submission whose main.py does
`from cg.api import ...` fails at import with ModuleNotFoundError and both
agents are marked ERROR before a single card is played. The SDK must be copied
into the archive every time, and it is never committed to this repo, so this
script is the only correct way to build.

--sdk accepts either the cg directory itself or a directory containing one.
"""

import argparse
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def find_cg(sdk: Path) -> Path:
    if (sdk / "api.py").is_file() and sdk.name == "cg":
        return sdk
    candidate = sdk / "cg"
    if (candidate / "api.py").is_file():
        return candidate
    matches = [p.parent for p in sdk.rglob("cg/api.py")]
    if matches:
        return matches[0]
    raise SystemExit(f"no cg package with api.py found under {sdk}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("agent_dir", type=Path, help="folder holding main.py and deck.csv")
    ap.add_argument("--sdk", type=Path, required=True, help="uploaded cg/ or the folder containing it")
    ap.add_argument("-o", "--output", type=Path, help="archive path (default: <agent_dir>/submission.tar.gz)")
    args = ap.parse_args()

    agent_dir = args.agent_dir
    for required in ("main.py", "deck.csv"):
        if not (agent_dir / required).is_file():
            raise SystemExit(f"{agent_dir / required} not found")

    cg = find_cg(args.sdk)
    output = args.output or (agent_dir / "submission.tar.gz")

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "submission"
        # Copy the whole agent directory, not just main.py and deck.csv. Agents
        # split across modules or shipping model weights lose them otherwise, and
        # the failure only shows up at runtime as an unbundled import.
        shutil.copytree(agent_dir, stage,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.tar.gz",
                                                      "README.md", ".git"))
        if (stage / "cg").exists():
            shutil.rmtree(stage / "cg")  # always take the SDK from --sdk, never a stale copy
        shutil.copytree(cg, stage / "cg", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

        output.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(output, "w:gz") as tar:
            for item in sorted(stage.rglob("*")):
                if item.is_file():
                    tar.add(item, arcname=str(item.relative_to(stage)))

    print(f"cg SDK   : {cg}")
    print(f"archive  : {output.resolve()}  ({output.stat().st_size / 1024 / 1024:.1f} MiB)")
    print()
    return subprocess.call([sys.executable, str(HERE / "check_submission.py"), str(output)])


if __name__ == "__main__":
    raise SystemExit(main())
