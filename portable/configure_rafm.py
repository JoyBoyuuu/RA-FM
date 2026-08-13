#!/usr/bin/env python3
"""Materialize the portable Slurm templates for one cluster."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


TEXT_SUFFIXES = {".py", ".sh", ".sbatch", ".md", ".json", ".yaml", ".yml"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replace RA-FM cluster placeholders in-place."
    )
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--account", required=True)
    parser.add_argument("--partition-32gpu", required=True)
    parser.add_argument(
        "--exclude-nodes",
        default="",
        help="Comma-separated Slurm nodes to exclude; omit to remove the directive.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.project_root.expanduser().resolve()
    work = args.work_root.expanduser().resolve()
    python = Path(args.python).expanduser().resolve()
    configurator = Path(__file__).resolve()
    if not (root / "experiments" / "iatcfm").is_dir():
        raise SystemExit(f"not an RA-FM checkout: {root}")
    if not python.is_file() or not os.access(python, os.X_OK):
        raise SystemExit(f"Python is not executable: {python}")

    replacements = {
        "__RAFM_PROJECT__": str(root),
        "__RAFM_WORK__": str(work),
        "__RAFM_PYTHON__": str(python),
        "__SLURM_ACCOUNT__": args.account,
        "__SLURM_32GPU_PARTITION__": args.partition_32gpu,
        "__SLURM_EXCLUDE_NODES__": args.exclude_nodes,
    }
    changed = 0
    for path in sorted(root.rglob("*")):
        if (
            path.resolve() == configurator
            or ".git" in path.parts
            or not path.is_file()
            or path.suffix not in TEXT_SUFFIXES
        ):
            continue
        try:
            original = path.read_text()
        except UnicodeDecodeError:
            continue
        updated = original
        for source, target in replacements.items():
            updated = updated.replace(source, target)
        if not args.exclude_nodes:
            updated = "\n".join(
                line for line in updated.split("\n") if line != "#SBATCH --exclude="
            )
        if updated != original:
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(updated)
            temporary.chmod(path.stat().st_mode)
            temporary.replace(path)
            changed += 1

    unresolved = []
    for path in sorted(root.rglob("*")):
        if (
            path.resolve() == configurator
            or ".git" in path.parts
            or not path.is_file()
            or path.suffix not in TEXT_SUFFIXES
        ):
            continue
        try:
            text = path.read_text()
        except UnicodeDecodeError:
            continue
        if "__RAFM_" in text or "__SLURM_" in text:
            unresolved.append(str(path.relative_to(root)))
    if unresolved:
        raise SystemExit("unresolved placeholders: " + ", ".join(unresolved))
    print(f"Configured {changed} files under {root}")


if __name__ == "__main__":
    main()
