#!/usr/bin/env python
"""Run the official textlesslib TWIST generation entrypoint with compatibility patches."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

for _name, _value in (
    ("bool", bool),
    ("int", int),
    ("float", float),
    ("complex", complex),
    ("object", object),
):
    if not hasattr(np, _name):
        setattr(np, _name, _value)


def main() -> None:
    textless_root = Path("__RAFM_WORK__/external/textlesslib")
    twist_dir = textless_root / "examples" / "twist"
    for path in (textless_root, twist_dir):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    from twist_generation import cli_main  # type: ignore

    cli_main()


if __name__ == "__main__":
    main()
