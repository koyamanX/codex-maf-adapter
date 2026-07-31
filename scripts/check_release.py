#!/usr/bin/env python3
"""Validate that a release tag matches the package version."""

from __future__ import annotations

import argparse
import re
import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VERSION_PATTERN = re.compile(r"(?:0|[1-9]\d*)(?:\.(?:0|[1-9]\d*)){2}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("tag", help="release tag in the form vX.Y.Z")
    args = parser.parse_args()

    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    if not VERSION_PATTERN.fullmatch(version):
        parser.error(f"project version is not a stable X.Y.Z version: {version!r}")
    expected = f"v{version}"
    if args.tag != expected:
        parser.error(f"release tag {args.tag!r} does not match project version {expected!r}")

    print(f"release version verified: {args.tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
