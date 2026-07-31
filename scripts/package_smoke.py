#!/usr/bin/env python3
"""Build and install the package in a disposable virtual environment."""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import tempfile
import venv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run(*command: str, cwd: Path = ROOT) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--wheelhouse",
        type=Path,
        help="install entirely from this pre-populated wheelhouse (--no-index)",
    )
    parser.add_argument(
        "--no-build",
        action="store_true",
        help="reuse an existing wheel in dist/",
    )
    args = parser.parse_args()

    if not args.no_build:
        if importlib.util.find_spec("build") is None:
            parser.error(
                "the 'build' package is required; install it with "
                "'python -m pip install \".[build]\"' or pass --no-build"
            )
        run(sys.executable, "-m", "build")

    wheels = sorted((ROOT / "dist").glob("codex_maf_adapter-*.whl"))
    if not wheels:
        parser.error("no wheel found in dist/; run without --no-build first")
    wheel = wheels[-1].resolve()

    with tempfile.TemporaryDirectory(prefix="codex-maf-smoke-") as tmp:
        environment = Path(tmp) / "venv"
        venv.EnvBuilder(with_pip=True).create(environment)
        python = environment / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        install = [str(python), "-m", "pip", "install"]
        if args.wheelhouse:
            install += ["--no-index", "--find-links", str(args.wheelhouse.resolve())]
        run(*install, str(wheel))
        run(
            str(python),
            "-c",
            (
                "from codex_maf_adapter import "
                "CodexOAuthCredential, CodexOAuthError, "
                "CodexSubscriptionChatClient; "
                "assert CodexOAuthCredential and CodexOAuthError and "
                "CodexSubscriptionChatClient"
            ),
        )

    print(f"package smoke test passed: {wheel.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
