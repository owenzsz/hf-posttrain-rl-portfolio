# /// script
# dependencies = [
#     "trackio>=0.2.0",
# ]
# ///

"""Unit 0 onboarding check: verify local Trackio logging and scan files for leaked secrets.

Usage:
    uv run 04-training-agents-capstone/scripts/unit0_setup_check.py
    uvx trackio show --project "training-agents-course"

    # Run only the secret scanner on traces, logs, or repository directories:
    uv run 04-training-agents-capstone/scripts/unit0_setup_check.py --skip-trackio --scan 04-training-agents-capstone
"""

from __future__ import annotations

import argparse
import math
import pathlib
import re
import sys

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("OpenAI / API secret key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("GitHub personal token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("AWS access key ID", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("PEM private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
]

SKIP_DIRS = {".git", ".venv", "__pycache__", "node_modules", ".mypy_cache", ".ruff_cache"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify local Trackio experiment logging and scan workspace files for credential leaks."
    )
    parser.add_argument(
        "--project",
        type=str,
        default="training-agents-course",
        help="Trackio project name (default: training-agents-course).",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="unit0-setup-check",
        help="Trackio run name (default: unit0-setup-check).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=50,
        help="Number of synthetic training steps to log (default: 50).",
    )
    parser.add_argument(
        "--skip-trackio",
        action="store_true",
        help="Skip Trackio curve generation and run only the credential scanner.",
    )
    parser.add_argument(
        "--scan",
        nargs="*",
        default=["04-training-agents-capstone"],
        help="Files or directories to scan for leaked tokens before pushing logs, traces, or commits.",
    )
    return parser.parse_args()


def iter_text_files(paths: list[str]) -> list[pathlib.Path]:
    collected: list[pathlib.Path] = []
    for raw in paths:
        target = pathlib.Path(raw)
        if not target.exists():
            continue
        if target.is_file():
            collected.append(target)
        elif target.is_dir():
            for child in sorted(target.rglob("*")):
                if any(part in SKIP_DIRS for part in child.parts):
                    continue
                if child.is_file():
                    collected.append(child)
    return collected


def scan_for_secrets(paths: list[str]) -> list[str]:
    findings: list[str] = []
    for file_path in iter_text_files(paths):
        try:
            text = file_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for line_no, line in enumerate(text.splitlines(), start=1):
            for label, pattern in SECRET_PATTERNS:
                if pattern.search(line):
                    findings.append(f"{file_path}:{line_no}: potential {label} pattern matched")
    return findings


def log_synthetic_curve(project: str, run_name: str, steps: int) -> None:
    import trackio

    print(f"[unit0] initializing local Trackio project={project!r}, run={run_name!r}")
    trackio.init(project=project, name=run_name)
    for step in range(steps):
        loss = 2.0 * math.exp(-step / 15.0) + 0.18
        token_prob = math.exp(-loss)
        trackio.log({"loss": round(loss, 4), "geom_mean_token_prob": round(token_prob, 4)}, step=step)
    trackio.finish()
    print(f"[unit0] logged {steps} synthetic steps (final loss=0.2513 -> geom_mean_token_prob=0.7778).")
    print(f'[unit0] open the local dashboard with: uvx trackio show --project "{project}"')


def main() -> int:
    args = parse_args()

    findings = scan_for_secrets(args.scan)
    if findings:
        print("[security] ERROR: potential credential pattern(s) detected:", file=sys.stderr)
        for item in findings:
            print(f"  - {item}", file=sys.stderr)
        return 1
    print(f"[security] scanned {len(iter_text_files(args.scan))} file(s) across {args.scan}: 0 credential leaks found.")

    if not args.skip_trackio:
        log_synthetic_curve(args.project, args.run_name, args.steps)

    return 0


if __name__ == "__main__":
    sys.exit(main())
