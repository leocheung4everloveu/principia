"""Unified command-line interface for discovering and executing Principia units."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _repo_root() -> Path:
    # Works for editable installs inside <repo>/src/principia/cli.py
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "tracks").is_dir():
        return candidate
    cwd = Path.cwd()
    if (cwd / "tracks").is_dir():
        return cwd
    raise FileNotFoundError("Could not locate 'tracks/' directory from package root or CWD.")


def discover_units(root: Path) -> Dict[str, Path]:
    """Map canonical unit IDs (e.g. 'T00/001') to their filesystem directories."""
    tracks_dir = root / "tracks"
    units: Dict[str, Path] = {}
    for track_dir in sorted(tracks_dir.iterdir()):
        if not track_dir.is_dir() or "_" not in track_dir.name:
            continue
        track_prefix = track_dir.name.split("_", 1)[0]
        for unit_dir in sorted(track_dir.iterdir()):
            if not unit_dir.is_dir() or "_" not in unit_dir.name:
                continue
            unit_num = unit_dir.name.split("_", 1)[0]
            units[f"{track_prefix}/{unit_num}"] = unit_dir
    return units


def cmd_list(root: Path) -> int:
    units = discover_units(root)
    print(f"{'Unit ID':<10} | {'Directory':<46} | {'Tier 1':<6} | {'Tier 2':<6}")
    print("-" * 78)
    for uid, path in units.items():
        t1 = "yes" if (path / "pure_python_labs.py").is_file() else "no"
        t2 = "yes" if (path / "pytorch_replication.py").is_file() else "no"
        rel = str(path.relative_to(root))
        print(f"{uid:<10} | {rel:<46} | {t1:<6} | {t2:<6}")
    return 0


def cmd_run(root: Path, unit_id: str, tier: str) -> int:
    units = discover_units(root)
    if unit_id not in units:
        available = ", ".join(units.keys())
        print(f"Unknown unit '{unit_id}'. Available units: {available}", file=sys.stderr)
        return 2
    unit_dir = units[unit_id]
    scripts: List[Tuple[str, Path]] = []
    if tier in ("1", "all"):
        scripts.append(("Tier 1 (Pure Python)", unit_dir / "pure_python_labs.py"))
    if tier in ("2", "all"):
        scripts.append(("Tier 2 (PyTorch)", unit_dir / "pytorch_replication.py"))
    for label, script in scripts:
        if not script.is_file():
            print(f"Missing {label} script: {script}", file=sys.stderr)
            return 1
        print(f"\n==> Running {unit_id} [{label}]: {script.relative_to(root)}")
        res = subprocess.run([sys.executable, str(script)], cwd=str(root))
        if res.returncode != 0:
            return res.returncode
    return 0


def cmd_verify(root: Path, unit_id: Optional[str] = None) -> int:
    cmd = [sys.executable, "-m", "pytest", "-v"]
    if unit_id is not None:
        units = discover_units(root)
        if unit_id not in units:
            print(f"Unknown unit '{unit_id}'.", file=sys.stderr)
            return 2
        cmd.append(str(units[unit_id]))
    return subprocess.run(cmd, cwd=str(root)).returncode


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="principia",
        description="First-principles LLM paper replications, numerical primitives, and verification suite.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List all available replication units.")

    p_run = sub.add_parser("run", help="Run a replication unit (Tier 1, Tier 2, or both).")
    p_run.add_argument("unit", help="Unit identifier, e.g., T00/001")
    p_run.add_argument("--tier", choices=("1", "2", "all"), default="all", help="Execution tier (default: all)")

    p_ver = sub.add_parser("verify", help="Run pytest verification suite (all or a specific unit).")
    p_ver.add_argument("unit", nargs="?", default=None, help="Optional unit identifier, e.g., T00/002")

    args = parser.parse_args(argv)
    root = _repo_root()
    if args.command == "list":
        return cmd_list(root)
    if args.command == "run":
        return cmd_run(root, args.unit, args.tier)
    if args.command == "verify":
        return cmd_verify(root, args.unit)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
