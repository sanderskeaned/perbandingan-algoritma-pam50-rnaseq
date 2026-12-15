"""Small JSON CLI for Colab's notebook controller."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import (
    latest_valid_generation, publish_snapshot, restore_snapshot, run_is_locked,
    status_summary,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run status and checkpoint operations")
    sub = parser.add_subparsers(dest="command", required=True)
    status = sub.add_parser("status")
    status.add_argument("--run-dir", type=Path, required=True)
    lock = sub.add_parser("lock-status")
    lock.add_argument("--run-dir", type=Path, required=True)
    publish = sub.add_parser("publish")
    publish.add_argument("--run-dir", type=Path, required=True)
    publish.add_argument("--snapshot-root", type=Path, required=True)
    restore = sub.add_parser("restore")
    restore.add_argument("--snapshot-root", type=Path, required=True)
    restore.add_argument("--run-id", required=True)
    restore.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "status":
            result = status_summary(run_dir=args.run_dir)
        elif args.command == "lock-status":
            result = {"run_dir": str(args.run_dir), "active": run_is_locked(args.run_dir)}
        elif args.command == "publish":
            result = {"generation": str(publish_snapshot(args.run_dir, args.snapshot_root))}
        else:
            result = {"restored": str(restore_snapshot(args.snapshot_root, args.run_id, args.destination))}
    except (OSError, ValueError, RuntimeError) as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
