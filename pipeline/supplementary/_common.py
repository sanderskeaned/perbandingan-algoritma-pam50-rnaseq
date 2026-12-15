"""Small shared helpers for append-only, explicitly scoped sensitivity runs."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def new_output_dir(results_root: Path, analysis_name: str) -> Path:
    """Keep every invocation; never erase an earlier scratch run or summary."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = results_root / "sensitivity" / analysis_name / f"{stamp}-{uuid4().hex[:8]}"
    out.mkdir(parents=True, exist_ok=False)
    return out


def partition_record(train_ids, test_ids=None) -> dict:
    """Describe the one fixed outer partition without repeating 800 IDs."""
    def digest(ids) -> str:
        payload = json.dumps([str(value) for value in ids], ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    result = {"repeat": 0, "outer_fold": 0, "n_train": len(train_ids),
              "train_ids_sha256": digest(train_ids)}
    if test_ids is not None:
        result.update(n_test=len(test_ids), test_ids_sha256=digest(test_ids))
    return result


def write_summary(out_dir: Path, summary: dict) -> Path:
    """Write only into the newly created invocation directory."""
    path = out_dir / "summary.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False, default=str)
    return path
