"""Small, offline checks of the Colab controller's ZIP boundary."""
from __future__ import annotations

import ast
import hashlib
import json
import shutil
import stat
import tempfile
import types
import unittest
import zipfile
from pathlib import Path, PurePosixPath

from colab import build_notebook


REQUIRED_STUBS = {
    "pyproject.toml", "uv.lock", "pipeline/orchestrator.py",
    "pipeline/execution/__main__.py", "pipeline/gates/run_all.py",
    "data/processed/counts_raw_n800.parquet",
    "data/processed/gene_meta_n800.parquet",
    "data/processed/labels_n800.parquet",
    "data/processed/sample_meta_final.parquet",
}


def _extract_cell() -> str:
    return next(
        "".join(cell["source"])
        for cell in build_notebook.CELLS
        if cell["cell_type"] == "code" and "bundle_sha256 = sha256_file" in "".join(cell["source"])
    )


def _write_zip(path: Path, name: str, payload: bytes, *, corrupt_hash: bool = False) -> None:
    contents = {required: required.encode("utf-8") for required in REQUIRED_STUBS}
    contents[name] = payload
    records = [
        {
            "path": filename,
            "sha256": "0" * 64 if corrupt_hash and filename == name
            else hashlib.sha256(data).hexdigest(),
            "size": len(data),
        }
        for filename, data in sorted(contents.items())
    ]
    manifest = {
        "bundle_version": 2,
        "runtime_target": "CPU",
        "results_included": False,
        "cache_included": False,
        "files": records,
    }
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("bundle_manifest.json", json.dumps(manifest))
        for filename, data in contents.items():
            archive.writestr(filename, data)


def _execute_extraction(zip_path: Path, content_root: Path) -> dict:
    scope = {
        "hashlib": hashlib, "json": json, "shutil": shutil, "stat": stat,
        "zipfile": zipfile, "Path": Path, "PurePosixPath": PurePosixPath,
        "BUNDLE_PATH": zip_path, "CONTENT_ROOT": content_root,
    }
    exec(compile(_extract_cell(), "<colab-bundle-cell>", "exec"), scope)
    return scope


class ColabNotebookContractTests(unittest.TestCase):
    def test_notebook_is_valid_python_and_synced(self) -> None:
        self.assertEqual(build_notebook.NOTEBOOK.read_bytes(), build_notebook.notebook_bytes())
        notebook = json.loads(build_notebook.NOTEBOOK.read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))
                for statement in ast.parse("".join(cell["source"])).body:
                    if (isinstance(statement, ast.Assign)
                            and any(isinstance(target, ast.Name) and target.id == "verify_code"
                                    for target in statement.targets)):
                        ast.parse(ast.literal_eval(statement.value))

    def test_checked_bundle_extracts_and_reuses_only_verified_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            zip_path = root / "bundle.zip"
            _write_zip(zip_path, "pipeline/config.py", b"sample code\n")
            first = _execute_extraction(zip_path, root / "content")
            extracted = first["PROJECT_DIR"] / "pipeline" / "config.py"
            self.assertEqual(extracted.read_bytes(), b"sample code\n")
            second = _execute_extraction(zip_path, root / "content")
            self.assertEqual(first["PROJECT_DIR"], second["PROJECT_DIR"])
            extracted.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Folder kerja rusak"):
                _execute_extraction(zip_path, root / "content")

    def test_traversal_and_bad_hash_are_rejected_before_extraction(self) -> None:
        for name, corrupt in (("../escape.py", False), ("pipeline/config.py", True),
                              ("results/old_scores.jsonl", False)):
            with self.subTest(name=name, corrupt=corrupt), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                zip_path = root / "bundle.zip"
                _write_zip(zip_path, name, b"data", corrupt_hash=corrupt)
                with self.assertRaises(ValueError):
                    _execute_extraction(zip_path, root / "content")
                self.assertFalse((root / "content").exists())

    def test_current_gate_evidence_reuses_proof_and_verifies_checkpoint(self) -> None:
        gate_source = next(
            "".join(cell["source"]) for cell in build_notebook.CELLS
            if cell["cell_type"] == "code" and "RERUN_GATES = False" in "".join(cell["source"])
        )
        hard = {
            "G-smoke", "G-transform", "G-label-acak", "G-cache-versi",
            "G-cache-jumlah-DE", "G-cache-jumlah-partisi", "G-benchmark",
        }
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            run_dir.mkdir()
            run_id = "a" * 20
            session = "gate-session"
            (run_dir / "gate_report.json").write_text(json.dumps({
                "run_fingerprint": run_id,
                "gate_session_id": session,
                "gates": {name: {
                    "lulus": True, "run_fingerprint": run_id, "gate_session_id": session,
                } for name in hard},
                "ringkasan": {
                    "run_fingerprint": run_id, "gate_session_id": session,
                    "fase_8_diizinkan": True, "semua_gerbang_keras_lulus": True,
                    "per_gerbang_keras": dict.fromkeys(hard, True),
                },
            }), encoding="utf-8")
            expected_generation = str(Path(temporary) / "generation_1")
            operations: list[str] = []

            def fake_uv_json(*arguments: str, environment: dict[str, str]) -> dict:
                if "lock-status" in arguments:
                    operations.append("lock")
                    return {"active": False}
                if "publish" in arguments:
                    operations.append("publish")
                    return {"generation": expected_generation}
                if "-c" in arguments:
                    operations.append("verify")
                    return {"generation": expected_generation}
                raise AssertionError(arguments)

            def fail_paid_gate(*_args: object, **_kwargs: object) -> None:
                raise AssertionError("paid gate invoked")

            scope = {
                "RUN_DIR": run_dir, "RUN_ID": run_id, "SNAPSHOT_ROOT": Path(temporary),
                "PROJECT_DIR": Path(temporary),
                "RUN_ENV": {}, "json": json, "Path": Path,
                "uv_json": fake_uv_json,
                "subprocess": types.SimpleNamespace(run=fail_paid_gate),
            }
            exec(compile(gate_source, "<colab-gate-cell>", "exec"), scope)
            self.assertEqual(operations, ["lock", "publish", "verify"])
            report_path = run_dir / "gate_report.json"
            stale = json.loads(report_path.read_text(encoding="utf-8"))
            stale["gates"]["G-smoke"]["run_fingerprint"] = "other-run"
            report_path.write_text(json.dumps(stale), encoding="utf-8")
            operations.clear()
            with self.assertRaisesRegex(AssertionError, "paid gate invoked"):
                exec(compile(gate_source, "<colab-gate-cell>", "exec"), scope)
            self.assertEqual(operations, ["lock"])


if __name__ == "__main__":
    unittest.main()
