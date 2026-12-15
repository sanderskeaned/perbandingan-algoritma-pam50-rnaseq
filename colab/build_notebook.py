"""Build the Colab controller notebook from reviewable Python/Markdown cells.

Run ``python colab/build_notebook.py`` after editing a cell.  ``--check``
verifies that the committed notebook and this source still agree.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


NOTEBOOK = Path(__file__).with_name("Skripsi_PAM50_Colab.ipynb")


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.strip().splitlines(keepends=True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
        "source": source.strip().splitlines(keepends=True),
    }


CELLS = [
    markdown("""
# Implementasi PAM50 di Google Colab — CPU

Notebook ini menjalankan protokol utama **R=3, 5 outer fold, 32 kombinasi per fold**. TPU belum didukung pipeline ini dan dievaluasi terpisah. Pilih **Runtime → Change runtime type → Hardware accelerator: None**. Penggunaan Colab Pay As You Go dan gerbang benchmark dapat menghabiskan Compute Unit; notebook ini tidak memulai komputasi utama otomatis.

Urutan: pasang Drive → buka bundel tervalidasi → pasang versi dependensi terkunci → tentukan identitas run → pulihkan checkpoint bila ada → jalankan gerbang wajib → mulai orkestrator → pantau status → buat laporan. `results_final_colab` lama (R=1) tetap arsip historis dan tidak diimpor.

Satu `run_id` memuat hash kode, input, konfigurasi, dan split. Resume hanya menerima sel dengan commit serta checksum sah. `scores.jsonl` adalah ringkasan turunan, bukan sumber keputusan resume. Sebelum menjalankan notebook berbayar, baca [README_COLAB.md](README_COLAB.md) di paket sumber.
"""),
    markdown("""
## 1. Pastikan runtime CPU dan siapkan lingkungan

Sel ini berhenti pada runtime GPU/TPU. Jumlah worker PyDESeq2 disesuaikan dengan CPU yang dialokasikan; jumlah pengulangan penelitian tidak berubah otomatis.
"""),
    code("""
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
import uuid
import zipfile
from pathlib import Path, PurePosixPath

try:
    from google.colab import drive
except ImportError as exc:
    raise RuntimeError("Notebook ini khusus Google Colab. Gunakan CLI proyek untuk eksekusi lokal.") from exc

if any(os.environ.get(name) for name in (
    "COLAB_TPU_ADDR", "TPU_NAME", "TPU_WORKER_ID", "XRT_TPU_CONFIG",
)):
    raise RuntimeError("Runtime TPU terdeteksi. Pilih Hardware accelerator: None.")
if shutil.which("nvidia-smi"):
    gpu = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=15)
    if gpu.returncode == 0 and gpu.stdout.strip():
        raise RuntimeError("Runtime GPU terdeteksi. Pilih Hardware accelerator: None.")

cpu_count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
workers = max(1, min(4, cpu_count - 1))
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["SKRIPSI_PYDESEQ2_N_CPUS"] = str(workers)
CONTENT_ROOT = Path("/content")
print(f"Colab CPU: {cpu_count} core tersedia; PyDESeq2 worker={workers}.")
"""),
    markdown("""
## 2. Pasang Drive dan pilih bundel

Di komputer asal, jalankan `./pack_for_transfer.ps1 -UntukColab`, lalu unggah ZIP bernama `bundel_colab-*.zip` ke folder `MyDrive/skripsi_colab_v2/bundles/`. Set `BUNDLE_FILENAME` bila lebih dari satu ZIP ada. Notebook tidak pernah memilih versi terbaru secara diam-diam.
"""),
    code("""
drive.mount("/content/drive")
DRIVE_HOME = Path("/content/drive/MyDrive/skripsi_colab_v2")
BUNDLE_DIR = DRIVE_HOME / "bundles"
SNAPSHOT_ROOT = DRIVE_HOME / "snapshots"
for folder in (BUNDLE_DIR, SNAPSHOT_ROOT):
    folder.mkdir(parents=True, exist_ok=True)

BUNDLE_FILENAME = ""  # Isi nama ZIP persis bila ada lebih dari satu bundel.
candidates = sorted(BUNDLE_DIR.glob("bundel_colab-*.zip"))
if BUNDLE_FILENAME:
    BUNDLE_PATH = BUNDLE_DIR / BUNDLE_FILENAME
elif len(candidates) == 1:
    BUNDLE_PATH = candidates[0]
else:
    raise RuntimeError(
        f"Pilih BUNDLE_FILENAME (ditemukan {len(candidates)} ZIP): "
        + ", ".join(path.name for path in candidates)
    )
if not BUNDLE_PATH.is_file():
    raise FileNotFoundError(BUNDLE_PATH)
print(f"Bundel yang dipilih: {BUNDLE_PATH}")
"""),
    markdown("""
## 3. Periksa ZIP dan ekstrak secara aman ke disk lokal

Semua entri ZIP dan SHA-256 diverifikasi sebelum dipakai. Folder kerja diberi nama berdasarkan hash bundel. Folder yang sudah ada hanya dipakai ulang bila penanda dan setiap berkasnya masih cocok; folder ekstraksi parsial tidak dihapus atau dipakai.
"""),
    code("""
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


bundle_sha256 = sha256_file(BUNDLE_PATH)
PROJECT_DIR = CONTENT_ROOT / f"skripsi-pam50-{bundle_sha256[:12]}"
MARKER = PROJECT_DIR / ".bundle.sha256"
with zipfile.ZipFile(BUNDLE_PATH) as archive:
    entries = archive.infolist()
    names = [entry.filename for entry in entries]
    if len(names) != len(set(names)) or "bundle_manifest.json" not in names:
        raise ValueError("ZIP memiliki nama duplikat atau tanpa manifest")
    for entry in entries:
        path = PurePosixPath(entry.filename)
        mode = entry.external_attr >> 16
        if (entry.is_dir() or entry.filename.startswith("/") or "\\\\" in entry.filename
                or ":" in entry.filename
                or not path.parts or path.as_posix() != entry.filename
                or any(part in ("", ".", "..") for part in entry.filename.split("/"))
                or stat.S_IFMT(mode) == stat.S_IFLNK):
            raise ValueError(f"Entri ZIP tidak aman: {entry.filename}")
    manifest = json.loads(archive.read("bundle_manifest.json"))
    if (manifest.get("bundle_version") != 2 or manifest.get("runtime_target") != "CPU"
            or manifest.get("results_included") is not False
            or manifest.get("cache_included") is not False):
        raise ValueError("Kontrak bundel bukan paket Colab CPU v2 yang bersih")
    records = manifest.get("files", [])
    file_records = {record["path"]: record for record in records}
    if len(file_records) != len(records) or set(names) != set(file_records) | {"bundle_manifest.json"}:
        raise ValueError("Daftar berkas ZIP tidak sama dengan manifest")
    required = {
        "pyproject.toml", "uv.lock", "pipeline/orchestrator.py",
        "pipeline/execution/__main__.py", "pipeline/gates/run_all.py",
        "data/processed/counts_raw_n800.parquet",
        "data/processed/gene_meta_n800.parquet",
        "data/processed/labels_n800.parquet",
        "data/processed/sample_meta_final.parquet",
    }
    if not required.issubset(file_records):
        raise ValueError(f"Bundel kurang berkas wajib: {sorted(required - set(file_records))}")
    forbidden = ("results/", "results_final_colab/", ".cache/", "data/raw/")
    if any(name.startswith(forbidden) for name in file_records):
        raise ValueError("Bundel memuat hasil/cache/data mentah yang dilarang")
    for name, record in file_records.items():
        digest = hashlib.sha256()
        size = 0
        with archive.open(name) as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
                size += len(chunk)
        if digest.hexdigest() != record["sha256"] or size != record["size"]:
            raise ValueError(f"Hash/ukuran bundel tidak cocok: {name}")

    if PROJECT_DIR.exists():
        if not MARKER.is_file() or MARKER.read_text(encoding="utf-8").strip() != bundle_sha256:
            raise RuntimeError(f"Folder kerja belum lengkap atau beda bundel: {PROJECT_DIR}. Mulai runtime baru.")
    else:
        PROJECT_DIR.mkdir(parents=True, exist_ok=False)
        for name in names:
            destination = PROJECT_DIR.joinpath(*PurePosixPath(name).parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as source, destination.open("xb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
        MARKER.write_text(bundle_sha256 + "\\n", encoding="utf-8")

for name, record in file_records.items():
    path = PROJECT_DIR.joinpath(*PurePosixPath(name).parts)
    if not path.is_file() or path.stat().st_size != record["size"] or sha256_file(path) != record["sha256"]:
        raise ValueError(f"Folder kerja rusak: {path}")
print(f"Bundel tervalidasi: {PROJECT_DIR} ({len(file_records)} berkas)")
"""),
    markdown("""
## 4. Pasang dependensi dari `uv.lock`

Kode berat berjalan pada Python 3.12 dalam `.venv` lokal Colab. Jangan menjalankan `pip install` paket penelitian secara terpisah setelah sel ini; perubahan lingkungan dapat merusak kesetaraan antar sesi.
"""),
    code("""
if shutil.which("uv") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "uv"], check=True)
if shutil.which("uv") is None:
    raise RuntimeError("Instalasi uv gagal; restart runtime dan periksa koneksi jaringan.")

subprocess.run(["uv", "python", "install", "3.12"], cwd=PROJECT_DIR, check=True)
subprocess.run(["uv", "sync", "--frozen"], cwd=PROJECT_DIR, check=True)
print(subprocess.run(["uv", "--version"], capture_output=True, text=True, check=True).stdout.strip())
"""),
    markdown("""
## 5. Tentukan target R dan identitas run

Target proposal adalah **R=3**. Mengubah R menghasilkan run berbeda dan memerlukan gerbang baru; notebook tidak mengurangi R berdasarkan estimasi waktu. Sel prajalankan membaca data dan split, tetapi tidak memasang model. Setelah itu notebook hanya memulihkan checkpoint yang hash-nya cocok untuk `run_id` ini.
"""),
    code("""
N_REPEATS = 3
if N_REPEATS != 3:
    raise ValueError("Protokol utama memerlukan R=3. Eksperimen kelayakan harus dipisah secara eksplisit.")
RESULTS_ROOT = PROJECT_DIR / "results"
PROBE_ROOT = PROJECT_DIR / "preflight_only"

BASE_ENV = os.environ.copy()
BASE_ENV["SKRIPSI_CACHE_DIR"] = str(PROJECT_DIR / ".cache" / "preflight")
BASE_ENV["SKRIPSI_RESULTS_DIR"] = str(PROBE_ROOT)
BASE_ENV["PYTHONUNBUFFERED"] = "1"


def uv_json(*arguments: str, environment: dict[str, str]) -> dict:
    completed = subprocess.run(
        ["uv", "run", "--frozen", "python", *map(str, arguments)],
        cwd=PROJECT_DIR, env=environment, capture_output=True, text=True,
    )
    if completed.returncode != 0:
        print(completed.stdout[-3000:])
        print(completed.stderr[-6000:])
        raise RuntimeError(f"Perintah gagal dengan kode {completed.returncode}: {arguments}")
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"Perintah tidak mengembalikan JSON: {arguments}")
    return json.loads(lines[-1])


preflight = uv_json(
    "-m", "pipeline.orchestrator", "--preflight", "--n-repeats", str(N_REPEATS),
    "--results-dir", str(PROBE_ROOT), environment=BASE_ENV,
)
RUN_ID = preflight["run_id"]
if not re.fullmatch(r"[0-9a-f]{20}", RUN_ID):
    raise ValueError(f"run_id tidak sah: {RUN_ID}")
RUN_DIR = RESULTS_ROOT / "runs" / RUN_ID
print(f"Identitas protokol: {RUN_ID}")
print(f"Folder lokal: {RUN_DIR}")
"""),
    markdown("""
## 6. Pulihkan checkpoint Drive bila ada

Restore membuat folder run baru; tidak pernah menggabungkan atau menimpa hasil lokal. Jika ada checkpoint tetapi seluruh generasinya gagal diverifikasi, sel berhenti untuk mencegah dimulainya run baru yang kehilangan progres. Setelah restore, preflight ulang memeriksa kecocokan manifest dengan bundel saat ini.
"""),
    code("""
RUN_ENV = BASE_ENV.copy()
RUN_ENV["SKRIPSI_RESULTS_DIR"] = str(RUN_DIR)
RUN_ENV["SKRIPSI_CACHE_DIR"] = str(PROJECT_DIR / ".cache" / RUN_ID)
RUN_ENV["SKRIPSI_SNAPSHOT_ROOT"] = str(SNAPSHOT_ROOT)

if not RUN_DIR.exists():
    generation_root = SNAPSHOT_ROOT / RUN_ID / "generations"
    if generation_root.exists():
        restored = uv_json(
            "-m", "pipeline.execution", "restore", "--snapshot-root", str(SNAPSHOT_ROOT),
            "--run-id", RUN_ID, "--destination", str(RUN_DIR), environment=RUN_ENV,
        )
        print(f"Checkpoint dipulihkan: {restored['restored']}")
    else:
        print("Belum ada checkpoint; run baru akan dibuat.")
else:
    print("Run lokal sudah ada; akan diverifikasi tanpa menimpa.")

actual = uv_json(
    "-m", "pipeline.orchestrator", "--preflight", "--n-repeats", str(N_REPEATS),
    "--results-dir", str(RESULTS_ROOT), environment=RUN_ENV,
)
if actual["run_id"] != RUN_ID or Path(actual["run_dir"]).resolve() != RUN_DIR.resolve():
    raise RuntimeError("Identitas run lokal tidak cocok dengan preflight")
initial = uv_json("-m", "pipeline.execution", "status", "--run-dir", str(RUN_DIR), environment=RUN_ENV)
if initial["invalid_attempts"]:
    raise RuntimeError(f"Attempt tidak valid: {initial['invalid_attempts'][:3]}")
print({key: initial[key] for key in ("expected", "succeeded", "failed", "pending", "local_complete")})
if initial.get("interrupted_attempts"):
    print(f"Staging terputus yang tetap disimpan untuk audit: {len(initial['interrupted_attempts'])}")
"""),
    markdown("""
## 7. Gerbang wajib sebelum komputasi utama

Delapan gerbang, termasuk benchmark **satu outer fold penuh berisi 32 kombinasi**, dapat berjalan lama dan memakai CU. Bukti lulus yang tersimpan di checkpoint dipakai ulang hanya jika terikat pada `run_id` yang sama. Set `RERUN_GATES=True` untuk mengulang seluruh gerbang pada lingkungan baru bila diinginkan. Kegagalan gerbang menghentikan Fase 8.
"""),
    code("""
RERUN_GATES = False


def gate_passes() -> bool:
    path = RUN_DIR / "gate_report.json"
    if not path.is_file():
        return False
    report = json.loads(path.read_text(encoding="utf-8"))
    summary = report.get("ringkasan", {})
    expected_hard = {
        "G-smoke", "G-transform", "G-label-acak", "G-cache-versi",
        "G-cache-jumlah-DE", "G-cache-jumlah-partisi", "G-benchmark",
    }
    hard = summary.get("per_gerbang_keras", {})
    session = report.get("gate_session_id")
    return (
        report.get("run_fingerprint") == RUN_ID
        and summary.get("run_fingerprint") == RUN_ID
        and bool(session)
        and summary.get("gate_session_id") == session
        and bool(summary.get("fase_8_diizinkan"))
        and bool(summary.get("semua_gerbang_keras_lulus"))
        and set(hard) == expected_hard
        and all(hard.values())
        and all(
            report.get("gates", {}).get(name, {}).get("lulus") is True
            and report["gates"][name].get("run_fingerprint") == RUN_ID
            and report["gates"][name].get("gate_session_id") == session
            for name in expected_hard
        )
    )


lock_state = uv_json("-m", "pipeline.execution", "lock-status", "--run-dir", str(RUN_DIR), environment=RUN_ENV)
if lock_state["active"]:
    raise RuntimeError("Jangan menjalankan ulang sel gerbang saat orkestrator aktif")
if RERUN_GATES or not gate_passes():
    print("Menjalankan gerbang penuh pada run ini; benchmark dapat memakan waktu lama.", flush=True)
    subprocess.run(
        ["uv", "run", "--frozen", "python", "-m", "pipeline.gates.run_all"],
        cwd=PROJECT_DIR, env=RUN_ENV, check=True,
    )
    if not gate_passes():
        raise RuntimeError("Gerbang selesai tetapi bukti lulus tidak lengkap/berbeda run_id")
else:
    print("Bukti gerbang lulus dari checkpoint run yang sama dipakai ulang.")

# Meski gate sudah lulus sebelumnya, pastikan artefak lokal terbaru memiliki
# checkpoint Drive sah sebelum memulai komputasi berbayar.
checkpoint = uv_json(
    "-m", "pipeline.execution", "publish", "--run-dir", str(RUN_DIR),
    "--snapshot-root", str(SNAPSHOT_ROOT), environment=RUN_ENV,
)
verify_code = (
    "import json,sys; from pipeline.execution import latest_valid_generation; "
    "print(json.dumps({'generation': str(latest_valid_generation(sys.argv[1], sys.argv[2]))}))"
)
verified = uv_json("-c", verify_code, str(SNAPSHOT_ROOT), RUN_ID, environment=RUN_ENV)
if Path(verified["generation"]).resolve() != Path(checkpoint["generation"]).resolve():
    raise RuntimeError("Checkpoint gerbang terbaru belum lolos verifikasi penuh")
print(f"Checkpoint gerbang terverifikasi: {verified['generation']}")
"""),
    markdown("""
## 8. Mulai komputasi utama — satu proses per run

Menjalankan sel ini memulai pekerjaan berbayar. Kunci proses mencegah dua orkestrator menulis run yang sama. Setiap sel eksperimen yang berhasil disimpan sebagai attempt dengan checksum; orkestrator mengirim checkpoint ke Drive setelah commit. Bila launcher keluar gagal, baca log dan jalankan lagi sel ini setelah memperbaiki penyebabnya.

Kegagalan checkpoint menghentikan orkestrator sebelum fit sel berikutnya. Pada peluncuran ulang, progres lokal dicoba sinkron lebih dulu.
"""),
    code("""
if not gate_passes():
    raise RuntimeError("Gerbang wajib belum lulus untuk run ini")
before_launch = uv_json("-m", "pipeline.execution", "status", "--run-dir", str(RUN_DIR), environment=RUN_ENV)
if before_launch["local_complete"]:
    raise RuntimeError("Seluruh attempt sudah sah; lanjutkan ke sel laporan.")
locked = uv_json("-m", "pipeline.execution", "lock-status", "--run-dir", str(RUN_DIR), environment=RUN_ENV)
if locked["active"]:
    raise RuntimeError("Run ini sudah dijalankan proses lain. Gunakan sel pemantauan.")

log_dir = RUN_DIR / "controller_logs"
log_dir.mkdir(parents=True, exist_ok=True)
RUN_LOG = log_dir / f"orchestrator_{time.strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}.log"
with RUN_LOG.open("xb") as log_stream:
    RUN_PROCESS = subprocess.Popen(
        ["uv", "run", "--frozen", "python", "-u", "-m", "pipeline.orchestrator",
         "--n-repeats", str(N_REPEATS), "--results-dir", str(RESULTS_ROOT)],
        cwd=PROJECT_DIR, env=RUN_ENV, stdout=log_stream, stderr=subprocess.STDOUT,
        start_new_session=True,
    )
time.sleep(2)
print(f"PID={RUN_PROCESS.pid}, log={RUN_LOG}")
if RUN_PROCESS.poll() is not None and RUN_PROCESS.returncode != 0:
    print("\\n".join(RUN_LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]))
    raise RuntimeError(f"Orkestrator berhenti: exit={RUN_PROCESS.returncode}")
"""),
    markdown("""
## 9. Pantau status terverifikasi

Sel ini memantau sekitar lima menit lalu kembali ke notebook. Jalankan lagi untuk memperbarui. `succeeded` dihitung dari attempt lengkap dan checksum, bukan banyaknya baris skor. Proses dapat terputus saat Colab memutus runtime; checkpoint terakhir di Drive dipulihkan pada sesi berikutnya.

Nama checkpoint yang ditampilkan selama pemantauan hanyalah penanda keberadaan. Pemeriksaan hash seluruh checkpoint dilakukan saat restore dan pada sel laporan akhir. Direktori attempt `.incomplete` dari sesi terputus tetap tersimpan untuk audit, tidak dihitung sukses dan tidak menghalangi percobaan ulang.
"""),
    code("""
for turn in range(10):
    state = uv_json("-m", "pipeline.execution", "status", "--run-dir", str(RUN_DIR), environment=RUN_ENV)
    locked = uv_json("-m", "pipeline.execution", "lock-status", "--run-dir", str(RUN_DIR), environment=RUN_ENV)
    generations = sorted((SNAPSHOT_ROOT / RUN_ID / "generations").glob("generation_*"))
    last_checkpoint = generations[-1].name if generations else "belum ada"
    print(f"{time.strftime('%H:%M:%S')} {state['succeeded']}/{state['expected']} sukses; "
          f"gagal={state['failed']}, pending={state['pending']}, aktif={locked['active']}; "
          f"staging terputus={len(state.get('interrupted_attempts', []))}; "
          f"checkpoint terakhir={last_checkpoint}", flush=True)
    if state["invalid_attempts"]:
        raise RuntimeError(f"Attempt korup: {state['invalid_attempts'][:3]}")
    if state["local_complete"] or (not locked["active"] and turn > 0):
        break
    time.sleep(30)

if "RUN_LOG" in globals() and RUN_LOG.is_file():
    print("\\n".join(RUN_LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]))
"""),
    markdown("""
## 10. Laporan deskriptif primer dan checkpoint akhir

Laporan dibuat hanya jika seluruh sel run R=3 sah. Laporan tambahan dan uji inferensial memerlukan pemeriksaan kecocokan dengan run baru; jangan menafsirkan hasil parsial sebagai hasil final. Snapshot setelah pelaporan memastikan berkas laporan ikut tersimpan.
"""),
    code("""
final_state = uv_json("-m", "pipeline.execution", "status", "--run-dir", str(RUN_DIR), environment=RUN_ENV)
if not final_state["local_complete"]:
    raise RuntimeError(f"Run belum lengkap: {final_state['succeeded']}/{final_state['expected']} sel sah")
report = uv_json(
    "-m", "pipeline.reporting.descriptive", "--results-dir", str(RUN_DIR),
    "--n-repeats", str(N_REPEATS), environment=RUN_ENV,
)
if report.get("complete") is not True:
    raise RuntimeError(f"Laporan belum lengkap: {report}")
checkpoint = uv_json(
    "-m", "pipeline.execution", "publish", "--run-dir", str(RUN_DIR),
    "--snapshot-root", str(SNAPSHOT_ROOT), environment=RUN_ENV,
)
verified = uv_json("-c", verify_code, str(SNAPSHOT_ROOT), RUN_ID, environment=RUN_ENV)
if Path(verified["generation"]).resolve() != Path(checkpoint["generation"]).resolve():
    raise RuntimeError("Checkpoint akhir belum lolos verifikasi penuh")
print(f"Laporan lengkap: {RUN_DIR / 'reports' / 'descriptive_report.json'}")
print(f"Checkpoint akhir terverifikasi: {verified['generation']}")
"""),
    markdown("""
## Jika sesi terputus

Jalankan notebook dari atas memakai **bundel ZIP yang sama**, `N_REPEATS=3`, dan folder Drive yang sama. Sel 6 akan memulihkan generasi terakhir yang lolos checksum ke folder lokal baru. Sel 7 memakai ulang bukti gerbang yang terikat ke `run_id`. Sel 8 melanjutkan sel yang belum berhasil; failed attempt tetap tersedia untuk audit. Jangan salin `scores.jsonl` lama atau folder `results_final_colab` R=1 ke run ini.

Jika sebuah generasi checkpoint rusak, mekanisme restore memilih generasi valid sebelumnya. Jika tidak ada generasi valid, notebook berhenti. Simpan folder Drive asli untuk pemeriksaan; jangan menghapus atau menimpa checkpoint secara manual. Status `local_complete` hanya membuktikan 480 attempt lokal sah; pelaporan final juga memerlukan checkpoint Drive terakhir dan pemeriksaan hasil ilmiah.
"""),
]


def notebook_bytes() -> bytes:
    payload = {
        "cells": [dict(cell, id=f"cell-{index:03d}") for index, cell in enumerate(CELLS)],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return (json.dumps(payload, ensure_ascii=False, indent=1) + "\n").encode("utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = notebook_bytes()
    if args.check:
        if not NOTEBOOK.is_file() or NOTEBOOK.read_bytes() != content:
            raise SystemExit("Notebook tidak sinkron: jalankan python colab/build_notebook.py")
        print("Notebook sinkron")
        return 0
    NOTEBOOK.write_bytes(content)
    print(NOTEBOOK)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
