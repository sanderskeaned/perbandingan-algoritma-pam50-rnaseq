r"""Kontrak keluaran dan skema (PRD §4.8, rencana implementasi Fase 6).

`results/scores.jsonl` adalah artefak UTAMA, ditulis segera satu baris per
sel matriks (repeat x outer_fold x tau x smote x model) -- BUKAN
`scores.parquet`, yang hanya turunan dibangkitkan di awal Fase 9
(`build_scores_parquet`, Sedang-11 audit A).

Konvensi nama berkas `{repeat}_{outer_fold}_...json` (PRD §4.8 menulisnya
$\{\rho\}\_\{r\}$) diselaraskan di sini dengan urutan field `CellResult`
sendiri (`repeat` mendahului `outer_fold`) -- kedua indeks itulah yang
dimaksud, bukan simbol $\rho$ jumlah pengulangan total di tempat lain."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

SCORES_FILENAME = "scores.jsonl"


@dataclass
class CellResult:
    repeat: int
    outer_fold: int
    tau: str
    smote: bool
    model: str
    status: Literal["selesai", "gagal"]
    metrics: dict[str, float] | None  # None bila gagal
    error_message: str | None
    best_params: dict | None
    confusion_matrix_path: str | None
    n_train: int
    n_test: int
    fit_seconds: float
    converged: bool | None
    n_iter: int | None

    def key(self) -> tuple:
        """Identitas satu sel matriks -- dipakai `cell_already_done` dan
        deduplikasi `write_cell_result`."""
        return (self.repeat, self.outer_fold, self.tau, self.smote, self.model)


def confusion_matrix_filename(repeat: int, outer_fold: int, tau: str, smote: bool, model: str) -> str:
    return f"{repeat}_{outer_fold}_{tau}_{smote}_{model}.json"


def genes_filename(repeat: int, outer_fold: int) -> str:
    return f"{repeat}_{outer_fold}.json"


def _scores_path(results_dir: Path) -> Path:
    return results_dir / SCORES_FILENAME


def _read_existing_keys(results_dir: Path) -> set[tuple]:
    path = _scores_path(results_dir)
    if not path.exists():
        return set()
    keys: set[tuple] = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            keys.add((row["repeat"], row["outer_fold"], row["tau"], row["smote"], row["model"]))
    return keys


def cell_already_done(key: tuple, results_dir: Path) -> bool:
    """True bila sel `key` = (repeat, outer_fold, tau, smote, model) SUDAH
    punya baris di scores.jsonl -- baik `"selesai"` maupun `"gagal"` dihitung
    sebagai sudah dicoba (R6: pelanjutan eksekusi terputus tidak mengulang
    sel yang sudah punya hasil tercatat, sukses atau gagal)."""
    return tuple(key) in _read_existing_keys(results_dir)


def outer_fold_cells_done(
    repeat: int, outer_fold: int, cells: list[tuple[str, bool, str]], results_dir: Path,
) -> bool:
    """True bila SELURUH sel `cells` untuk (repeat, outer_fold) sudah
    tercatat di scores.jsonl -- SATU pembacaan berkas (bukan satu per sel
    seperti memanggil `cell_already_done` 32 kali). Dipakai
    `orchestrator.run_repeat` untuk melewati `write_genes_diagnostics` pada
    lipatan yang sudah selesai total saat eksekusi dilanjutkan (R6) --
    tanpa ini, setiap pelanjutan membayar ulang pemasangan DESeq2/VST untuk
    lipatan yang sudah tuntas."""
    existing = _read_existing_keys(results_dir)
    needed = {(repeat, outer_fold, tau, smote, model) for tau, smote, model in cells}
    return needed.issubset(existing)


def write_cell_result(result: CellResult, results_dir: Path) -> None:
    """Append satu baris ke results/scores.jsonl. Idempoten: bila `key()`
    sudah tercatat, tidak menulis baris duplikat (penting untuk pelanjutan
    setelah eksekusi terputus, R6)."""
    results_dir.mkdir(parents=True, exist_ok=True)
    if cell_already_done(result.key(), results_dir):
        return
    path = _scores_path(results_dir)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(result), ensure_ascii=False) + "\n")


def build_scores_parquet(results_dir: Path) -> pd.DataFrame:
    """Baca scores.jsonl, ratakan `metrics{}` ke format PANJANG (satu baris
    per metrik per sel, kolom `metric`/`value`) untuk konsumsi `stats.py`
    (PRD §4.8). Sel berstatus `"gagal"` (metrics=None) tetap disertakan
    sebagai satu baris dengan metric/value kosong -- agar tidak lenyap diam-
    diam dari hitungan (mis. tingkat kegagalan per sel)."""
    path = _scores_path(results_dir)
    if not path.exists():
        raise FileNotFoundError(f"{path} tidak ada -- jalankan orchestrator.py lebih dahulu")

    long_rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            base = {k: v for k, v in row.items() if k != "metrics"}
            # best_params punya KUNCI BERBEDA per model (mis. svm vs rf) dan
            # bisa kosong {} -- pyarrow tidak dapat menulis kolom struct
            # heterogen/tanpa-field ke Parquet. Serialisasi ke string JSON
            # (dibaca ulang lewat json.loads oleh pemanggil yang butuh isinya).
            if base.get("best_params") is not None:
                base["best_params"] = json.dumps(base["best_params"], ensure_ascii=False)
            metrics = row.get("metrics")
            if metrics:
                for metric_name, value in metrics.items():
                    long_rows.append({**base, "metric": metric_name, "value": value})
            else:
                long_rows.append({**base, "metric": None, "value": None})

    df = pd.DataFrame(long_rows)
    out_path = results_dir / "scores.parquet"
    df.to_parquet(out_path)
    return df
