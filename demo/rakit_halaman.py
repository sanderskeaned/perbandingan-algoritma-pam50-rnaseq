"""Merakit halaman pameran dari templat dan data ringkas.

Menghasilkan dua berkas:
  - Penjelajah_Subtipe_PAM50.html: dokumen lengkap untuk dibuka luring di
    peramban mana pun (laptop sidang atau pameran, tanpa internet).
  - artifact/penjelajah-subtipe-pam50.html: potongan tanpa kerangka dokumen,
    untuk diterbitkan sebagai Artifact.

Jalankan setelah bangun_data.py:
    .venv/Scripts/python.exe demo/rakit_halaman.py
"""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "halaman.html"
DATA = HERE / "data_pameran.json"
OFFLINE = HERE / "Penjelajah_Subtipe_PAM50.html"
FRAGMENT = HERE / "artifact" / "penjelajah-subtipe-pam50.html"

# Disamakan dengan kerangka yang ditambahkan Artifact saat terbit.
OFFLINE_RESET = (
    "<style>:root{padding-top:env(safe-area-inset-top,0px);"
    "padding-bottom:env(safe-area-inset-bottom,0px)}"
    "body{margin:0}img{max-width:100%}[hidden]{display:none!important}</style>"
)


def main() -> None:
    template = TEMPLATE.read_text(encoding="utf-8")
    data = DATA.read_text(encoding="utf-8").replace("</", "<\\/")
    if template.count("__DATA__") != 1:
        raise ValueError("Templat harus memuat tepat satu penanda __DATA__")
    page = template.replace("__DATA__", data)

    FRAGMENT.parent.mkdir(exist_ok=True)
    FRAGMENT.write_text(page, encoding="utf-8")

    head, sep, body = page.partition("</style>")
    if not sep:
        raise ValueError("Templat tidak memuat blok <style>")
    OFFLINE.write_text(
        '<!doctype html>\n<html lang="id">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
        f"{OFFLINE_RESET}\n{head}{sep}\n</head>\n<body>\n{body}\n</body>\n</html>\n",
        encoding="utf-8",
    )
    for path in (OFFLINE, FRAGMENT):
        print(f"{path.relative_to(HERE.parent)}: {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
