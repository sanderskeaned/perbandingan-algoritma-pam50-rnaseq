"""Rakit aplikasi demo menjadi satu berkas HTML yang bisa dibuka luring.

Menyatukan `aplikasi/index.html`, `aplikasi/inferensi.js`, dan dua berkas data
hasil `ekspor_model_demo.py` ke `Demo_Laporan_Subtipe_PAM50.html`. Berkas itu
cukup diklik dua kali di laptop pameran; tidak perlu Python, server, atau
internet (tanpa internet, huruf jatuh ke huruf sistem).

    .venv/Scripts/python.exe demo/rakit_aplikasi.py
"""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
APP = HERE / "aplikasi"
OUT = HERE / "Demo_Laporan_Subtipe_PAM50.html"
TAG = '<script src="inferensi.js"></script>'


def blok_json(elem_id: str, text: str) -> str:
    return f'<script type="application/json" id="{elem_id}">{text.replace("</", "<" + chr(92) + "/")}</script>'


def main() -> None:
    src = (APP / "index.html").read_text(encoding="utf-8")
    js = (APP / "inferensi.js").read_text(encoding="utf-8")
    model = (APP / "data" / "model_demo.json").read_text(encoding="utf-8")
    contoh = (APP / "data" / "contoh_sampel.json").read_text(encoding="utf-8")
    if src.count(TAG) != 1:
        raise SystemExit("Tag skrip inferensi.js harus muncul tepat sekali di index.html")

    sisip = "\n".join([
        blok_json("data-model", model),
        blok_json("data-contoh", contoh),
        "<script>\n" + js.replace("</script", "<\\/script") + "\n</script>",
    ])
    badan = src.replace(TAG, sisip)
    akhir_gaya = badan.index("</style>") + len("</style>")
    kepala, isi = badan[:akhir_gaya], badan[akhir_gaya:]
    html = (
        "<!doctype html>\n<html lang=\"id\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1, viewport-fit=cover\">\n"
        f"{kepala}\n<style>[hidden]{{display:none!important}} body{{margin:0}} img{{max-width:100%}}</style>\n"
        f"</head>\n<body>\n{isi}\n</body>\n</html>\n"
    )
    OUT.write_text(html, encoding="utf-8")
    print(f"{OUT.name}: {OUT.stat().st_size / 1048576:.2f} MB")


if __name__ == "__main__":
    main()
