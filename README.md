# Perbandingan Algoritma Klasifikasi Subtipe Molekuler Kanker Payudara pada Data RNA-seq

Program untuk tugas akhir Sanders Keane Dylan Daniyolla, Program Studi Informatika, Fakultas Teknologi Cerdas, Universitas Kristen Krida Wacana, Jakarta, 2027.

Program ini membandingkan SVM, *random forest* (RF), KNN, dan MLP dalam memprediksi empat subtipe PAM50 (Luminal A, Luminal B, Basal-like, HER2-enriched) pada 800 pasien TCGA-BRCA. Setiap algoritma diuji dengan empat transformasi data (VST, log2-CPM, *median-of-ratios* dengan logaritma, dan hitungan mentah), tanpa dan dengan SMOTE. Evaluasinya memakai *nested cross-validation* dengan 5 lipatan luar, 3 lipatan dalam, dan 3 pengulangan, sehingga ada 32 konfigurasi dan 480 evaluasi.

> **Bukan alat diagnosis.** Label rujukannya adalah anotasi PAM50 TCGA. Model dan halaman demo hanya untuk penelitian dan peragaan, belum divalidasi secara klinis maupun pada kohort lain.

## Isi repositori

| Folder atau berkas | Isi |
|---|---|
| `pipeline/` | Kode penelitian: kurasi kohort, penyaringan gen, transformasi, seleksi gen, SMOTE, model, validasi silang, pelaporan, dan tes |
| `colab/` | Notebook untuk menjalankan eksperimen di Google Colab (CPU) beserta panduannya |
| `demo/` | Dua halaman demo yang dibuka langsung di peramban dan kode pembuatnya |
| `hasil/` | Skor 480 evaluasi, kontrak eksperimen, laporan gerbang pemeriksaan, ringkasan 32 konfigurasi, dan pemeriksaan tambahan kisi gamma SVM (Tabel B.4 naskah) |
| `data/` | Daftar berkas GDC, label PAM50, metadata, dan skrip unduh. Hitungan gen mentah tidak disertakan karena berukuran sekitar 4,4 GB |
| `siapkan_data.py` | Menyusun masukan eksperimen dari berkas mentah |

## Melihat demo

Tidak perlu memasang apa pun. Unduh repositori ini (**Code > Download ZIP**), ekstrak, lalu klik dua kali berkas berikut:

- `demo/Demo_Laporan_Subtipe_PAM50.html`: membuat laporan prediksi subtipe untuk 14 sampel contoh atau berkas yang diunggah. Berkas untuk mencoba unggahan ada di `demo/contoh_berkas/`. Pengolahan berlangsung di peramban; berkas tidak dikirim ke mana pun.
- `demo/Penjelajah_Subtipe_PAM50.html`: menampilkan data, transformasi, dan hasil penelitian secara interaktif.

Dua belas dari 14 sampel contoh disisihkan sebelum model demo dilatih. Dua sisanya berada di luar empat kelas yang dipelajari model.

## Menjalankan kode

Diperlukan [uv](https://docs.astral.sh/uv/). Python 3.12 dan semua pustaka dipasang sesuai `uv.lock`.

```
uv sync --frozen
uv run pytest
```

Tes memakan waktu sekitar 15 menit. Lima tes memerlukan matriks hitungan asli dan dilewati sampai data mentahnya disiapkan (langkah 1 dan 2).

### 1. Unduh data mentah

```
uv run python data/raw/tcga_brca/download_tcga.py data/raw/tcga_brca
```

Skrip mengambil 1.111 berkas STAR-Counts TCGA-BRCA (tumor primer, akses terbuka) dari [GDC Data Portal](https://portal.gdc.cancer.gov/). Label PAM50 pada `pam50_labels.csv` berasal dari kolom `PAM50Call_RNAseq` pada dataset `TCGA.BRCA.sampleMap/BRCA_clinicalMatrix` di [UCSC Xena](https://xenabrowser.net/), diambil 23 Agustus 2026.

### 2. Susun masukan eksperimen

```
uv run python siapkan_data.py
```

Skrip ini memilih kohort (1.111 berkas, 835 berlabel empat kelas, 819 pasien unik, 812 tanpa FFPE, 800 lolos ambang mutu), menyusun matriks 800 sampel x 60.660 gen, lalu mencocokkan SHA-256 hasilnya dengan masukan eksperimen.

### 3. Periksa identitas eksperimen

```
uv run python -m pipeline.orchestrator --n-repeats 3 --preflight
```

Perintah ini belum melatih model. Keluarannya harus memuat `run_id` `3b1288132dc6759aa78a`, yaitu identitas yang dihitung dari data, kode, konfigurasi, dan pembagian pasien.

### 4. Jalankan eksperimen

Eksperimen tugas akhir dijalankan di Google Colab. Urutannya dijelaskan pada [colab/README_COLAB.md](colab/README_COLAB.md): gerbang pemeriksaan, 480 evaluasi, lalu laporan. Total waktu pelatihan yang tercatat sekitar 16 jam.

## Hasil

Rerata F1-makro tertinggi adalah 0,918 (simpangan baku 0,027) pada VST dengan SMOTE dan SVM. Skor semua konfigurasi ada di `hasil/configurations.csv`, sedangkan skor per evaluasi ada di `hasil/3b1288132dc6759aa78a/scores.jsonl`. Perbandingan antarkonfigurasi bersifat deskriptif; selisih skor tidak diuji signifikansinya.

Prediksi tiap pasien pada setiap lipatan tidak disimpan di sini, tetapi dalam paket bukti terpisah yang diserahkan bersama naskah (lihat Lampiran A naskah).

## Catatan tentang kode

- Isi `pipeline/`, `pyproject.toml`, dan `uv.lock` yang tercatat dalam kontrak eksperimen sama byte demi byte dengan yang dipakai saat eksperimen. Karena itu komentarnya masih merujuk dokumen rancangan internal (misalnya `design/03_PRD.md`) yang tidak disertakan.
- `pipeline/supplementary/`, `pipeline/stats.py`, dan `pipeline/run_stats.py` berisi analisis tambahan yang tidak dipakai untuk menjawab rumusan masalah dalam naskah.
- `demo/bangun_data.py` dan `hasil/pemeriksaan_gamma/k1_gamma_outer.py` memerlukan folder `snapshots/` dari paket bukti. Model demo berukuran 534 MB tidak disertakan; `demo/latih_model_demo.py` melatihnya kembali.
