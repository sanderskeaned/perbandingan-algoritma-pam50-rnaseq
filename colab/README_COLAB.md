# Menjalankan implementasi PAM50 di Google Colab CPU

Notebook [Skripsi_PAM50_Colab.ipynb](Skripsi_PAM50_Colab.ipynb) adalah
pengendali protokol implementasi baru. Jalur ini memakai **CPU** Colab,
termasuk pada akun Pay As You Go. Pipeline Python saat ini tidak memakai TPU;
evaluasi TPU adalah pekerjaan terpisah. Run utama ditetapkan **R=3** dengan
5 outer fold × 4 transformasi × 2 status SMOTE × 4 model = **480 sel**.
Notebook tidak mengurangi R secara otomatis jika waktu atau CU terbatas.

Hasil `results/` laptop dan `results_final_colab/` lama adalah bukti historis
R=1. Keduanya tidak diimpor ke run baru. Hasil lama tetap ada di proyek asal.

## Persiapan di komputer asal

Di PowerShell, dari akar proyek:

```powershell
.\pack_for_transfer.ps1 -UntukColab
```

Skrip membuat folder paket dan ZIP baru bernama `bundel_colab-<waktu>-<id>.zip`
di folder `paket_skripsi` di **sebelah** proyek, bukan di dalamnya. Nama paket
selalu unik; paket sebelumnya tidak ditimpa. Skrip memeriksa SHA-256 sumber,
salinan, dan isi ZIP. Isi ZIP meliputi kode, `pyproject.toml`, `uv.lock`,
notebook, serta empat parquet kohort yang dipakai. `results/`, `.cache/`,
dan data mentah tidak ikut.

Unggah ZIP tersebut ke folder Google Drive
`MyDrive/skripsi_colab_v2/bundles/`. Jangan ganti isi ZIP setelah dibuat.
Jika ada beberapa ZIP di folder itu, isi variabel `BUNDLE_FILENAME` pada sel 2
notebook dengan nama yang persis. Notebook sengaja tidak menebak ZIP terbaru.

## Urutan di Colab

1. Buka notebook di Google Colab. Pilih **Runtime → Change runtime type →
   Hardware accelerator: None**. Sel pertama berhenti jika GPU/TPU terdeteksi.
2. Jalankan sel secara berurutan. Drive dipasang melalui dialog Colab.
   Notebook memeriksa daftar dan hash seluruh berkas ZIP sebelum mengekstrak
   ke disk lokal `/content`, lalu memasang Python 3.12 dan dependensi dengan
   `uv sync --frozen`.
3. Sel prajalankan menghitung `run_id` dari data, kode, konfigurasi, dan split.
   Sel ini belum memasang model. Bila ada checkpoint Drive untuk `run_id`
   yang sama, notebook memulihkan **generasi terakhir yang valid** ke folder
   lokal baru. Restore tidak menimpa folder run yang sudah ada.
4. Sel gerbang menjalankan rangkaian penuh pertama kali. Termasuk benchmark
   **satu outer fold lengkap berisi 32 kombinasi**, sehingga dapat memakan
   waktu dan CU. Gate gagal menghentikan run. Bukti gate yang lolos dan
   terikat pada `run_id` tersimpan dalam checkpoint dan dapat dipakai ulang
   pada sesi lanjutan. Set `RERUN_GATES=True` bila ingin mengulang semuanya
   pada lingkungan baru.
5. Sel peluncuran adalah titik dimulainya komputasi utama berbayar. Satu
   proses memegang kunci run. Setiap sel penelitian disimpan sebagai attempt
   lengkap dengan checksum, lalu checkpoint dikirim ke Drive. Jika unggahan
   checkpoint gagal, orkestrator berhenti sebelum memasang sel berikutnya;
   peluncuran ulang mencoba menyinkronkan progres lokal lebih dulu. Sel
   pemantauan menampilkan jumlah attempt sah; jalankan lagi jika perlu.
6. Setelah 480/480 sel sah, sel akhir membuat laporan deskriptif primer dan
   menyimpan checkpoint laporan ke Drive. `local_complete` saja belum cukup
   untuk menyatakan laporan ilmiah final: periksa juga hasil dan checkpoint
   akhir.

Notebook bersumber dari [build_notebook.py](build_notebook.py). Setelah mengubah
sel, jalankan `python colab/build_notebook.py`; pemeriksaan konsistensi memakai
`python colab/build_notebook.py --check`.

## Saat sesi Colab terputus

Buka runtime CPU baru dan jalankan notebook dari awal memakai ZIP, folder
Drive, serta R yang sama. Generasi checkpoint Drive diverifikasi per berkas;
generasi rusak dilewati dan generasi sah sebelumnya dicoba. Bila tak ada
generasi sah, notebook berhenti agar progres tidak hilang tanpa diketahui.
Run yang dipulihkan diverifikasi lagi terhadap `run_id`. Attempt yang gagal
tetap terekam; hanya sel yang belum punya attempt sukses sah yang dicoba
lagi. Staging `attempt_*.incomplete` akibat pemutusan sesi tetap tersedia
untuk audit selama VM lokal masih hidup; staging tidak ikut checkpoint,
tidak dihitung berhasil, dan tidak menghalangi retry.
Jangan menyalin `scores.jsonl` atau hasil R=1 secara manual.
Jalankan hanya **satu VM Colab untuk satu `run_id` pada satu waktu**.
Kunci proses berlaku pada folder lokal VM, bukan sebagai lock
terdistribusi antar-VM yang memakai Drive sama.

Jika folder ekstraksi `/content/skripsi-pam50-<hash>` terlanjur parsial,
notebook berhenti. Mulai runtime Colab baru; tidak ada folder yang dihapus
otomatis. Bila peluncuran gagal, baca 30 baris akhir log yang ditampilkan
atau berkas `controller_logs/` di run lokal. Bila Drive penuh atau snapshot
gagal, hentikan interpretasi hasil sampai checkpoint akhir berhasil.
Log stdout `.log` dan scratch gate tidak masuk checkpoint untuk membatasi
I/O Drive; catatan sesi, diagnosis sel, dan ringkasan gate tetap tersimpan.
Simpan log lokal terpisah bila diperlukan untuk menelusuri crash sebelum
attempt berkomit.

Pemeriksaan lokal dalam repositori tidak setara dengan verifikasi di runtime
Colab/Drive sesungguhnya. Durasi dan konsumsi CU tidak dapat dijamin dari
benchmark satu fold.
