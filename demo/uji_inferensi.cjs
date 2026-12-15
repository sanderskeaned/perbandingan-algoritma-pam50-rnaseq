// Uji: inferensi JavaScript harus sama dengan padanan numpy dan dekat dengan scikit-learn.
// Jalankan dari akar proyek setelah ekspor:  node demo/uji_inferensi.cjs
"use strict";
const fs = require("fs");
const path = require("path");
const Inferensi = require("./aplikasi/inferensi.js");

const here = __dirname;
const baca = (p) => JSON.parse(fs.readFileSync(path.join(here, p), "utf8"));
const P = baca("aplikasi/data/model_demo.json");
const contoh = baca("aplikasi/data/contoh_sampel.json");
const verif = baca("model/verifikasi_inferensi.json");

let gagal = 0, maksNp = 0, maksSk = 0, maksSf = 0, diuji = 0;
const cek = (kondisi, pesan) => { if (!kondisi) { gagal++; console.error("GAGAL:", pesan); } };

function bandingkan(h, k, label) {
  diuji++;
  const dNp = Math.max(...h.proba.map((v, i) => Math.abs(v - k.proba_np[i])));
  const dSk = Math.max(...h.proba.map((v, i) => Math.abs(v - k.proba[i])));
  const dSf = Math.abs(h.sf - k.sf) / k.sf;
  maksNp = Math.max(maksNp, dNp); maksSk = Math.max(maksSk, dSk); maksSf = Math.max(maksSf, dSf);
  const kelasSk = P.kelas[k.proba.indexOf(Math.max(...k.proba))];
  cek(dNp < 1e-9, `${label}: selisih vs numpy ${dNp}`);
  cek(dSk < 1e-4, `${label}: selisih vs sklearn ${dSk}`);
  cek(dSf < 1e-12, `${label}: faktor ukuran berbeda ${dSf}`);
  cek(h.kelas === kelasSk, `${label}: kelas ${h.kelas} != ${kelasSk}`);
  cek(h.sidikJari === k.sidik_jari, `${label}: sidik jari ${h.sidikJari} != ${k.sidik_jari}`);
}

const perBarcode = new Map(contoh.sampel.map((s) => [s.barcode, s]));
for (const k of verif.kasus) {
  if (perBarcode.has(k.barcode)) {
    const c = perBarcode.get(k.barcode);
    const h = Inferensi.analisis(Inferensi.sampelDariContoh(c, contoh.gen, P), P);
    bandingkan(h, k, `contoh ${k.barcode}`);
    cek(!h.diLatih, `${k.barcode} tidak boleh terdeteksi sebagai sampel latih`);
    // Jalur unggah berkas TSV asli harus memberi hasil yang sama persis.
    const fp = path.join(here, "contoh_berkas", c.berkas);
    if (fs.existsSync(fp)) {
      const s = Inferensi.bacaBerkasGdc(fs.readFileSync(fp, "utf8"));
      const hb = Inferensi.analisis(s, P);
      bandingkan(hb, k, `berkas ${c.berkas}`);
      cek(s.ukuranPustaka === c.ukuran_pustaka, `${c.berkas}: ukuran pustaka berbeda`);
      cek(hb.qc.every((q, i) => q.status === h.qc[i].status), `${c.berkas}: status QC berbeda dari jalur contoh`);
    } else {
      cek(false, `berkas contoh hilang: ${fp}`);
    }
  } else {
    const s = Inferensi.sampelDariContoh(k, verif.gen, P);
    const h = Inferensi.analisis(s, P);
    bandingkan(h, k, `latih ${k.barcode}`);
    cek(h.diLatih, `${k.barcode} seharusnya terdeteksi sebagai sampel latih`);
  }
}

// Berkas yang salah format harus ditolak dengan pesan, bukan diam-diam diprediksi.
try {
  Inferensi.bacaBerkasGdc("kolom1\tkolom2\n1\t2\n");
  cek(false, "berkas salah format tidak ditolak");
} catch (e) {
  cek(e instanceof Inferensi.GalatSampel, "galat format harus GalatSampel");
}

console.log(`${diuji} perbandingan; selisih maks vs numpy ${maksNp.toExponential(2)}, ` +
  `vs sklearn ${maksSk.toExponential(2)}, faktor ukuran ${maksSf.toExponential(2)}`);
if (gagal) { console.error(`${gagal} pemeriksaan gagal`); process.exit(1); }
console.log("Semua pemeriksaan lolos.");
