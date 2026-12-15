/*
 * Inferensi model demo subtipe PAM50 di browser.
 *
 * Mengulang langkah prediksi pipeline skripsi untuk satu sampel, memakai
 * parameter yang diekspor `ekspor_model_demo.py`:
 *   1. faktor ukuran median-of-ratios (DESeq2) dari gen rujukan data latih,
 *   2. VST parametrik pada 200 gen terpilih (DE + RFE),
 *   3. standardisasi per gen,
 *   4. SVM RBF (enam pengklasifikasi satu-lawan-satu, digabung menjadi skor
 *      satu-lawan-sisa seperti scikit-learn),
 *   5. kalibrasi sigmoid per kelas, lalu dinormalkan menjadi probabilitas.
 * Fungsi `inferensi_manual` di skrip ekspor adalah padanan numpy-nya, dan
 * `uji_inferensi.cjs` memastikan keduanya memberi angka yang sama.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.Inferensi = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  class GalatSampel extends Error {}

  function fnv1a(text) {
    let h = 0x811c9dc5;
    for (let i = 0; i < text.length; i++) {
      h ^= text.charCodeAt(i);
      h = Math.imul(h, 0x01000193) >>> 0;
    }
    return h.toString(16).padStart(8, "0");
  }

  // Sama dengan np.median: rerata dua nilai tengah bila jumlahnya genap.
  function median(values) {
    const a = Float64Array.from(values).sort();
    const n = a.length;
    if (n === 0) return NaN;
    return n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2;
  }

  function vst(normed, v) {
    if (v.tipe === "parametric") {
      const a0 = v.a0, a1 = v.a1;
      return Math.log2((1 + a1 + 2 * a0 * normed
        + 2 * Math.sqrt(a0 * normed * (1 + a1 + a0 * normed))) / (4 * a0));
    }
    const md = v.mean_disp;
    return (2 * Math.asinh(Math.sqrt(md * normed)) - Math.log(md) - Math.log(4)) / Math.log(2);
  }

  /* Berkas STAR-Counts GDC: baris komentar gene-model, kepala kolom, empat
   * baris ringkasan N_*, lalu satu baris per gen. Kolom yang dipakai pipeline
   * adalah `unstranded`. */
  function bacaBerkasGdc(text) {
    const lines = text.split(/\r?\n/);
    let i = 0;
    let geneModel = null;
    while (i < lines.length && lines[i].startsWith("#")) {
      const m = lines[i].match(/gene-model:\s*(.+)$/);
      if (m) geneModel = m[1].trim();
      i++;
    }
    if (i >= lines.length) throw new GalatSampel("Berkas kosong.");
    const header = lines[i].split("\t");
    const iId = header.indexOf("gene_id");
    const iU = header.indexOf("unstranded");
    if (iId < 0 || iU < 0) {
      throw new GalatSampel(
        "Kolom gene_id dan unstranded tidak ditemukan. Aplikasi ini hanya membaca berkas " +
        "STAR-Counts dari GDC (nama berakhiran augmented_star_gene_counts.tsv).");
    }
    const counts = new Map();
    const statistikN = {};
    let ukuranPustaka = 0, nGen = 0, barisTidakSah = 0;
    for (let k = i + 1; k < lines.length; k++) {
      const line = lines[k];
      if (!line) continue;
      const parts = line.split("\t");
      const id = parts[iId];
      const v = Number(parts[iU]);
      if (id.startsWith("N_")) { statistikN[id] = v; continue; }
      if (!Number.isInteger(v) || v < 0) { barisTidakSah++; continue; }
      counts.set(id, v);
      ukuranPustaka += v;
      nGen++;
    }
    if (nGen === 0) throw new GalatSampel("Tidak ada baris gen yang terbaca di berkas ini.");
    return { counts, statistikN, ukuranPustaka, nGen, geneModel, barisTidakSah };
  }

  // Sampel contoh tersimpan ringkas: daftar gen bersama + larik hitungan.
  function sampelDariContoh(contoh, genBersama, P) {
    const counts = new Map();
    genBersama.forEach((g, i) => counts.set(g, contoh.hitungan[i]));
    return {
      counts, statistikN: contoh.statistik_n || {}, ukuranPustaka: contoh.ukuran_pustaka,
      nGen: P.qc.n_gen_berkas, geneModel: P.qc.gene_model, barisTidakSah: 0,
    };
  }

  // Pencarian gen; bila versi Ensembl berbeda, cocokkan tanpa sufiks versi.
  function buatPengambil(counts) {
    let tanpaVersi = null;
    let pakaiCadangan = 0;
    function ambil(id) {
      const v = counts.get(id);
      if (v !== undefined) return v;
      if (!tanpaVersi) {
        tanpaVersi = new Map();
        for (const [g, c] of counts) {
          if (!g.endsWith("_PAR_Y")) tanpaVersi.set(g.split(".")[0], c);
        }
      }
      const w = tanpaVersi.get(id.split(".")[0]);
      if (w !== undefined) pakaiCadangan++;
      return w;
    }
    return { ambil, cadangan: () => pakaiCadangan };
  }

  function analisis(sampel, P) {
    const { ambil, cadangan } = buatPengambil(sampel.counts);
    const nK = P.kelas.length;

    // Gen model wajib lengkap.
    const fitur = P.fitur.gene_ids.map(ambil);
    const hilangFitur = fitur.filter((v) => v === undefined).length;
    if (hilangFitur > 0) {
      throw new GalatSampel(`Berkas tidak memuat ${hilangFitur} dari ${fitur.length} gen yang dipakai model. ` +
        "Pastikan berkas berasal dari alur STAR-Counts GDC dengan anotasi GENCODE v36.");
    }

    // 1. Faktor ukuran median-of-ratios.
    const lm = P.ref.logmeans;
    const logRasio = new Float64Array(lm.length);
    let refHilang = 0, refNol = 0;
    P.ref.gene_ids.forEach((g, i) => {
      let c = ambil(g);
      if (c === undefined) { refHilang++; c = 0; }
      if (c === 0) refNol++;
      logRasio[i] = Math.log(c) - lm[i];
    });
    const sf = Math.exp(median(logRasio));
    if (!(sf > 0) || !Number.isFinite(sf)) {
      throw new GalatSampel("Faktor ukuran tidak dapat dihitung karena lebih dari separuh gen rujukan bernilai nol. " +
        "Berkas ini kemungkinan bukan hitungan RNA-seq tumor utuh.");
    }

    // 2-3. VST lalu standardisasi.
    const vstVals = fitur.map((c) => vst(c / sf, P.vst));
    const z = vstVals.map((v, j) => (v - P.fitur.mean[j]) / P.fitur.scale[j]);

    // 4. SVM RBF satu-lawan-satu.
    const sv = P.svm.sv, gamma = P.svm.gamma;
    const kern = new Float64Array(sv.length);
    for (let s = 0; s < sv.length; s++) {
      const row = sv[s];
      let d2 = 0;
      for (let j = 0; j < row.length; j++) { const d = row[j] - z[j]; d2 += d * d; }
      kern[s] = Math.exp(-gamma * d2);
    }
    const nSup = P.svm.n_support;
    const start = [0];
    for (let i = 1; i < nK; i++) start.push(start[i - 1] + nSup[i - 1]);
    const dual = P.svm.dual_coef, icpt = P.svm.intercept;
    const ovo = [];
    let p = 0;
    for (let i = 0; i < nK; i++) {
      for (let j = i + 1; j < nK; j++) {
        let s = 0;
        for (let k = 0; k < nSup[i]; k++) s += dual[j - 1][start[i] + k] * kern[start[i] + k];
        let t = 0;
        for (let k = 0; k < nSup[j]; k++) t += dual[i][start[j] + k] * kern[start[j] + k];
        ovo.push({ i, j, nilai: s + t + icpt[p] });
        p++;
      }
    }
    // Gabungan suara + keyakinan (sklearn _ovr_decision_function).
    const suara = new Array(nK).fill(0), kyk = new Array(nK).fill(0);
    for (const o of ovo) {
      kyk[o.i] += o.nilai;
      kyk[o.j] -= o.nilai;
      if (o.nilai < 0) suara[o.j]++; else suara[o.i]++;
    }
    const ovr = suara.map((v, i) => v + kyk[i] / (3 * (Math.abs(kyk[i]) + 1)));

    // 5. Kalibrasi sigmoid dan normalisasi.
    const mentah = ovr.map((f, i) => 1 / (1 + Math.exp(P.kalibrasi.a[i] * f + P.kalibrasi.b[i])));
    const jml = mentah.reduce((a, b) => a + b, 0);
    const proba = jml !== 0 ? mentah.map((v) => v / jml) : mentah.map(() => 1 / nK);
    let iMax = 0;
    for (let i = 1; i < nK; i++) if (proba[i] > proba[iMax]) iMax = i;
    const urut = proba.map((v, i) => i).sort((a, b) => proba[b] - proba[a]);

    // Posisi pada peta PCA data latih dan jarak profil.
    const pc = P.pca;
    const zc = z.map((v, j) => v - pc.mean[j]);
    const skor = pc.komponen.map((row) => row.reduce((a, w, j) => a + w * zc[j], 0));
    let t2 = 0;
    skor.forEach((c, k) => { t2 += (c * c) / pc.eigen[k]; });
    let q = 0;
    for (let j = 0; j < zc.length; j++) {
      let rekon = 0;
      for (let k = 0; k < skor.length; k++) rekon += skor[k] * pc.komponen[k][j];
      const r = zc[j] - rekon;
      q += r * r;
    }

    // Gen penanda biologis (penjelas, bukan masukan model).
    const penanda = P.penanda.map((m) => {
      const c = ambil(m.gene_id);
      return { ...m, hitungan: c, nilai: c === undefined ? null : vst(c / sf, P.vst) };
    });

    // Kendali mutu terhadap rentang data latih.
    const qcR = P.qc;
    const dalam = (v, r) => v >= r.p1 && v <= r.p99;
    const nRef = P.ref.gene_ids.length;
    const refNonzero = (nRef - refNol) / nRef;
    const n = sampel.statistikN || {};
    const nTotal = ["N_unmapped", "N_multimapping", "N_noFeature", "N_ambiguous"]
      .reduce((a, k) => a + (Number.isFinite(n[k]) ? n[k] : NaN), 0);
    const propTerhitung = Number.isFinite(nTotal) ? sampel.ukuranPustaka / (sampel.ukuranPustaka + nTotal) : null;
    const sidik = fnv1a(fitur.join(","));
    const qc = [
      {
        id: "format", nama: "Format berkas",
        nilai: `${(sampel.geneModel || "anotasi tidak tercantum")}, ${sampel.nGen.toLocaleString("id-ID")} gen`,
        rentang: `${qcR.gene_model}, ${qcR.n_gen_berkas.toLocaleString("id-ID")} gen`,
        status: sampel.geneModel === qcR.gene_model && sampel.nGen === qcR.n_gen_berkas && cadangan() === 0 ? "ok" : "perhatian",
        catatan: cadangan() > 0 ? `${cadangan()} gen dicocokkan tanpa sufiks versi Ensembl.` : null,
      },
      {
        id: "fitur", nama: "Gen model ditemukan", nilai: `${fitur.length} dari ${fitur.length}`,
        rentang: `${fitur.length} gen`, status: "ok",
      },
      {
        id: "rujukan", nama: "Gen rujukan bernilai > 0",
        nilai: `${(nRef - refNol).toLocaleString("id-ID")} dari ${nRef.toLocaleString("id-ID")}`,
        rentang: "100% pada data latih", status: refNonzero >= 0.99 ? "ok" : "perhatian",
        catatan: refNonzero >= 0.99 ? null : "Lebih dari 1% gen rujukan bernilai nol (batas tampilan demo).",
        angka: refNonzero,
      },
      {
        id: "pustaka", nama: "Ukuran pustaka (bacaan pada gen)", nilai: sampel.ukuranPustaka, format: "juta",
        rentang: qcR.ukuran_pustaka, status: dalam(sampel.ukuranPustaka, qcR.ukuran_pustaka) ? "ok" : "perhatian",
      },
      {
        id: "sf", nama: "Faktor ukuran median-of-ratios", nilai: sf, format: "desimal",
        rentang: qcR.faktor_ukuran, status: dalam(sf, qcR.faktor_ukuran) ? "ok" : "perhatian",
      },
      {
        id: "terhitung", nama: "Proporsi bacaan terhitung pada gen", nilai: propTerhitung, format: "persen",
        rentang: qcR.proporsi_terhitung,
        status: propTerhitung === null ? "info" : (dalam(propTerhitung, qcR.proporsi_terhitung) ? "ok" : "perhatian"),
        catatan: propTerhitung === null ? "Baris ringkasan N_* tidak ada di berkas." : null,
      },
      {
        id: "profil", nama: "Kemiripan profil 200 gen dengan data latih",
        nilai: { t2, q }, rentang: { t2: pc.t2_p99, q: pc.q_p99 },
        status: t2 <= pc.t2_p99 && q <= pc.q_p99 ? "ok" : "perhatian",
        catatan: t2 <= pc.t2_p99 && q <= pc.q_p99 ? null :
          "Profil sampel berada di luar 99% sampel latih. Prediksi untuk profil yang jarang terlihat kurang dapat dipegang.",
      },
    ];
    const diLatih = P.sidik_jari_latih.includes(sidik);
    if (diLatih) {
      qc.push({
        id: "latih", nama: "Sampel baru bagi model", nilai: "Tidak", rentang: "Ya", status: "perhatian",
        catatan: "Hitungan sampel ini identik dengan salah satu sampel latih, jadi hasilnya bukan uji pada data baru.",
      });
    }
    const statusQc = qc.some((x) => x.status === "perhatian") ? "catatan" : "lolos";

    return {
      kelas: P.kelas[iMax], iKelas: iMax, proba, urut, ovo, ovr, mentah,
      sf, refHilang, refNol, nRef, fitur, vst: vstVals, z,
      pca: { x: skor[0], y: skor[1], t2, q }, penanda, qc, statusQc, sidikJari: sidik, diLatih,
    };
  }

  return { GalatSampel, fnv1a, median, vst, bacaBerkasGdc, sampelDariContoh, analisis };
});
