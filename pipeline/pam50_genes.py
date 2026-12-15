"""Daftar resmi 50 gen PAM50 (Parker dkk. 2009) dan pemetaannya ke Ensembl ID.

Sumber: `design/riset/F_label_pam50_gdc.md` §F2, diambil dari berkas resmi UNC
`pam50_annotation.txt` (Parker dkk. 2009, JCO, DOI 10.1200/JCO.2008.18.1370).

PEMETAAN WAJIB LEWAT ENSEMBL ID, BUKAN SIMBOL (PRD §4.2, temuan F2). Tiga
simbol sudah berganti nama sejak 2009 (CDCA1->NUF2, KNTC2->NDC80,
ORC6L->ORC6) dan GAGAL SENYAP bila dicocokkan lewat gene_name GENCODE v36:
mengembalikan 47 dari 50 tanpa melempar galat apa pun.
"""
from __future__ import annotations

# (simbol Parker 2009, Ensembl ID tanpa versi). Ensembl ID sudah dipangkas
# sufiks versi (mis. ENSG00000133627.18 -> ENSG00000133627) karena
# gene_meta memakai gene_id GENCODE v36 BERVERSI, sedangkan pemetaan yang
# stabil lintas rilis harus tanpa versi.
PAM50_SYMBOL_TO_ENSEMBL: dict[str, str] = {
    "ACTR3B": "ENSG00000133627", "ANLN": "ENSG00000011426",
    "BAG1": "ENSG00000107262", "BCL2": "ENSG00000171791",
    "BIRC5": "ENSG00000089685", "BLVRA": "ENSG00000106605",
    "CCNB1": "ENSG00000134057", "CCNE1": "ENSG00000105173",
    "CDC20": "ENSG00000117399", "CDC6": "ENSG00000094804",
    "CDCA1": "ENSG00000143228",  # ganti simbol -> NUF2
    "CDH3": "ENSG00000062038", "CENPF": "ENSG00000117724",
    "CEP55": "ENSG00000138180", "CXXC5": "ENSG00000171604",
    "EGFR": "ENSG00000146648", "ERBB2": "ENSG00000141736",
    "ESR1": "ENSG00000091831", "EXO1": "ENSG00000174371",
    "FGFR4": "ENSG00000160867", "FOXA1": "ENSG00000129514",
    "FOXC1": "ENSG00000054598", "GPR160": "ENSG00000173890",
    "GRB7": "ENSG00000141738", "KIF2C": "ENSG00000142945",
    "KNTC2": "ENSG00000080986",  # ganti simbol -> NDC80
    "KRT14": "ENSG00000186847", "KRT17": "ENSG00000128422",
    "KRT5": "ENSG00000186081", "MAPT": "ENSG00000186868",
    "MDM2": "ENSG00000135679", "MELK": "ENSG00000165304",
    "MIA": "ENSG00000261857", "MKI67": "ENSG00000148773",
    "MLPH": "ENSG00000115648", "MMP11": "ENSG00000099953",
    "MYBL2": "ENSG00000101057", "MYC": "ENSG00000136997",
    "NAT1": "ENSG00000171428",
    "ORC6L": "ENSG00000091651",  # ganti simbol -> ORC6
    "PGR": "ENSG00000082175", "PHGDH": "ENSG00000092621",
    "PTTG1": "ENSG00000164611", "RRM2": "ENSG00000171848",
    "SFRP1": "ENSG00000104332", "SLC39A6": "ENSG00000141424",
    "TMEM45B": "ENSG00000151715", "TYMS": "ENSG00000176890",
    "UBE2C": "ENSG00000175063", "UBE2T": "ENSG00000077152",
}

assert len(PAM50_SYMBOL_TO_ENSEMBL) == 50

# Sebelas gen bertanda InProliferation=Y pada berkas UNC (relevan untuk
# pembahasan ablasi PAM50 memisahkan Luminal A dari Luminal B).
PAM50_PROLIFERATION_GENES = frozenset({
    "BIRC5", "CCNB1", "CDC20", "CDCA1", "CEP55", "KNTC2",
    "MKI67", "PTTG1", "RRM2", "TYMS", "UBE2C",
})


def pam50_ensembl_ids() -> frozenset[str]:
    return frozenset(PAM50_SYMBOL_TO_ENSEMBL.values())


def map_pam50_genes_to_matrix(gene_ids_versioned) -> dict[str, str]:
    """Cocokkan gen_id BERVERSI pada matriks proyek (iterable of str, mis.
    pandas.Index) terhadap 50 Ensembl ID PAM50 (tanpa versi). Mengembalikan
    {ensembl_id_tanpa_versi: gene_id_berversi_pada_matriks}. Gen yang tidak
    ditemukan di matriks TIDAK otomatis dianggap galat oleh fungsi ini --
    pemanggil (uji unit Fase 2) yang menegaskan hasilnya berjumlah 50."""
    unversioned_to_versioned = {
        gid.split(".")[0]: gid for gid in gene_ids_versioned
    }
    result = {}
    for ensembl_id in pam50_ensembl_ids():
        if ensembl_id in unversioned_to_versioned:
            result[ensembl_id] = unversioned_to_versioned[ensembl_id]
    return result
