"""Pembersihan data. Disimpan terpisah agar Pipeline bisa dimuat ulang oleh Streamlit."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

PENDIDIKAN = ["SD", "SMA", "S1", "S2", "S3"]
UKURAN = ["<10", "10-49", "50-99", "100-500", "500-999", "1000-4999", "5000-9999", "10000+"]
LINKEDIN = ["Tidak Pernah", "Kadang", "Sering"]
KATEGORI = {
    "jenis_kelamin": ["Laki-laki", "Perempuan", "Lainnya"],
    "pengalaman_relevan": ["Ada", "Tidak ada"],
    "status_kuliah": ["Tidak kuliah", "Kuliah penuh waktu", "Kuliah paruh waktu"],
    "jurusan": ["STEM", "Humaniora", "Bisnis", "Seni", "Lainnya", "Tanpa jurusan"],
    "tipe_perusahaan": ["Swasta (PT)", "Startup berpendanaan", "Sektor publik",
                        "Startup tahap awal", "LSM", "Lainnya"],
    "sumber_info": ["LinkedIn", "Instagram", "Teman", "Website kampus", "Iklan"],
}
RENTANG = {
    "indeks_pembangunan_kota": (0, 1), "jam_pelatihan": (1, 336), "skor_tes_awal": (0, 100),
    "jumlah_modul_selesai": (0, 100), "skor_kepuasan_kerja": (0, 100),
    "persentase_kenaikan_gaji": (0, 100), "jarak_rumah_ke_kantor_km": (0, 200),
    "estimasi_gaji_bulanan_juta": (0.01, 1000),
}
NUMERIK = list(RENTANG) + ["lama_pengalaman_thn", "jeda_pindah_kerja_thn",
                           "pendidikan", "ukuran_perusahaan", "akses_lamaran_linkedin"]
NOMINAL = list(KATEGORI)
FITUR = NUMERIK + NOMINAL
PLACEHOLDER = ["?", "-", "tidak diisi", "nan", "none", ""]


def _rapikan(s, valid):
    peta = {v.lower(): v for v in valid}
    return s.astype(object).map(lambda x: peta.get(str(x).strip().lower(), np.nan))


def clean_data(df):
    """Aturan tetap (tidak mempelajari statistik data), jadi aman dari leakage."""
    out = pd.DataFrame(index=df.index)
    for c, (lo, hi) in RENTANG.items():
        x = pd.to_numeric(df[c], errors="coerce")
        if c == "indeks_pembangunan_kota":
            x = x.where(~(x > 1), x / 10)  # salah skala, mis. 9.2 -> 0.92
        out[c] = x.where(x.between(lo, hi))

    lama = df["lama_pengalaman_thn"].astype(str).str.replace("tahun", "").str.strip()
    out["lama_pengalaman_thn"] = pd.to_numeric(lama.replace({"<1": "0", ">20": "21"}), errors="coerce")
    jeda = df["jeda_pindah_kerja_thn"].astype(str).str.strip()
    out["jeda_pindah_kerja_thn"] = pd.to_numeric(jeda.replace({"Belum pernah": "0", ">4": "5"}), errors="coerce")

    ukuran = df["ukuran_perusahaan"].replace({"Oct-49": "10-49"})  # rusak karena format tanggal Excel
    for c, s, urut in [("pendidikan", df["pendidikan"], PENDIDIKAN),
                       ("ukuran_perusahaan", ukuran, UKURAN),
                       ("akses_lamaran_linkedin", df["akses_lamaran_linkedin"], LINKEDIN)]:
        out[c] = _rapikan(s, urut).map({v: i for i, v in enumerate(urut)}).astype(float)

    for c, valid in KATEGORI.items():
        out[c] = _rapikan(df[c], valid)
    return out[FITUR]


class IQRClipper(BaseEstimator, TransformerMixin):
    """Membatasi outlier dengan batas IQR yang dipelajari dari data latih saja."""

    def __init__(self, k=1.5):
        self.k = k

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1, q3 = np.nanpercentile(X, [25, 75], axis=0)
        self.low_, self.high_ = q1 - self.k * (q3 - q1), q3 + self.k * (q3 - q1)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)

    def get_feature_names_out(self, names=None):
        return np.asarray(names, dtype=object)
