import joblib
from pathlib import Path

import pandas as pd
import streamlit as st

from preprocessing import KATEGORI, LINKEDIN, PENDIDIKAN, UKURAN

st.set_page_config(page_title="Prediksi Pindah Kerja", page_icon="💼", layout="wide")


@st.cache_resource
def muat():
    return joblib.load(Path(__file__).parent / "model_terbaik.joblib")


art = muat()
st.title("💼 Prediksi Keinginan Pindah Kerja")
st.caption(f"Model: {art['nama']} (hasil tuning) dengan preprocessing di dalam Pipeline")
tab_pred, tab_info = st.tabs(["Prediksi", "Tentang model"])
KOSONG = "Tidak diketahui"

with tab_pred, st.form("form"):
    a, b, c = st.columns(3)
    with a:
        st.subheader("Profil")
        jk = st.selectbox("Jenis kelamin", KATEGORI["jenis_kelamin"] + [KOSONG])
        didik = st.selectbox("Pendidikan", PENDIDIKAN, index=2)
        jurusan = st.selectbox("Jurusan", KATEGORI["jurusan"])
        kuliah = st.selectbox("Status kuliah", KATEGORI["status_kuliah"])
        ipk = st.slider("Indeks pembangunan kota", 0.0, 1.0, 0.85, 0.001, format="%.3f")
        sumber = st.selectbox("Sumber info", KATEGORI["sumber_info"])
    with b:
        st.subheader("Pekerjaan")
        relevan = st.selectbox("Pengalaman relevan", KATEGORI["pengalaman_relevan"])
        lama = st.number_input("Lama pengalaman (tahun, 21 = lebih dari 20)", 0, 21, 5)
        ukuran = st.selectbox("Ukuran perusahaan", UKURAN + [KOSONG], index=2)
        tipe = st.selectbox("Tipe perusahaan", KATEGORI["tipe_perusahaan"] + [KOSONG])
        jeda = st.number_input("Jeda pindah kerja (tahun; 0 = belum pernah, 5 = lebih dari 4)", 0, 5, 1)
        gaji = st.number_input("Estimasi gaji bulanan (juta Rp)", 0.1, 1000.0, 19.0)
        naik = st.slider("Kenaikan gaji (%)", 0.0, 20.0, 10.0)
    with c:
        st.subheader("Aktivitas")
        puas = st.slider("Skor kepuasan kerja", 0.0, 100.0, 65.0)
        linkedin = st.selectbox("Akses lamaran LinkedIn", LINKEDIN)
        jarak = st.number_input("Jarak rumah ke kantor (km)", 0.0, 200.0, 30.0)
        jam = st.number_input("Jam pelatihan", 1, 336, 50)
        skor = st.slider("Skor tes awal", 0.0, 100.0, 63.0)
        modul = st.number_input("Modul selesai", 0, 100, 7)
    kirim = st.form_submit_button("Prediksi", type="primary")

if kirim:
    data = pd.DataFrame([{
        "indeks_pembangunan_kota": ipk, "jenis_kelamin": jk, "pengalaman_relevan": relevan,
        "status_kuliah": kuliah, "pendidikan": didik, "jurusan": jurusan,
        "lama_pengalaman_thn": str(lama), "ukuran_perusahaan": ukuran, "tipe_perusahaan": tipe,
        "jeda_pindah_kerja_thn": str(jeda), "jam_pelatihan": jam, "sumber_info": sumber,
        "skor_tes_awal": skor, "jumlah_modul_selesai": modul, "skor_kepuasan_kerja": puas,
        "persentase_kenaikan_gaji": naik, "jarak_rumah_ke_kantor_km": jarak,
        "akses_lamaran_linkedin": linkedin, "estimasi_gaji_bulanan_juta": gaji,
    }])
    p = art["model"].predict_proba(data)[0, 1]
    with tab_pred:
        if p >= 0.5:
            st.warning("Hasil: cenderung **ingin pindah kerja**")
        else:
            st.success("Hasil: cenderung **tidak ingin pindah kerja**")
        st.metric("Skor model untuk kelas pindah kerja", f"{p:.1%}")
        st.progress(float(p))
        st.caption("Skor ini bukan probabilitas terkalibrasi karena kelas diberi bobot.")

with tab_info:
    for kolom, (nama, nilai) in zip(st.columns(4), art["metrik"].items()):
        kolom.metric(f"{nama} (data uji)", f"{nilai:.3f}")
    st.subheader("Fitur paling berpengaruh")
    st.bar_chart(pd.Series(art["importance"], name="penurunan F1"), horizontal=True)
    st.markdown(
        "- **Akses lamaran LinkedIn**: seberapa sering peserta melihat lowongan.\n"
        "- **Indeks pembangunan kota**: tingkat pembangunan kota asal (0 sampai 1).\n"
        "- **Skor kepuasan kerja**: makin rendah, cenderung makin ingin pindah.\n\n"
        "Prediksi hanya alat bantu, bukan dasar tunggal untuk keputusan tentang peserta."
    )
