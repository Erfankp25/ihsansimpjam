"""
Aplikasi Streamlit - Prediksi Status Pinjaman
Menggunakan model pipeline (preprocessing + classifier) hasil training di Google Colab.

Cara jalankan:
    streamlit run app.py

File yang harus ada di folder yang sama:
    - best_model_status_pinjaman.pkl
    - model_metadata.json
"""

import json
import os
import re

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ============================================================
# KONFIGURASI HALAMAN
# ============================================================
st.set_page_config(
    page_title="Prediksi Status Pinjaman",
    layout="wide",
)

MODEL_PATH = "best_model_status_pinjaman.pkl"
METADATA_PATH = "model_metadata.json"

# Pilihan kategori berdasarkan data training (dataset: dataset-klasifikasi-status-pinjaman)
CATEGORICAL_OPTIONS = {
    "status_pekerjaan": ["Bekerja", "Mahasiswa", "Wiraswasta"],
    "tipe_produk": ["Kartu Kredit", "Kredit Berjalan", "Pinjaman Pribadi"],
    "tujuan_pinjaman": ["Bisnis", "Konsolidasi Hutang", "Medis", "Pendidikan", "Pribadi", "Renovasi Rumah"],
}

# Batas nilai wajar untuk tiap fitur numerik: (min, max, step, tipe)
# Batas ini diambil dari rentang wajar dataset training, dipakai untuk validasi input,
# BUKAN untuk mengisi nilai default (field dibiarkan kosong agar user mengisi sendiri).
NUMERIC_RANGES = {
    "usia": (18, 70, 1, "int"),
    "lama_bekerja_tahun": (0.0, 40.0, 0.1, "float"),
    "pendapatan_tahunan": (15000, 300000, 1000, "int"),
    "skor_kredit": (300, 850, 1, "int"),
    "lama_riwayat_kredit_tahun": (0.0, 30.0, 0.1, "float"),
    "aset_tabungan": (0, 300000, 100, "int"),
    "hutang_saat_ini": (0, 165000, 100, "int"),
    "gagal_bayar_tercatat": (0, 1, 1, "int"),
    "tunggakan_2thn_terakhir": (0, 9, 1, "int"),
    "catatan_negatif": (0, 4, 1, "int"),
    "jumlah_pinjaman": (500, 100000, 100, "int"),
    "suku_bunga": (6.0, 23.0, 0.1, "float"),
    "rasio_hutang_terhadap_pendapatan": (0.0, 1.0, 0.01, "float"),
    "rasio_pinjaman_terhadap_pendapatan": (0.0, 2.5, 0.01, "float"),
    "rasio_pembayaran_terhadap_pendapatan": (0.0, 1.0, 0.01, "float"),
}

FEATURE_LABELS = {
    "usia": "Usia (tahun)",
    "status_pekerjaan": "Status Pekerjaan",
    "lama_bekerja_tahun": "Lama Bekerja",
    "pendapatan_tahunan": "Pendapatan Tahunan",
    "skor_kredit": "Skor Kredit",
    "lama_riwayat_kredit_tahun": "Lama Riwayat Kredit",
    "aset_tabungan": "Aset Tabungan",
    "hutang_saat_ini": "Hutang Saat Ini",
    "gagal_bayar_tercatat": "Gagal Bayar Tercatat (0/1)",
    "tunggakan_2thn_terakhir": "Tunggakan 2 Tahun Terakhir (jumlah)",
    "catatan_negatif": "Catatan Negatif (jumlah)",
    "tipe_produk": "Tipe Produk",
    "tujuan_pinjaman": "Tujuan Pinjaman",
    "jumlah_pinjaman": "Jumlah Pinjaman",
    "suku_bunga": "Suku Bunga (%)",
    "rasio_hutang_terhadap_pendapatan": "Rasio Hutang / Pendapatan",
    "rasio_pinjaman_terhadap_pendapatan": "Rasio Pinjaman / Pendapatan",
    "rasio_pembayaran_terhadap_pendapatan": "Rasio Pembayaran / Pendapatan",
}

# Teks bantuan (help tooltip) berisi rentang wajar + contoh nilai realistis dari dataset training,
# supaya user tahu kira-kira harus mengisi apa tanpa field ter-prefill otomatis.
FEATURE_HELP = {
    "usia": "Rentang wajar: 18 - 70 tahun. Contoh: 30",
    "lama_bekerja_tahun": "Rentang wajar: 0 - 40 tahun. Contoh: 5 tahun 0 bulan",
    "pendapatan_tahunan": "Rentang wajar: Rp15.000.000 - Rp300.000.000 / tahun. Contoh: Rp42.000.000",
    "skor_kredit": "Rentang wajar: 300 - 850. Contoh: 640",
    "lama_riwayat_kredit_tahun": "Rentang wajar: 0 - 30 tahun. Contoh: 6 tahun 0 bulan",
    "aset_tabungan": "Rentang wajar: Rp0 - Rp300.000.000. Contoh: Rp600.000",
    "hutang_saat_ini": "Rentang wajar: Rp0 - Rp165.000.000. Contoh: Rp10.500.000",
    "gagal_bayar_tercatat": "Isi 0 jika tidak pernah gagal bayar, 1 jika pernah tercatat gagal bayar.",
    "tunggakan_2thn_terakhir": "Jumlah tunggakan dalam 2 tahun terakhir. Rentang wajar: 0 - 9. Contoh: 0",
    "catatan_negatif": "Jumlah catatan negatif pada riwayat kredit. Rentang wajar: 0 - 4. Contoh: 0",
    "jumlah_pinjaman": "Rentang wajar: Rp500.000 - Rp100.000.000. Contoh: Rp5.000.000",
    "suku_bunga": "Rentang wajar: 6% - 23%. Contoh: 15",
    "rasio_hutang_terhadap_pendapatan": "Rentang wajar: 0.0 - 1.0. Contoh: 0.30",
    "rasio_pinjaman_terhadap_pendapatan": "Rentang wajar: 0.0 - 2.5. Contoh: 0.30",
    "rasio_pembayaran_terhadap_pendapatan": "Rentang wajar: 0.0 - 1.0. Contoh: 0.15",
}

# Contoh nilai singkat untuk placeholder field numerik biasa (bukan currency/duration).
FEATURE_EXAMPLE = {
    "usia": "30",
    "skor_kredit": "640",
    "gagal_bayar_tercatat": "0",
    "tunggakan_2thn_terakhir": "0",
    "catatan_negatif": "0",
    "suku_bunga": "15",
    "rasio_hutang_terhadap_pendapatan": "0.30",
    "rasio_pinjaman_terhadap_pendapatan": "0.30",
    "rasio_pembayaran_terhadap_pendapatan": "0.15",
}

# Kolom uang di dataset tersimpan dalam skala ribuan rupiah.
# Contoh: user mengisi Rp 10.000.000, model menerima 10000.
CURRENCY_FEATURES = {
    "pendapatan_tahunan",
    "aset_tabungan",
    "hutang_saat_ini",
    "jumlah_pinjaman",
}

# Kolom durasi yang lebih mudah diisi sebagai Tahun + Bulan.
DURATION_FEATURES = {
    "lama_bekerja_tahun",
    "lama_riwayat_kredit_tahun",
}


# ============================================================
# LOAD MODEL & METADATA (di-cache supaya tidak reload tiap interaksi)
# ============================================================
@st.cache_resource
def load_model(path):
    return joblib.load(path)


@st.cache_data
def load_metadata(path):
    with open(path, "r") as f:
        return json.load(f)


def check_files_exist():
    missing = []
    if not os.path.exists(MODEL_PATH):
        missing.append(MODEL_PATH)
    if not os.path.exists(METADATA_PATH):
        missing.append(METADATA_PATH)
    return missing


# ============================================================
# HELPER INPUT USER FRIENDLY
# ============================================================
def format_rupiah(amount: int | float) -> str:
    """Ubah angka menjadi format Rupiah Indonesia, contoh: Rp 10.000."""
    try:
        amount_int = int(round(float(amount)))
    except (TypeError, ValueError):
        amount_int = 0
    return "Rp " + f"{amount_int:,}".replace(",", ".")


def parse_rupiah(value: str):
    """Ambil angka dari input Rupiah. Contoh: 'Rp 10.000' -> 10000. Kosong -> None."""
    digits = re.sub(r"[^0-9]", "", str(value or ""))
    return int(digits) if digits else None


def sync_currency_format(key: str) -> None:
    """Format ulang isi text_input menjadi Rupiah setelah user selesai mengetik."""
    raw_value = st.session_state.get(key, "")
    parsed = parse_rupiah(raw_value)
    st.session_state[key] = format_rupiah(parsed) if parsed is not None else ""


def currency_input(label: str, feat: str):
    """
    Input uang ramah pengguna. Field dibiarkan kosong di awal.
    User mengisi Rupiah penuh di layar, lalu dikonversi ke skala dataset/model.
    Mengembalikan None jika belum diisi.
    """
    key = f"currency_{feat}"

    if key not in st.session_state:
        st.session_state[key] = ""

    st.text_input(
        f"{label} (Rp)",
        key=key,
        placeholder="Contoh: Rp 10.000.000",
        help=FEATURE_HELP.get(feat, ""),
        on_change=sync_currency_format,
        args=(key,),
    )

    rupiah_value = parse_rupiah(st.session_state.get(key, ""))
    if rupiah_value is None:
        return None
    # Dataset/model memakai skala ribuan rupiah.
    return round(rupiah_value / 1000, 3)


def duration_input(label: str, feat: str, lo: float, hi: float):
    """
    Input durasi sebagai Tahun + Bulan agar user tidak perlu mengisi 6.1 / 2.917.
    Field 'Tahun' dibiarkan kosong; 'Bulan' default 0 (opsional).
    Mengembalikan None jika 'Tahun' belum diisi.
    """
    key_year = f"{feat}_tahun"
    key_month = f"{feat}_bulan"

    max_year = int(np.floor(hi))
    min_year = int(np.floor(lo))

    st.markdown(f"**{label}**")
    st.caption(FEATURE_HELP.get(feat, ""))
    year_col, month_col = st.columns(2)
    years = year_col.number_input(
        "Tahun",
        min_value=min_year,
        max_value=max_year,
        value=None,
        step=1,
        key=key_year,
        placeholder="Contoh: 5",
    )
    months = month_col.number_input(
        "Bulan",
        min_value=0,
        max_value=11,
        value=0,
        step=1,
        key=key_month,
    )
    if years is None:
        return None
    return round(float(years) + (float(months) / 12.0), 6)


def render_numeric_input(feat: str):
    """Render input numerik sesuai jenis fitur. Semua field dibiarkan kosong (None) di awal."""
    lo, hi, step, tipe = NUMERIC_RANGES.get(feat, (0, 100, 1, "float"))
    label = FEATURE_LABELS.get(feat, feat)

    if feat in CURRENCY_FEATURES:
        return currency_input(label, feat)

    if feat in DURATION_FEATURES:
        return duration_input(label, feat, lo, hi)

    example = FEATURE_EXAMPLE.get(feat, "")
    placeholder = f"Contoh: {example}" if example else None

    if tipe == "int":
        return st.number_input(
            label,
            min_value=int(lo),
            max_value=int(hi),
            value=None,
            step=int(step),
            help=FEATURE_HELP.get(feat, ""),
            placeholder=placeholder,
            key=f"num_{feat}",
        )

    return st.number_input(
        label,
        min_value=float(lo),
        max_value=float(hi),
        value=None,
        step=float(step),
        help=FEATURE_HELP.get(feat, ""),
        placeholder=placeholder,
        key=f"num_{feat}",
    )


# ============================================================
# HALAMAN UTAMA
# ============================================================
st.title("Prediksi Status Pinjaman")
st.caption("Dashboard prediksi menggunakan model terbaik hasil perbandingan 5 algoritma di Google Colab.")

missing_files = check_files_exist()
if missing_files:
    st.error(
        "File berikut tidak ditemukan di folder aplikasi: "
        + ", ".join(missing_files)
        + ". Pastikan file .pkl dan .json hasil download dari Colab diletakkan satu folder dengan app.py."
    )
    st.stop()

model = load_model(MODEL_PATH)
metadata = load_metadata(METADATA_PATH)

numeric_features = metadata["numeric_features"]
categorical_features = metadata["categorical_features"]
all_features = numeric_features + categorical_features

with st.expander("Info Model", expanded=False):
    col1, col2, col3 = st.columns(3)
    col1.metric("Model Terbaik", metadata.get("best_model_name", "-"))
    col2.metric("F1-macro (CV, mean)", f"{metadata.get('cv_f1_macro_mean', 0):.4f}")
    col3.metric("F1-macro (Test Holdout)", f"{metadata.get('holdout_test_f1_macro', 0):.4f}")
    st.write(f"Akurasi test holdout: {metadata.get('holdout_test_accuracy', 0):.4f}")
    st.write(f"Random seed training: {metadata.get('seed', '-')}")

tab_manual, tab_batch = st.tabs(["Input Manual", "Upload CSV (Batch)"])

# ============================================================
# TAB 1: INPUT MANUAL (satu data baru)
# ============================================================
with tab_manual:
    st.subheader("Masukkan Data Nasabah Baru")
    st.info(
        "Semua kolom wajib diisi. Kolom nominal menggunakan format Rupiah. "
        "Untuk lama bekerja dan lama riwayat kredit, isi dalam Tahun dan Bulan. "
        "Arahkan kursor ke ikon (?) di sebelah tiap kolom untuk melihat rentang wajar dan contoh nilai."
    )

    input_values = {}

    st.markdown("#### Data Numerik")
    col_a, col_b, col_c = st.columns(3)
    columns_cycle = [col_a, col_b, col_c]

    for i, feat in enumerate(numeric_features):
        target_col = columns_cycle[i % 3]
        with target_col:
            input_values[feat] = render_numeric_input(feat)

    st.markdown("---")
    st.markdown("#### Data Kategorikal")
    col_d, col_e, col_f = st.columns(3)
    cat_columns_cycle = [col_d, col_e, col_f]
    for i, feat in enumerate(categorical_features):
        options = CATEGORICAL_OPTIONS.get(feat, [])
        label = FEATURE_LABELS.get(feat, feat)
        target_col = cat_columns_cycle[i % 3]
        input_values[feat] = target_col.selectbox(
            label,
            options=options,
            index=None,
            placeholder="Pilih salah satu",
        )

    submitted = st.button("Prediksi", type="primary", use_container_width=True)

    if submitted:
        missing = [
            FEATURE_LABELS.get(feat, feat)
            for feat, val in input_values.items()
            if val is None
        ]

        if missing:
            st.warning("Kolom berikut belum diisi: " + ", ".join(missing))
        else:
            input_df = pd.DataFrame([input_values])[all_features]

            prediction = model.predict(input_df)[0]
            proba = None
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(input_df)[0]

            st.markdown("### Hasil Prediksi")

            if prediction == 1:
                st.success(f"Prediksi: LANCAR (kelas {prediction})")
            else:
                st.error(f"Prediksi: TIDAK LANCAR / BERISIKO (kelas {prediction})")

            if proba is not None:
                kelas_terprediksi_idx = list(model.classes_).index(prediction)
                confidence = proba[kelas_terprediksi_idx]
                st.write(f"Tingkat keyakinan model: **{confidence:.2%}**")

            with st.expander("Lihat data input yang dipakai untuk prediksi"):
                st.dataframe(input_df, hide_index=True)

# ============================================================
# TAB 2: UPLOAD CSV UNTUK PREDIKSI BATCH
# ============================================================
with tab_batch:
    st.subheader("Prediksi Batch dari File CSV")
    st.write(
        "Upload file CSV berisi data baru. Kolom yang dibutuhkan: "
        + ", ".join(all_features)
    )
    st.caption(
        "Catatan: untuk upload CSV, gunakan format kolom dataset/model. "
        "Kolom uang tetap memakai skala dataset, bukan format Rupiah bertitik."
    )

    uploaded_csv = st.file_uploader("Pilih file CSV", type=["csv"])

    if uploaded_csv is not None:
        try:
            batch_df = pd.read_csv(uploaded_csv)
        except Exception as e:
            st.error(f"Gagal membaca file CSV: {e}")
            st.stop()

        missing_cols = [c for c in all_features if c not in batch_df.columns]
        if missing_cols:
            st.error(f"Kolom berikut tidak ditemukan di file CSV: {missing_cols}")
        else:
            batch_input = batch_df[all_features].copy()

            batch_pred = model.predict(batch_input)
            result_df = batch_df.copy()
            result_df["prediksi_status_pinjaman"] = batch_pred

            if hasattr(model, "predict_proba"):
                batch_proba = model.predict_proba(batch_input)
                for idx, cls in enumerate(model.classes_):
                    result_df[f"prob_kelas_{cls}"] = batch_proba[:, idx]

            st.success(f"Berhasil memprediksi {len(result_df)} baris data.")
            st.dataframe(result_df, hide_index=True)

            csv_output = result_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Hasil Prediksi (CSV)",
                data=csv_output,
                file_name="hasil_prediksi_status_pinjaman.csv",
                mime="text/csv",
            )
