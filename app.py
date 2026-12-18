"""LabMate UV-Vis
Aplikasi pengolahan data spektrofotometri UV-Vis berbasis Streamlit.
"""

import hashlib
import sqlite3
from datetime import datetime, timedelta, timezone
from itertools import combinations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# KONFIGURASI
# ============================================================
DB = "riwayat.db"
ULANGAN = ["A1", "A2", "A3"]
WIB = timezone(timedelta(hours=7))

st.set_page_config(
    page_title="LabMate UV-Vis",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# FUNGSI PERHITUNGAN
# ============================================================
def regresi(x, y):
    """Regresi linear y = slope*x + intersep. Mengembalikan (slope, intersep, R2)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None

    slope, intersep = np.polyfit(x, y, 1)
    prediksi = intersep + slope * x
    ss_res = np.sum((y - prediksi) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)

    if ss_tot == 0:
        return None

    r2 = 1 - (ss_res / ss_tot)
    return float(slope), float(intersep), float(r2)


def cari_kombinasi(data, berurutan=True):
    """Mencari kandidat subset minimal 3 titik untuk pemeriksaan, bukan menghapus data otomatis."""
    hasil = []
    n = len(data)

    for jumlah in range(3, n + 1):
        if berurutan:
            pilihan = [
                tuple(range(i, i + jumlah))
                for i in range(n - jumlah + 1)
            ]
        else:
            pilihan = combinations(range(n), jumlah)

        for indeks in pilihan:
            subset = data.iloc[list(indeks)]
            hasil_regresi = regresi(
                subset["Konsentrasi"],
                subset["Rata-rata"],
            )
            if hasil_regresi and hasil_regresi[0] > 0:
                hasil.append(
                    {
                        "Jumlah data": jumlah,
                        "idx": indeks,
                        "Slope": hasil_regresi[0],
                        "Intersep": hasil_regresi[1],
                        "R2": hasil_regresi[2],
                        "Konsentrasi dipakai": ", ".join(
                            f"{nilai:g}" for nilai in subset["Konsentrasi"]
                        ),
                    }
                )

    return pd.DataFrame(hasil)


def rekomendasi(tabel, target=None):
    """Memilih kombinasi dengan R2 tertinggi; jika seri, memilih titik terbanyak."""
    if tabel.empty:
        return None, False

    nilai_maks = tabel["R2"].max()
    kandidat_terbaik = tabel[
        np.isclose(tabel["R2"], nilai_maks, rtol=1e-10, atol=1e-12)
    ]
    baris = kandidat_terbaik.sort_values(
        ["Jumlah data", "R2"],
        ascending=[False, False],
    ).iloc[0]
    memenuhi = target is None or bool(baris["R2"] >= target)
    return baris, memenuhi


def olah_ulangan(data, blanko=0.0):
    """Menghitung rata-rata terkoreksi blanko, SD, dan %RSD."""
    hasil = data.copy()
    ulang = hasil[ULANGAN].apply(pd.to_numeric, errors="coerce")
    rata_asli = ulang.mean(axis=1)
    hasil["Rata-rata"] = rata_asli - blanko
    hasil["SD"] = ulang.std(axis=1)
    hasil["%RSD"] = np.where(
        rata_asli != 0,
        hasil["SD"] / rata_asli.abs() * 100,
        np.nan,
    )
    return hasil


def sidik_data(data):
    """Membuat penanda agar model kalibrasi tidak dipakai setelah data standar berubah."""
    teks = data.to_json(orient="split", double_precision=10)
    return hashlib.sha256(teks.encode("utf-8")).hexdigest()


# ============================================================
# DATABASE RIWAYAT
# ============================================================
def buka_db():
    koneksi = sqlite3.connect(DB)
    koneksi.execute(
        """
        CREATE TABLE IF NOT EXISTS riwayat (
            waktu TEXT,
            analis TEXT,
            sampel TEXT,
            persamaan TEXT,
            r2 REAL,
            absorbansi REAL,
            c_terukur REAL,
            fp REAL,
            c_asli REAL,
            satuan TEXT,
            keterangan TEXT
        )
        """
    )
    return koneksi


def simpan_riwayat(baris):
    koneksi = buka_db()
    with koneksi:
        koneksi.executemany(
            "INSERT INTO riwayat VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            baris,
        )
    koneksi.close()


def baca_riwayat():
    koneksi = buka_db()
    data = pd.read_sql_query(
        "SELECT * FROM riwayat ORDER BY waktu DESC",
        koneksi,
    )
    koneksi.close()
    return data


def hapus_riwayat():
    koneksi = buka_db()
    with koneksi:
        koneksi.execute("DELETE FROM riwayat")
    koneksi.close()


# ============================================================
# GAYA TAMPILAN - NAVY BLUE
# ============================================================
st.markdown(
    """
    <style>
    :root {
        --navy: #17365D;
        --navy-deep: #102A49;
        --blue: #2F6598;
        --blue-soft: #EAF1F8;
        --ink: #203247;
        --muted: #68798C;
        --line: #E2E9F0;
    }

    .stApp {
        background: #F5F7FA;
        color: var(--ink);
    }

    [data-testid="stHeader"] {
        background: rgba(245, 247, 250, 0.92);
    }

    [data-testid="stSidebar"] {
        background: #EDF2F7;
        border-right: 1px solid #DDE6EF;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #30465E;
    }

    .brand-card {
        background: linear-gradient(135deg, #102A49 0%, #1D4773 100%);
        padding: 26px 28px;
        border-radius: 18px;
        margin-bottom: 22px;
        color: white;
        box-shadow: 0 8px 22px rgba(16, 42, 73, 0.13);
    }

    .brand-eyebrow {
        color: #C7D8E9;
        font-size: 0.75rem;
        letter-spacing: 0.13em;
        font-weight: 700;
        text-transform: uppercase;
        margin-bottom: 8px;
    }

    .brand-title {
        color: #FFFFFF;
        font-size: 2.1rem;
        line-height: 1.15;
        font-weight: 800;
        margin: 0;
    }

    .brand-subtitle {
        color: #E0EAF4;
        font-size: 0.98rem;
        margin-top: 9px;
    }

    .section-kicker {
        color: #56718E;
        font-size: 0.76rem;
        font-weight: 750;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        margin-bottom: 5px;
    }

    .metric-card {
        background: #FFFFFF;
        border: 1px solid #E2E9F0;
        border-left: 5px solid #315F8C;
        border-radius: 13px;
        padding: 15px 17px;
        min-height: 112px;
        box-shadow: 0 3px 12px rgba(23, 54, 93, 0.04);
    }

    .metric-label {
        color: #65788D;
        font-size: 0.82rem;
        margin-bottom: 8px;
    }

    .metric-value {
        color: #17365D;
        font-size: 1.8rem;
        font-weight: 800;
        line-height: 1.1;
    }

    .metric-note {
        color: #8392A2;
        font-size: 0.73rem;
        margin-top: 6px;
    }

    .info-card {
        background: #FFFFFF;
        border: 1px solid #E2E9F0;
        border-radius: 14px;
        padding: 18px;
        min-height: 125px;
        box-shadow: 0 3px 12px rgba(23, 54, 93, 0.035);
    }

    .info-card-title {
        color: #17365D;
        font-weight: 750;
        font-size: 1rem;
        margin-bottom: 7px;
    }

    .info-card-text {
        color: #68798C;
        font-size: 0.86rem;
        line-height: 1.5;
    }

    div.stButton > button,
    div.stDownloadButton > button {
        border-radius: 9px;
        font-weight: 650;
        border: 1px solid #C9D6E4;
    }

    div.stButton > button[kind="primary"] {
        background: #17365D;
        border-color: #17365D;
    }

    div.stButton > button[kind="primary"]:hover {
        background: #244D78;
        border-color: #244D78;
    }

    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E2E9F0;
        border-left: 4px solid #315F8C;
        border-radius: 12px;
        padding: 12px 15px;
        box-shadow: 0 3px 12px rgba(23, 54, 93, 0.035);
    }

    [data-testid="stMetricLabel"] {
        color: #65788D;
    }

    [data-testid="stMetricValue"] {
        color: #17365D;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid #E2E9F0;
        border-radius: 10px;
        overflow: hidden;
    }

    .small-footer {
        color: #8795A4;
        font-size: 0.75rem;
        text-align: center;
        padding: 22px 0 8px 0;
    }

    h1, h2, h3 {
        color: #17365D;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SIDEBAR DAN IDENTITAS ANALISIS
# ============================================================
with st.sidebar:
    st.markdown("## 🧪 LabMate UV-Vis")
    st.caption("UV-Visible Spectrophotometry")
    st.divider()

    menu = st.radio(
        "NAVIGASI UTAMA",
        [
            "Dashboard",
            "Pengenceran",
            "Data Standar",
            "Kurva Kalibrasi",
            "Analisis Sampel",
            "Riwayat Analisis",
        ],
        key="menu_utama",
    )

    st.divider()
    st.markdown("**Pengaturan analisis**")
    satuan = st.selectbox(
        "Satuan konsentrasi",
        ["ppm", "mg/L", "µg/mL", "mM", "M"],
        key="satuan_global",
    )
    analis = st.text_input(
        "Nama analis",
        placeholder="Masukkan nama analis",
        key="nama_analis",
    )
    st.caption("Masukkan data absorbansi dengan titik untuk angka desimal.")
    st.divider()
    st.caption("LabMate UV-Vis · Versi tampilan navy")


# ============================================================
# DATA STANDAR - DISIMPAN DALAM SESSION STATE
# ============================================================
contoh_standar = pd.DataFrame(
    {
        "Konsentrasi": [2.0, 4.0, 6.0, 8.0, 10.0],
        "A1": [0.152, 0.301, 0.449, 0.602, 0.748],
        "A2": [0.154, 0.303, 0.451, 0.600, 0.750],
        "A3": [0.153, 0.302, 0.450, 0.601, 0.749],
    }
)

if "data_standar" not in st.session_state:
    st.session_state.data_standar = contoh_standar.copy()

if "blanko" not in st.session_state:
    st.session_state.blanko = 0.0

if "model_kalibrasi" not in st.session_state:
    st.session_state.model_kalibrasi = None

if "sidik_model" not in st.session_state:
    st.session_state.sidik_model = None


# ============================================================
# HEADER UMUM
# ============================================================
def tampilkan_header(judul, deskripsi):
    st.markdown(
        f"""
        <div class="brand-card">
            <div class="brand-eyebrow">Laboratory Data Analysis System</div>
            <div class="brand-title">🧪 {judul}</div>
            <div class="brand-subtitle">{deskripsi}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def tampilkan_kartu(label, nilai, catatan=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{nilai}</div>
            <div class="metric-note">{catatan}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# HALAMAN DASHBOARD
# ============================================================
if menu == "Dashboard":
    tampilkan_header(
        "LabMate UV-Vis",
        "Your laboratory assistant for UV-Visible spectrophotometry data analysis.",
    )

    riwayat_dashboard = baca_riwayat()
    jumlah_analisis = len(riwayat_dashboard)
    jumlah_sampel = (
        riwayat_dashboard["sampel"].nunique()
        if not riwayat_dashboard.empty
        else 0
    )
    jumlah_kurva = (
        riwayat_dashboard["persamaan"].nunique()
        if not riwayat_dashboard.empty
        else 0
    )
    analisis_terakhir = (
        riwayat_dashboard.iloc[0]["waktu"]
        if not riwayat_dashboard.empty
        else "Belum ada"
    )

    st.markdown('<div class="section-kicker">Overview</div>', unsafe_allow_html=True)
    st.subheader("Ringkasan aktivitas analisis")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        tampilkan_kartu("Total hasil tersimpan", jumlah_analisis, "Jumlah catatan dalam riwayat")
    with k2:
        tampilkan_kartu("Sampel tercatat", jumlah_sampel, "Nama sampel unik")
    with k3:
        tampilkan_kartu("Kurva kalibrasi", jumlah_kurva, "Persamaan unik yang tersimpan")
    with k4:
        tampilkan_kartu("Aktivitas terakhir", analisis_terakhir, "Waktu penyimpanan terbaru")

    st.write("")
    st.markdown('<div class="section-kicker">Analysis workspace</div>', unsafe_allow_html=True)
    st.subheader("Pilih fitur analisis")

    fitur = [
        (
            "Pengenceran larutan",
            "Hitung volume larutan stok untuk menyiapkan larutan standar.",
            "Pengenceran",
        ),
        (
            "Data absorbansi standar",
            "Masukkan konsentrasi dan tiga pengulangan absorbansi.",
            "Data Standar",
        ),
        (
            "Kurva kalibrasi",
            "Hitung persamaan regresi, R², dan tampilkan grafik kalibrasi.",
            "Kurva Kalibrasi",
        ),
        (
            "Analisis sampel",
            "Hitung konsentrasi sampel dan faktor pengencerannya.",
            "Analisis Sampel",
        ),
        (
            "Riwayat analisis",
            "Lihat, unduh, dan kelola hasil analisis yang tersimpan.",
            "Riwayat Analisis",
        ),
    ]

    baris_fitur = st.columns(3)
    for i, (nama_fitur, keterangan, tujuan) in enumerate(fitur):
        with baris_fitur[i % 3]:
            st.markdown(
                f"""
                <div class="info-card">
                    <div class="info-card-title">{nama_fitur}</div>
                    <div class="info-card-text">{keterangan}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            def pindah_menu(nama_menu):
                st.session_state.menu_utama = nama_menu

            st.button(
                f"Buka {nama_fitur}",
                key=f"buka_{i}",
                use_container_width=True,
                on_click=pindah_menu,
                args=(tujuan,),
            )

    st.write("")
    st.markdown('<div class="section-kicker">Recent activity</div>', unsafe_allow_html=True)
    st.subheader("Aktivitas terbaru")
    if riwayat_dashboard.empty:
        st.info("Belum ada hasil analisis yang tersimpan. Mulai dari menu Pengenceran atau Data Standar.")
    else:
        kolom_tampil = [
            "waktu",
            "analis",
            "sampel",
            "persamaan",
            "r2",
            "c_asli",
            "satuan",
        ]
        st.dataframe(
            riwayat_dashboard[kolom_tampil].head(5),
            hide_index=True,
            use_container_width=True,
        )


# ============================================================
# HALAMAN PENGENCERAN
# ============================================================
elif menu == "Pengenceran":
    tampilkan_header(
        "Dilution Calculator",
        "Perhitungan pengenceran larutan stok untuk menyiapkan larutan standar.",
    )
    st.subheader("Persamaan pengenceran")
    st.latex(r"C_1V_1 = C_2V_2")
    st.caption(
        "Hasil V1 adalah volume larutan stok yang dipipet. "
        "Tambahkan pelarut hingga mencapai volume akhir V2 pada labu ukur."
    )

    kolom1, kolom2 = st.columns(2)
    with kolom1:
        c1 = st.number_input(
            f"Konsentrasi stok, C1 ({satuan})",
            min_value=0.0,
            value=100.0,
            step=1.0,
        )
    with kolom2:
        v2 = st.number_input(
            "Volume akhir tiap larutan standar, V2 (mL)",
            min_value=0.0,
            value=10.0,
            step=1.0,
        )

    teks_target = st.text_input(
        f"Konsentrasi tujuan ({satuan}), pisahkan dengan koma",
        "2, 4, 6, 8, 10",
        help="Gunakan titik untuk desimal, misalnya 2.5, 5, 7.5.",
    )

    try:
        target_konsentrasi = [
            float(item.strip())
            for item in teks_target.split(",")
            if item.strip()
        ]
        input_valid = True
    except ValueError:
        target_konsentrasi = []
        input_valid = False
        st.error("Periksa input. Masukkan angka dan pisahkan dengan koma.")

    if input_valid and target_konsentrasi:
        if c1 <= 0 or v2 <= 0:
            st.warning("Konsentrasi stok dan volume akhir harus lebih dari 0.")
        elif any(nilai <= 0 or nilai > c1 for nilai in target_konsentrasi):
            st.warning(
                "Setiap konsentrasi tujuan harus lebih dari 0 dan tidak melebihi konsentrasi stok."
            )
        else:
            hasil_pengenceran = pd.DataFrame(
                {
                    f"Konsentrasi tujuan ({satuan})": target_konsentrasi,
                    "Volume stok dipipet (mL)": [
                        round(nilai * v2 / c1, 4)
                        for nilai in target_konsentrasi
                    ],
                    "Volume akhir (mL)": [v2] * len(target_konsentrasi),
                }
            )
            st.markdown("#### Hasil perhitungan")
            st.dataframe(
                hasil_pengenceran,
                hide_index=True,
                use_container_width=True,
            )
            st.download_button(
                "Unduh hasil pengenceran (CSV)",
                hasil_pengenceran.to_csv(index=False).encode("utf-8-sig"),
                "hasil_pengenceran_labmate.csv",
                "text/csv",
            )
    elif input_valid:
        st.info("Masukkan minimal satu konsentrasi tujuan.")


# ============================================================
# HALAMAN DATA STANDAR
# ============================================================
elif menu == "Data Standar":
    tampilkan_header(
        "Absorbance Data",
        "Masukkan data konsentrasi standar dan hasil pengukuran absorbansi.",
    )
    st.subheader("Data larutan standar")
    st.caption(
        "Data awal merupakan contoh latihan. Silakan ganti dengan data hasil pengukuranmu. "
        "Kamu dapat menambah atau menghapus baris."
    )

    blanko = st.number_input(
        "Absorbansi blanko (isi 0 jika alat sudah dinolkan)",
        min_value=0.0,
        value=float(st.session_state.blanko),
        format="%.4f",
        key="input_blanko",
    )
    st.session_state.blanko = blanko

    konfigurasi_angka = {
        kolom: st.column_config.NumberColumn(kolom, format="%.4f")
        for kolom in ULANGAN
    }
    konfigurasi_angka["Konsentrasi"] = st.column_config.NumberColumn(
        "Konsentrasi",
        format="%.4f",
        help=f"Konsentrasi larutan standar dalam {satuan}.",
    )

    data_edit = st.data_editor(
        st.session_state.data_standar,
        num_rows="dynamic",
        column_config=konfigurasi_angka,
        key="editor_standar",
        use_container_width=True,
    )
    st.session_state.data_standar = data_edit.copy()

    standar = olah_ulangan(data_edit, blanko)
    standar["Konsentrasi"] = pd.to_numeric(
        standar["Konsentrasi"],
        errors="coerce",
    )
    standar = (
        standar.dropna(subset=["Konsentrasi", "Rata-rata"])
        .sort_values("Konsentrasi")
        .reset_index(drop=True)
    )

    # Model sebelumnya tidak boleh digunakan jika data standar berubah.
    sidik_sekarang = sidik_data(standar[["Konsentrasi", "Rata-rata"]])
    if (
        st.session_state.sidik_model is not None
        and sidik_sekarang != st.session_state.sidik_model
    ):
        st.session_state.model_kalibrasi = None
        st.session_state.sidik_model = None
        st.warning(
            "Data standar berubah. Buat ulang kurva kalibrasi sebelum menghitung sampel."
        )

    st.markdown("#### Ringkasan hasil pengulangan")
    st.dataframe(
        standar,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Konsentrasi": st.column_config.NumberColumn(format="%.4f"),
            "Rata-rata": st.column_config.NumberColumn(format="%.4f"),
            "SD": st.column_config.NumberColumn(format="%.5f"),
            "%RSD": st.column_config.NumberColumn(format="%.3f"),
        },
    )

    st.info(
        "Rata-rata yang ditampilkan telah dikoreksi dengan mengurangi nilai blanko. "
        "SD dan %RSD dihitung dari tiga pembacaan absorbansi sebelum koreksi blanko."
    )


# ============================================================
# PERSIAPAN DATA STANDAR DAN MODEL UNTUK HALAMAN BERIKUTNYA
# ============================================================
data_standar_aktif = st.session_state.data_standar.copy()
blanko_aktif = float(st.session_state.blanko)
standar_aktif = olah_ulangan(data_standar_aktif, blanko_aktif)
standar_aktif["Konsentrasi"] = pd.to_numeric(
    standar_aktif["Konsentrasi"],
    errors="coerce",
)
standar_aktif = (
    standar_aktif.dropna(subset=["Konsentrasi", "Rata-rata"])
    .sort_values("Konsentrasi")
    .reset_index(drop=True)
)
sidik_aktif = sidik_data(standar_aktif[["Konsentrasi", "Rata-rata"]])

model_aktif = st.session_state.model_kalibrasi
if st.session_state.sidik_model != sidik_aktif:
    model_aktif = None
    st.session_state.model_kalibrasi = None
    st.session_state.sidik_model = None


# ============================================================
# HALAMAN KURVA KALIBRASI
# ============================================================
if menu == "Kurva Kalibrasi":
    tampilkan_header(
        "Calibration Curve",
        "Regresi linear sederhana untuk memperoleh persamaan kalibrasi dan nilai R².",
    )
    st.subheader("Pengaturan regresi linear")
    st.caption(
        "LabMate dapat membandingkan kombinasi minimal 3 titik standar dan "
        "menampilkan kombinasi dengan R² tertinggi. Tinjau kelayakan analitis sebelum digunakan."
    )

    if len(standar_aktif) < 3:
        st.warning("Masukkan minimal 3 data standar pada menu Data Standar.")
    elif len(standar_aktif) > 15:
        st.warning("Maksimal 15 data standar untuk fitur pemeriksaan kombinasi.")
    else:
        pilihan_data = st.radio(
            "Titik kalibrasi yang digunakan",
            [
                "Semua data (disarankan)",
                "Rekomendasi subset untuk pemeriksaan",
                "Pilih sendiri",
            ],
            horizontal=False,
        )

        indeks_semua = list(range(len(standar_aktif)))
        indeks_dipakai = indeks_semua

        if pilihan_data == "Rekomendasi subset untuk pemeriksaan":
            target_r2 = st.number_input(
                "Target R² (sebagai acuan evaluasi)",
                min_value=0.0,
                max_value=1.0,
                value=0.995,
                step=0.001,
                format="%.4f",
                help="Target ini digunakan sebagai acuan, bukan satu-satunya dasar pemilihan kurva.",
            )
            cara = st.radio(
                "Pola pencarian kombinasi",
                [
                    "Semua kombinasi (dapat membuang titik di posisi mana pun)",
                    "Konsentrasi berurutan",
                ],
                horizontal=False,
            )
            tabel_kandidat = cari_kombinasi(
                standar_aktif,
                cara == "Konsentrasi berurutan",
            )
            if tabel_kandidat.empty:
                st.error(
                    "Regresi tidak dapat dibuat. Periksa data dan pastikan terdapat "
                    "minimal 3 konsentrasi berbeda serta hubungan absorbansi-konsentrasi yang sesuai."
                )
            else:
                kandidat, memenuhi = rekomendasi(tabel_kandidat, target_r2)
                indeks_rekomendasi = list(kandidat["idx"])
                indeks_dibuang = [
                    i for i in indeks_semua if i not in indeks_rekomendasi
                ]
                konsentrasi_dipakai = [
                    f"{standar_aktif.loc[i, 'Konsentrasi']:g}" for i in indeks_rekomendasi
                ]
                konsentrasi_dibuang = [
                    f"{standar_aktif.loc[i, 'Konsentrasi']:g}" for i in indeks_dibuang
                ]

                st.markdown("#### Rekomendasi kombinasi dengan R² terbaik")
                if memenuhi:
                    st.success(
                        f"Kombinasi terbaik mencapai R² = {kandidat['R2']:.6f} "
                        f"dengan {int(kandidat['Jumlah data'])} titik standar."
                    )
                else:
                    st.warning(
                        f"Kombinasi dengan R² tertinggi adalah {kandidat['R2']:.6f}, "
                        f"masih di bawah target {target_r2:.4f}."
                    )

                st.write(
                    "**Konsentrasi yang digunakan:** "
                    + (", ".join(konsentrasi_dipakai) + f" {satuan}")
                )
                if konsentrasi_dibuang:
                    st.write(
                        "**Konsentrasi yang tidak digunakan:** "
                        + (", ".join(konsentrasi_dibuang) + f" {satuan}")
                    )
                else:
                    st.write("**Konsentrasi yang tidak digunakan:** Tidak ada; semua titik terpilih.")

                st.caption(
                    "Sistem selalu menggunakan minimal 3 titik. Jika beberapa kombinasi "
                    "memiliki R² yang sama, kombinasi dengan jumlah titik lebih banyak diprioritaskan."
                )

                with st.expander("Bandingkan kandidat terbaik berdasarkan jumlah titik"):
                    terbaik = (
                        tabel_kandidat.sort_values(
                            ["Jumlah data", "R2"],
                            ascending=[True, False],
                        )
                        .drop_duplicates("Jumlah data", keep="first")
                        .sort_values("Jumlah data")
                    )
                    st.dataframe(
                        terbaik[
                            ["Jumlah data", "Konsentrasi dipakai", "R2"]
                        ],
                        hide_index=True,
                        use_container_width=True,
                    )

                if st.checkbox(
                    "Gunakan kombinasi dengan R² terbaik setelah memeriksa titik yang dikeluarkan",
                    key="gunakan_rekomendasi_r2",
                ):
                    indeks_dipakai = indeks_rekomendasi

                st.warning(
                    "Penting: R² tertinggi tidak otomatis berarti kurva paling layak. "
                    "Jangan membuang titik hanya untuk menaikkan R². Titik hanya boleh "
                    "dikeluarkan jika ada alasan analitis yang dapat dipertanggungjawabkan "
                    "(misalnya kesalahan preparasi atau pengukuran yang terdokumentasi). "
                    "Periksa juga residual, rentang linear, dan hasil pengulangan."
                )

        elif pilihan_data == "Pilih sendiri":
            indeks_dipakai = st.multiselect(
                "Pilih minimal 3 titik standar",
                options=indeks_semua,
                default=indeks_semua,
                format_func=lambda i: (
                    f"{standar_aktif.loc[i, 'Konsentrasi']:g} {satuan}"
                ),
            )

        if len(indeks_dipakai) >= 3:
            data_terpilih = standar_aktif.iloc[indeks_dipakai]
            hasil_regresi = regresi(
                data_terpilih["Konsentrasi"],
                data_terpilih["Rata-rata"],
            )

            if hasil_regresi is None or hasil_regresi[0] <= 0:
                st.error(
                    "Regresi tidak dapat dibuat. Pilih minimal 3 titik dengan "
                    "variasi konsentrasi dan hubungan absorbansi-konsentrasi yang sesuai."
                )
            else:
                slope, intersep, r2 = hasil_regresi
                persamaan = (
                    f"y = {slope:.5f}x "
                    f"{'+' if intersep >= 0 else '-'} {abs(intersep):.5f}"
                )
                model_baru = {
                    "slope": slope,
                    "intersep": intersep,
                    "r2": r2,
                    "persamaan": persamaan,
                    "min": float(data_terpilih["Konsentrasi"].min()),
                    "max": float(data_terpilih["Konsentrasi"].max()),
                }

                st.session_state.model_kalibrasi = model_baru
                st.session_state.sidik_model = sidik_aktif
                model_aktif = model_baru

                st.markdown("#### Hasil regresi")
                metrik1, metrik2, metrik3 = st.columns(3)
                metrik1.metric("Slope", f"{slope:.6f}")
                metrik2.metric("Intersep", f"{intersep:.6f}")
                metrik3.metric("R²", f"{r2:.6f}")

                st.code(persamaan, language="text")
                st.caption(
                    f"Rentang konsentrasi yang digunakan: "
                    f"{model_baru['min']:g}–{model_baru['max']:g} {satuan}."
                )

                titik = standar_aktif[["Konsentrasi", "Rata-rata"]].copy()
                titik["Status"] = np.where(
                    titik.index.isin(indeks_dipakai),
                    "Digunakan",
                    "Tidak digunakan",
                )
                x_garis = np.linspace(
                    model_baru["min"],
                    model_baru["max"],
                    100,
                )
                garis = pd.DataFrame(
                    {
                        "Konsentrasi": x_garis,
                        "Absorbansi": intersep + slope * x_garis,
                    }
                )

                titik_chart = (
                    alt.Chart(titik)
                    .mark_circle(size=100)
                    .encode(
                        x=alt.X(
                            "Konsentrasi:Q",
                            title=f"Konsentrasi ({satuan})",
                        ),
                        y=alt.Y(
                            "Rata-rata:Q",
                            title="Absorbansi rata-rata terkoreksi",
                        ),
                        color=alt.Color(
                            "Status:N",
                            scale=alt.Scale(
                                domain=["Digunakan", "Tidak digunakan"],
                                range=["#244F7A", "#AAB6C2"],
                            ),
                        ),
                        tooltip=[
                            "Konsentrasi",
                            "Rata-rata",
                            "Status",
                        ],
                    )
                )
                garis_chart = (
                    alt.Chart(garis)
                    .mark_line(color="#D18A36", strokeWidth=3)
                    .encode(
                        x="Konsentrasi:Q",
                        y=alt.Y("Absorbansi:Q"),
                    )
                )
                st.altair_chart(
                    (titik_chart + garis_chart).properties(height=390),
                    use_container_width=True,
                )
        else:
            st.warning("Pilih minimal 3 titik standar.")


# ============================================================
# HALAMAN ANALISIS SAMPEL
# ============================================================
elif menu == "Analisis Sampel":
    tampilkan_header(
        "Sample Analysis",
        "Hitung konsentrasi sampel berdasarkan persamaan kurva kalibrasi.",
    )

    if model_aktif is None:
        st.warning(
            "Belum ada model kalibrasi yang valid atau data standar berubah. "
            "Buka menu Kurva Kalibrasi dan buat model terlebih dahulu."
        )
    else:
        st.markdown("#### Model kalibrasi aktif")
        c1, c2, c3 = st.columns(3)
        c1.metric("Slope", f"{model_aktif['slope']:.6f}")
        c2.metric("Intersep", f"{model_aktif['intersep']:.6f}")
        c3.metric("R²", f"{model_aktif['r2']:.6f}")
        st.code(model_aktif["persamaan"], language="text")

        st.caption(
            "FP = volume akhir / volume aliquot. Jika sampel tidak diencerkan, "
            "masukkan nilai volume yang sama pada kedua kolom."
        )

        contoh_sampel = pd.DataFrame(
            {
                "Nama sampel": ["Sampel 1"],
                "V pipet (mL)": [1.0],
                "V akhir (mL)": [10.0],
                "A1": [0.375],
                "A2": [0.377],
                "A3": [0.376],
            }
        )
        konfigurasi_sampel = {
            kolom: st.column_config.NumberColumn(kolom, format="%.4f")
            for kolom in ULANGAN
        }
        konfigurasi_sampel["Nama sampel"] = st.column_config.TextColumn(
            "Nama sampel"
        )
        konfigurasi_sampel["V pipet (mL)"] = st.column_config.NumberColumn(
            "V pipet (mL)",
            min_value=0.0,
            format="%.4f",
        )
        konfigurasi_sampel["V akhir (mL)"] = st.column_config.NumberColumn(
            "V akhir (mL)",
            min_value=0.0,
            format="%.4f",
        )

        data_sampel = st.data_editor(
            contoh_sampel,
            num_rows="dynamic",
            column_config=konfigurasi_sampel,
            key="editor_sampel",
            use_container_width=True,
        )

        hasil_sampel = olah_ulangan(data_sampel, blanko_aktif)
        for kolom in ["V pipet (mL)", "V akhir (mL)"]:
            hasil_sampel[kolom] = pd.to_numeric(
                hasil_sampel[kolom],
                errors="coerce",
            )

        hasil_sampel = hasil_sampel.dropna(
            subset=["Rata-rata", "V pipet (mL)", "V akhir (mL)"]
        )
        hasil_sampel = hasil_sampel[
            (hasil_sampel["V pipet (mL)"] > 0)
            & (hasil_sampel["V akhir (mL)"] >= hasil_sampel["V pipet (mL)"])
        ].copy()

        if hasil_sampel.empty:
            st.warning(
                "Lengkapi data sampel. Volume pipet harus lebih dari 0 "
                "dan tidak boleh melebihi volume akhir."
            )
        else:
            hasil_sampel["FP"] = (
                hasil_sampel["V akhir (mL)"]
                / hasil_sampel["V pipet (mL)"]
            )
            hasil_sampel["C terukur"] = (
                hasil_sampel["Rata-rata"] - model_aktif["intersep"]
            ) / model_aktif["slope"]
            hasil_sampel["C sampel asli"] = (
                hasil_sampel["C terukur"] * hasil_sampel["FP"]
            )
            hasil_sampel["Keterangan"] = np.where(
                hasil_sampel["C terukur"].between(
                    model_aktif["min"],
                    model_aktif["max"],
                ),
                "Dalam rentang kurva",
                "Di luar rentang kurva",
            )
            hasil_sampel["Nama sampel"] = (
                hasil_sampel["Nama sampel"]
                .fillna("Tanpa nama")
                .replace("", "Tanpa nama")
            )

            kolom_hasil = [
                "Nama sampel",
                "Rata-rata",
                "SD",
                "%RSD",
                "FP",
                "C terukur",
                "C sampel asli",
                "Keterangan",
            ]
            st.markdown("#### Hasil perhitungan sampel")
            st.dataframe(
                hasil_sampel[kolom_hasil],
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Rata-rata": st.column_config.NumberColumn(format="%.5f"),
                    "SD": st.column_config.NumberColumn(format="%.5f"),
                    "%RSD": st.column_config.NumberColumn(format="%.3f"),
                    "FP": st.column_config.NumberColumn(format="%.4f"),
                    "C terukur": st.column_config.NumberColumn(format="%.5f"),
                    "C sampel asli": st.column_config.NumberColumn(format="%.5f"),
                },
            )

            if (hasil_sampel["Keterangan"] != "Dalam rentang kurva").any():
                st.warning(
                    "Ada konsentrasi sampel yang berada di luar rentang kalibrasi. "
                    "Pertimbangkan pengenceran dan pengukuran ulang; jangan langsung "
                    "mengandalkan hasil ekstrapolasi."
                )

            if st.button(
                "Simpan hasil ke riwayat",
                type="primary",
                use_container_width=True,
            ):
                waktu = datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S")
                baris_riwayat = [
                    (
                        waktu,
                        analis,
                        str(baris["Nama sampel"]),
                        model_aktif["persamaan"],
                        float(model_aktif["r2"]),
                        float(baris["Rata-rata"]),
                        float(baris["C terukur"]),
                        float(baris["FP"]),
                        float(baris["C sampel asli"]),
                        satuan,
                        str(baris["Keterangan"]),
                    )
                    for _, baris in hasil_sampel.iterrows()
                ]
                simpan_riwayat(baris_riwayat)
                st.success("Hasil analisis berhasil disimpan.")


# ============================================================
# HALAMAN RIWAYAT
# ============================================================
elif menu == "Riwayat Analisis":
    tampilkan_header(
        "Analysis History",
        "Lihat dan unduh catatan hasil analisis yang pernah disimpan.",
    )

    riwayat = baca_riwayat()
    if riwayat.empty:
        st.info("Belum ada riwayat analisis yang tersimpan.")
    else:
        m1, m2 = st.columns(2)
        m1.metric("Jumlah catatan", len(riwayat))
        m2.metric("Jumlah sampel unik", riwayat["sampel"].nunique())

        st.markdown("#### Tabel riwayat")
        st.dataframe(
            riwayat,
            hide_index=True,
            use_container_width=True,
        )

        st.download_button(
            "Unduh riwayat sebagai CSV",
            riwayat.to_csv(index=False).encode("utf-8-sig"),
            "riwayat_labmate.csv",
            "text/csv",
            use_container_width=True,
        )

        with st.expander("Pengelolaan riwayat"):
            st.warning(
                "Penghapusan akan menghapus seluruh catatan riwayat dari database lokal aplikasi."
            )
            yakin = st.checkbox(
                "Saya memahami dan yakin ingin menghapus seluruh riwayat."
            )
            if st.button(
                "Hapus seluruh riwayat",
                disabled=not yakin,
            ):
                hapus_riwayat()
                st.success("Seluruh riwayat berhasil dihapus.")
                st.rerun()


# ============================================================
# CATATAN KAKI
# ============================================================
st.markdown(
    """
    <div class="small-footer">
        LabMate UV-Vis · Analytical Chemistry Data Assistant<br>
        Hasil perhitungan merupakan alat bantu pengolahan data dan perlu ditinjau
        sesuai prosedur analisis laboratorium.
    </div>
    """,
    unsafe_allow_html=True,
)
