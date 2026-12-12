"""
app.py
Dashboard interaktif: Seleksi Variabel Regresi Logistik dengan Simulated
Annealing dan Algoritma Genetika (studi kasus data WDBC).

Marsella Amelia | NRP 6003252004
Magister Statistika, Institut Teknologi Sepuluh Nopember
Mata kuliah Komputasi Statistika Intensif

Cara menjalankan secara lokal:
    pip install -r requirements.txt
    streamlit run app.py

Susunan berkas ini:
  1. Pengaturan halaman, tema, dan gaya (CSS)
  2. Pemuatan data dan hasil tersimpan (di-cache supaya pindah menu tidak
     menghitung ulang)
  3. Fungsi bantu: menjalankan SA/GA satu kali, menaksir model, membuat grafik
  4. Empat halaman: 01 Data & Statistik Deskriptif, 02 Eksperimen SA & GA,
     03 Model & Evaluasi, 04 Panduan
Semua perhitungan inti (data, BIC, Stepwise, SA, GA, ukuran prediksi) memakai
fungsi di seleksi.py, yang sama dengan Notebook 2 dan 3.
"""
import io
import json
import os
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from seleksi import (MAKS_VAR, Penilai, _sigmoid, algoritma_genetika,
                     nilai_prediksi, siapkan_data, simulated_annealing,
                     stepwise, taksir_firth, taksir_logistik)

# =============================================================================
# 1. PENGATURAN HALAMAN DAN GAYA
# =============================================================================
AKAR = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(AKAR, "data")
JATAH = 3000

JUDUL = "Seleksi Variabel pada Data Tumor Payudara"
JUDUL_LENGKAP = "Seleksi Variabel Regresi Logistik dengan Simulated Annealing dan Algoritma Genetika"
SUBJUDUL = ("Studi kasus klasifikasi tumor payudara pada data Wisconsin "
            "Diagnostic Breast Cancer (WDBC)")

# warna tema: putih hangat sebagai latar, blush hanya untuk sorotan
PUTIH_HANGAT = "#FFFCFD"
BLUSH, UNGU, ROSE, ABU = "#FBE8EF", "#514278", "#A93868", "#6B6B6B"
# warna dan pola garis per metode (SA, GA, Stepwise dibedakan warna + pola)
GAYA = {
    "SA": dict(color=ROSE, dash="solid"),
    "GA": dict(color=UNGU, dash="dash"),
    "Stepwise": dict(color=ABU, dash="dot"),
}
# warna tambahan untuk kurva pembanding (urutan dipakai bergantian)
WARNA_PEMBANDING = ["#E08A9E", "#8C7BB8", "#C9A227", "#3C8D8D", "#D2691E", "#2F6F9F"]

# parameter bawaan (sama dengan Notebook 2 dan 3)
BAWAAN = dict(alpha=0.95, p0=0.80, L=25, N=30, pc=0.80, pm=1 / 30, seed=1, ulangan=1,
              jatah=3000, maks_var=10, jalankan_sa=True, jalankan_ga=True)
PILIHAN = dict(alpha=[0.80, 0.95, 0.99], p0=[0.50, 0.80, 0.95],
               N=[10, 30, 50], pc=[0.10, 0.50, 0.80], pm=[0.0, 1 / 30, 0.20])


# Streamlit >= 1.46 memakai width="stretch"; versi lebih lama memakai **LEBAR
def _versi(v):
    return tuple(int(x) for x in v.split(".")[:2])


LEBAR = {"width": "stretch"} if _versi(st.__version__) >= (1, 46) else {"use_container_width": True}
LEBAR_ISI = {"width": "content"} if _versi(st.__version__) >= (1, 46) else {"use_container_width": False}

st.set_page_config(page_title="Seleksi Variabel SA & GA", page_icon="🧬",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stDataFrame {{ font-family: 'Inter', 'Segoe UI', Arial, sans-serif; }}
h1, h2, h3, h4 {{ font-family: 'Fraunces', Georgia, serif; color: {UNGU}; letter-spacing: -0.01em; }}
h3 {{ font-size: 1.35rem !important; margin-top: 1.1rem !important; }}
h4 {{ font-size: 1.08rem !important; }}
.block-container {{ padding-top: 1.1rem; padding-bottom: 2.5rem; max-width: 1250px; }}

/* kop: satu blok blush sebagai pembuka, tanpa grid ramai */
.kop {{
  background: linear-gradient(110deg, {BLUSH} 0%, #FFFFFF 85%);
  border-left: 6px solid {ROSE};
  border-radius: 14px; padding: 18px 26px 16px 26px; margin-bottom: 6px;
}}
.kop h1 {{ font-size: 1.8rem; margin: 0; line-height: 1.2; }}
.kop .sub {{ color: {ABU}; font-size: 0.95rem; margin: 4px 0 0 0; }}

.hasilbox {{ background: {BLUSH}; border-radius: 12px; padding: 14px 18px; margin: 10px 0;
  font-size: 1.0rem; line-height: 1.65; color: #3A2B4F; }}
.hasilbox b {{ color: {ROSE}; }}
.catatan {{ color: {ABU}; font-size: 0.88rem; }}
.label-acuan {{ display:inline-block; background:#F1EDF9; color:{UNGU}; border-radius:999px; padding:3px 12px; font-size:0.8rem; font-weight:600; }}
.label-run {{ display:inline-block; background:{BLUSH}; color:{ROSE}; border-radius:999px; padding:3px 12px; font-size:0.8rem; font-weight:600; }}

.alur {{ display:flex; flex-wrap:wrap; gap:6px; align-items:center; font-size:0.9rem; color:{UNGU}; margin: 4px 0 2px 0; }}
.alur span {{ background:#fff; border:1px solid rgba(169,56,104,0.30); border-radius:999px; padding:3px 12px; }}
.alur b {{ color:{ROSE}; }}

.bit {{ display:inline-block; width:24px; height:24px; line-height:24px; text-align:center; margin:2px;
        border-radius:6px; font-size:0.74rem; font-weight:600; border:1px solid rgba(81,66,120,0.20); background:#fff; color:#B5AEC4; cursor:default; }}
.bit.on {{ background:{ROSE}; color:#fff; border-color:{ROSE}; }}

/* sidebar sederhana */
[data-testid="stSidebar"] {{ background: #FFFFFF; border-right: 1px solid rgba(81,66,120,0.08); }}
.sb-status {{ color:{ABU}; font-size:0.8rem; margin-top:12px; }}

/* radio -> pil */
div[role="radiogroup"] label {{ background:#fff; border:1px solid rgba(81,66,120,0.20); border-radius:999px; padding:5px 14px 5px 10px; margin:3px 4px 3px 0;
  transition: all .15s ease; }}
div[role="radiogroup"] label:hover {{ border-color:{ROSE}; }}
div[role="radiogroup"] label:has(input:checked) {{ background:{ROSE}; border-color:{ROSE}; }}
div[role="radiogroup"] label:has(input:checked) p {{ color:#fff !important; font-weight:600; }}
[data-testid="stSidebar"] div[role="radiogroup"] {{ display:flex; flex-direction:column; }}
[data-testid="stSidebar"] div[role="radiogroup"] label {{ width:100%; padding:9px 14px; }}

button[kind="primary"] {{ background:{ROSE} !important; border:none !important; border-radius:10px !important; font-weight:600; }}
button[kind="secondary"] {{ border-radius:10px !important; border:1px solid rgba(81,66,120,0.25) !important; background:#fff !important; }}
button[kind="secondary"]:hover {{ border-color:{ROSE} !important; color:{ROSE} !important; }}

div[data-testid="stMetric"] {{ background:#fff; border-radius:12px; padding:8px 12px; border:1px solid rgba(81,66,120,0.10); border-left:4px solid {ROSE}; }}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {{ font-family:'Fraunces', Georgia, serif; color:{UNGU}; }}
.metrik-baris {{ display:flex; gap:10px; flex-wrap:wrap; margin-bottom: 8px; }}
.metrik {{ flex:1 1 42%; background:#fff; border-radius:12px; padding:10px 14px; border:1px solid rgba(81,66,120,0.10); border-left:4px solid {ROSE}; }}
.metrik.ungu {{ border-left-color:{UNGU}; }}
.metrik .lb {{ font-size:0.78rem; color:{ABU}; font-weight:600; }}
.metrik .nl {{ font-family:'Fraunces', Georgia, serif; font-size:1.7rem; color:{UNGU}; line-height:1.15; }}
.metrik .sb {{ font-size:0.76rem; color:{ABU}; }}

[data-testid="stExpander"] {{ background:#fff; border-radius:12px; border:1px solid rgba(81,66,120,0.10); }}
[data-testid="stDataFrame"] {{ border-radius:12px; overflow:hidden; border:1px solid rgba(81,66,120,0.10); }}
.stAlert {{ border-radius:12px; }}
</style>
""", unsafe_allow_html=True)


# =============================================================================
# 2. DATA DAN HASIL TERSIMPAN (di-cache)
# =============================================================================
@st.cache_data(show_spinner=False)
def muat_data():
    """Data WDBC: latih/uji 70:30 berstrata (seed 2026), x distandarkan dari data latih."""
    X_latih, X_uji, y_latih, y_uji, nama = siapkan_data(seed=2026, proporsi_uji=0.30)
    return X_latih, X_uji, y_latih, y_uji, nama


@st.cache_data(show_spinner=False)
def muat_data_asli():
    """Data skala asli (belum distandarkan) untuk halaman Kenali Data."""
    from sklearn.datasets import load_breast_cancer
    d = load_breast_cancer()
    df = pd.DataFrame(d.data, columns=[n.replace(" ", "_") for n in d.feature_names])
    df["kelas"] = np.where(d.target == 0, "Ganas", "Jinak")   # di sklearn 0 = malignant
    return df


def ke_dict(h, metode, seed, parameter, **par):
    """Mengubah hasil fungsi seleksi.py menjadi dict yang mudah disimpan/diplot."""
    riwayat = [float(v) for v in h["riwayat"]]
    bic = float(h["bic"])
    # evaluasi ke berapa BIC terbaik pertama kali tercatat (cara yang sama dengan Notebook 3)
    jatah = int(h["evaluasi"])
    r = riwayat if len(riwayat) >= jatah else [riwayat[0]] * (jatah - len(riwayat)) + riwayat
    eval_terbaik = int(np.argmax(np.array(r[:jatah]) <= bic + 1e-9)) + 1 if metode != "Stepwise" else int(h["evaluasi"])
    return dict(metode=metode, seed=seed, parameter=parameter, solusi="".join(map(str, h["solusi"])),
                bic=bic, riwayat=riwayat, evaluasi=int(h["evaluasi"]), waktu=float(h["waktu"]),
                eval_sampai_terbaik=eval_terbaik, **par)


@st.cache_data(show_spinner=False)
def hasil_stepwise(maks_var=MAKS_VAR):
    """Stepwise tidak acak, cukup dihitung sekali per batas variabel lalu disimpan di cache."""
    X_latih, X_uji, y_latih, y_uji, nama = muat_data()
    pen = Penilai(X_latih, y_latih)
    h = stepwise(pen, X_latih.shape[1], maks_var=maks_var)
    par = "maju-mundur, kriteria BIC" + ("" if maks_var == MAKS_VAR else f", ≤{maks_var} var")
    return ke_dict(h, "Stepwise", None, par)


@st.cache_data(show_spinner=False)
def acuan_tanpa_seleksi():
    """Dua titik acuan tanpa seleksi variabel: model kosong (hanya intersep) dan
    model penuh 30 variabel. Dipakai untuk menjawab 'tanpa SA/GA bagaimana?'."""
    X_latih, X_uji, y_latih, y_uji, nama = muat_data()
    pen = Penilai(X_latih, y_latih)
    p = X_latih.shape[1]
    kosong = np.zeros(p, dtype=np.uint8)
    penuh = np.ones(p, dtype=np.uint8)
    b0 = pen.bic(kosong)
    b1 = pen.bic(penuh)
    firth_penuh = pen.pakai_firth > 0
    u0 = nilai_prediksi(pen, kosong, X_uji, y_uji)
    u1 = nilai_prediksi(pen, penuh, X_uji, y_uji)
    return dict(bic_kosong=float(b0), bic_penuh=float(b1), firth_penuh=bool(firth_penuh),
                auc_kosong=float(u0["auc"]), auc_penuh=float(u1["auc"]),
                akurasi_kosong=float(u0["akurasi"]), akurasi_penuh=float(u1["akurasi"]))


@st.cache_data(show_spinner=False)
def muat_acuan():
    """Run acuan Notebook 2 (Stepwise, SA seed 1, GA seed 1). Dibaca dari
    data/acuan_notebook2.json; jika berkas tidak ada, dihitung sendiri."""
    jalur = os.path.join(DATA, "acuan_notebook2.json")
    if os.path.exists(jalur):
        with open(jalur) as f:
            d = json.load(f)
        keluar = {}
        for k, v in d.items():
            v = dict(v)
            v["metode"] = k
            r = v["riwayat"]
            if k != "Stepwise":
                rr = r if len(r) >= JATAH else [r[0]] * (JATAH - len(r)) + r
                v["eval_sampai_terbaik"] = int(np.argmax(np.array(rr[:JATAH]) <= v["bic"] + 1e-9)) + 1
            else:
                v["eval_sampai_terbaik"] = v["evaluasi"]
            keluar[k] = v
        return keluar, True
    X_latih, X_uji, y_latih, y_uji, nama = muat_data()
    p = X_latih.shape[1]
    keluar = {"Stepwise": hasil_stepwise()}
    pen = Penilai(X_latih, y_latih)
    keluar["SA"] = ke_dict(simulated_annealing(pen, p, np.random.default_rng(1), jatah=JATAH, alpha=0.95, p0=0.8),
                           "SA", 1, "alpha=0.95, p0=0.8", alpha=0.95, p0=0.8)
    pen = Penilai(X_latih, y_latih)
    keluar["GA"] = ke_dict(algoritma_genetika(pen, p, np.random.default_rng(1), jatah=JATAH, N=30, pc=0.8, pm=1 / 30),
                           "GA", 1, "N=30, pc=0.8, pm=1/30", N=30, pc=0.8, pm=1 / 30)
    return keluar, False


@st.cache_data(show_spinner=False)
def muat_skenario():
    """Hasil eksperimen 30 ulangan (data/hasil_skenario.csv dan pendampingnya)."""
    jalur = os.path.join(DATA, "hasil_skenario.csv")
    if not os.path.exists(jalur):
        return None
    hasil = pd.read_csv(jalur, dtype={"solusi": str})
    hasil["solusi"] = hasil["solusi"].str.zfill(30)
    kurva = None
    jalur_k = os.path.join(DATA, "kurva_konvergensi.npz")
    if os.path.exists(jalur_k):
        z = np.load(jalur_k, allow_pickle=False)
        kurva = {"kurva": z["kurva"], "label": z["label"].astype(str)}
    info = {}
    jalur_i = os.path.join(DATA, "info_skenario.json")
    if os.path.exists(jalur_i):
        with open(jalur_i) as f:
            info = json.load(f)
    return dict(hasil=hasil, kurva=kurva, info=info)


# =============================================================================
# 3. FUNGSI BANTU
# =============================================================================
def jalankan_satu(metode, seed, alpha=0.95, p0=0.8, N=30, pc=0.8, pm=1 / 30, L=25, jatah=JATAH, maks_var=MAKS_VAR):
    """Menjalankan SA atau GA satu kali dengan Penilai baru. Semua parameter bebas diatur;
    nilai bawaan sama dengan Notebook 2 dan 3."""
    X_latih, X_uji, y_latih, y_uji, nama = muat_data()
    p = X_latih.shape[1]
    pen = Penilai(X_latih, y_latih)
    rng = np.random.default_rng(int(seed))
    ekstra = ""
    if int(jatah) != JATAH:
        ekstra += f", jatah {int(jatah)}"
    if int(maks_var) != MAKS_VAR:
        ekstra += f", ≤{int(maks_var)} var"
    if metode == "SA":
        h = simulated_annealing(pen, p, rng, jatah=int(jatah), alpha=alpha, p0=p0, L=int(L), maks_var=int(maks_var))
        par = f"α={alpha:g}, p₀={p0:g}" + ("" if int(L) == 25 else f", L={int(L)}") + ekstra
        d = ke_dict(h, "SA", int(seed), par, alpha=alpha, p0=p0, L=int(L), jatah=int(jatah), maks_var=int(maks_var))
    else:
        h = algoritma_genetika(pen, p, rng, jatah=int(jatah), N=int(N), pc=pc, pm=pm, maks_var=int(maks_var))
        par = f"N={int(N)}, pc={pc:g}, pm={teks_pm(pm)}" + ekstra
        d = ke_dict(h, "GA", int(seed), par, N=int(N), pc=pc, pm=pm, jatah=int(jatah), maks_var=int(maks_var),
                    generasi=int(h["generasi"]))
    d["pakai_firth"] = int(pen.pakai_firth)
    d["model_unik"] = len(pen.cache)
    return d


def teks_pm(v):
    if v == 0:
        return "0 (tanpa mutasi)"
    if abs(v - 1 / 30) < 5e-4:
        return "1/30 ≈ 0,033"
    return f"{v:g}"


def jalankan_banyak(pilihan, seed_awal, ulangan, **par):
    """Menjalankan tiap metode terpilih untuk seed_awal, seed_awal+1, ..., sebanyak ulangan."""
    hasil = []
    for k in range(int(ulangan)):
        for m in pilihan:
            hasil.append(jalankan_satu(m, int(seed_awal) + k, **par))
    return hasil


def nama_variabel(solusi):
    nama = muat_data()[4]
    return [nama[i] for i, b in enumerate(solusi) if b == "1"]


def label_hasil(d):
    """Label pendek untuk legenda dan tabel."""
    if d["metode"] == "Stepwise":
        return "Stepwise"
    return f"{d['metode']} ({d['parameter']}) seed {d['seed']}"


def html_kromosom(solusi):
    """Deretan 30 bit; bit 1 disorot dan nama variabelnya muncul saat kursor diarahkan."""
    nama = muat_data()[4]
    kotak = []
    for i, b in enumerate(solusi):
        kelas = "bit on" if b == "1" else "bit"
        kotak.append(f'<span class="{kelas}" title="bit {i + 1}: {nama[i]}">{b}</span>')
    return '<div style="line-height:1.1">' + "".join(kotak) + "</div>"


def taksir_model(solusi):
    """Menaksir regresi logistik untuk satu deretan 0/1 pada data latih.
    Mengembalikan koefisien, SE (dari invers matriks informasi), odds ratio,
    interval kepercayaan Wald 95%, BIC latih, dan penanda apakah Firth dipakai."""
    X_latih, X_uji, y_latih, y_uji, nama = muat_data()
    idx = [i for i, b in enumerate(solusi) if b == "1"]
    Xs = np.column_stack([np.ones(len(y_latih)), X_latih[:, idx]])
    beta, ok = taksir_logistik(Xs, y_latih)
    firth = not ok
    if firth:
        beta = taksir_firth(Xs, y_latih)
    pr = _sigmoid(Xs @ beta)
    W = pr * (1 - pr)
    info = (Xs * W[:, None]).T @ Xs
    try:
        se = np.sqrt(np.diag(np.linalg.inv(info + 1e-10 * np.eye(len(beta)))))
    except np.linalg.LinAlgError:
        se = np.full(len(beta), np.nan)
    ll = float(np.sum(y_latih * (Xs @ beta) - np.logaddexp(0.0, Xs @ beta)))
    bic = -2 * ll + len(beta) * np.log(len(y_latih))
    tabel = pd.DataFrame({
        "Variabel": ["(intersep)"] + [nama[i] for i in idx],
        "Koefisien": beta, "SE": se, "z": beta / se,
        "p-value Wald": 2 * stats.norm.sf(np.abs(beta / se)),
        "Odds ratio (per 1 SD)": np.exp(beta),
        "OR bawah 95%": np.exp(beta - 1.96 * se), "OR atas 95%": np.exp(beta + 1.96 * se),
    })
    # VIF variabel terpilih
    if len(idx) >= 2:
        R = np.corrcoef(X_latih[:, idx].T)
        vif = np.diag(np.linalg.inv(R))
    else:
        vif = np.ones(len(idx))
    return dict(idx=idx, beta=beta, se=se, tabel=tabel, bic=bic, firth=firth,
                vif=pd.Series(vif, index=[nama[i] for i in idx]), loglik=ll)


def evaluasi_uji(solusi, batas=0.5):
    """Ukuran prediksi di data uji (171 pasien) dengan ambang 0,5 dan kurva ROC."""
    X_latih, X_uji, y_latih, y_uji, nama = muat_data()
    pen = Penilai(X_latih, y_latih)
    s = np.array([int(b) for b in solusi], dtype=np.uint8)
    ukur = nilai_prediksi(pen, s, X_uji, y_uji, batas=batas)
    beta = pen.koefisien(s)
    idx = np.flatnonzero(s)
    prob = _sigmoid(np.column_stack([np.ones(len(y_uji)), X_uji[:, idx]]) @ beta)
    tebak = (prob >= batas).astype(int)
    cm = np.array([[np.sum((tebak == 0) & (y_uji == 0)), np.sum((tebak == 1) & (y_uji == 0))],
                   [np.sum((tebak == 0) & (y_uji == 1)), np.sum((tebak == 1) & (y_uji == 1))]])
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y_uji, prob)
    return dict(ukur=ukur, cm=cm, fpr=fpr, tpr=tpr, prob=prob)


def gaya_fig(fig, tinggi=430, judul=None):
    """Tampilan grafik yang seragam: panel putih, font mudah dibaca saat diproyeksikan."""
    fig.update_layout(
        height=tinggi, template="plotly_white", paper_bgcolor="#fff", plot_bgcolor="#fff",
        font=dict(family="Inter, Segoe UI, Arial", size=14, color="#2B2140"),
        title=dict(text=judul, font=dict(family="Fraunces, Source Serif 4, Georgia, serif", size=19, color=UNGU), x=0, xanchor="left") if judul else None,
        hovermode="closest",
        margin=dict(l=50, r=20, t=50 if judul else 25, b=85),
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0, font=dict(size=12)),
        hoverlabel=dict(bgcolor="#fff"),
    )
    fig.update_xaxes(gridcolor="rgba(81,66,120,0.10)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(81,66,120,0.10)", zeroline=False)
    return fig


def tombol_unduh_fig(fig, nama_berkas, kunci):
    """Unduh grafik sebagai berkas HTML interaktif (PNG bisa lewat ikon kamera di pojok grafik)."""
    html = fig.to_html(include_plotlyjs="cdn", full_html=True)
    st.download_button("Unduh grafik (HTML)", data=html, file_name=nama_berkas,
                       mime="text/html", key=kunci)


def tombol_unduh_csv(df, nama_berkas, kunci, label="Unduh tabel (CSV)"):
    st.download_button(label, data=df.to_csv(index=False).encode("utf-8"),
                       file_name=nama_berkas, mime="text/csv", key=kunci)


def grafik_konvergensi(daftar, stepwise_bic, bic_acuan=None, judul=None, bic_penuh=None):
    """Grafik utama: sumbu X = permintaan evaluasi BIC ke-, sumbu Y = BIC terbaik
    sejauh ini. Hanya riwayat yang benar-benar tercatat yang digambar
    (SA mulai mencatat setelah 31 evaluasi pembuka untuk menentukan suhu awal)."""
    fig = go.Figure()
    n_pemb = 0
    y_bawah = min([d["bic"] for d in daftar] + [stepwise_bic]) - 4
    # zona di bawah garis Stepwise: setiap titik kurva di sini berarti lebih baik dari pembanding
    x_maks = max(d["evaluasi"] for d in daftar)
    fig.add_shape(type="rect", x0=0, x1=x_maks * 1.02, y0=y_bawah, y1=stepwise_bic, line=dict(width=0),
                  fillcolor="rgba(173,65,107,0.05)", layer="below")
    fig.add_annotation(x=x_maks * 0.02, y=stepwise_bic - 0.4, text="zona lebih baik dari Stepwise", showarrow=False,
                       xanchor="left", yanchor="top", font=dict(size=11, color=ROSE))
    for d in daftar:
        r = d["riwayat"]
        awal = d["evaluasi"] - len(r) + 1          # evaluasi ke berapa riwayat mulai dicatat
        x = np.arange(awal, awal + len(r))
        g = dict(GAYA[d["metode"]])
        if d.get("peran") == "pembanding":
            g["color"] = WARNA_PEMBANDING[n_pemb % len(WARNA_PEMBANDING)]
            n_pemb += 1
        nama = d.get("nama_kurva", label_hasil(d))
        fig.add_trace(go.Scatter(x=x, y=r, mode="lines", name=nama,
                                 line=dict(color=g["color"], dash=g["dash"], width=2.4, shape="hv"),
                                 hovertemplate="evaluasi ke-%{x}<br>BIC terbaik %{y:.3f}<extra>" + nama + "</extra>"))
        # tanda saat BIC terbaik pertama kali tercapai
        fig.add_trace(go.Scatter(x=[d["eval_sampai_terbaik"]], y=[d["bic"]], mode="markers",
                                 marker=dict(color=g["color"], size=9, symbol="diamond"),
                                 showlegend=False, hovertemplate=f"BIC terbaik {d['bic']:.3f} pertama kali pada evaluasi ke-{d['eval_sampai_terbaik']}<extra>{nama}</extra>"))
    fig.add_hline(y=stepwise_bic, line=dict(color=ABU, dash="dot", width=2),
                  annotation_text=f"Stepwise (BIC {stepwise_bic:.3f})", annotation_position="top right",
                  annotation_font=dict(color=ABU, size=12))
    if bic_acuan is not None:
        fig.add_hline(y=bic_acuan, line=dict(color=UNGU, dash="longdash", width=1),
                      annotation_text=f"BIC acuan terbaik yang ditemukan ({bic_acuan:.3f})",
                      annotation_position="bottom right", annotation_font=dict(color=UNGU, size=12))
    y_atas = max([d["riwayat"][0] for d in daftar] + [stepwise_bic]) + 4
    y_atas = min(y_atas, stepwise_bic + 90)
    if bic_penuh is not None and bic_penuh < y_atas:
        fig.add_hline(y=bic_penuh, line=dict(color="#B8860B", dash="dashdot", width=1.5),
                      annotation_text=f"Model penuh 30 variabel, tanpa seleksi (BIC {bic_penuh:.1f})",
                      annotation_position="top left", annotation_font=dict(color="#B8860B", size=12))
    fig.update_xaxes(title="Permintaan evaluasi BIC ke-", range=[0, x_maks * 1.02])
    fig.update_yaxes(title="BIC terbaik sejauh ini (makin rendah makin baik)", range=[y_bawah, y_atas])
    return gaya_fig(fig, 470, judul)


def html_kartu_hasil(daftar):
    """Kartu ringkas per hasil: BIC besar, jumlah variabel, nama variabel sebagai chip."""
    kartu = []
    for d in daftar:
        w = GAYA[d["metode"]]["color"] if d.get("peran") != "pembanding" else "#C98AA0"
        nm = label_hasil(d) if d.get("peran") != "pembanding" else "Pembanding · " + label_hasil(d)
        ket = f"{d['solusi'].count('1')} variabel · {d['evaluasi']} evaluasi · {d['waktu']:.1f} s"
        if d["metode"] != "Stepwise":
            ket += f" · terbaik pada evaluasi ke-{d['eval_sampai_terbaik']}"
        chips = "".join(f"<span>{v}</span>" for v in nama_variabel(d["solusi"]))
        kartu.append(f'<div class="kartu" style="--w:{w}"><div class="nm">{nm}</div><div class="bic">{d["bic"]:.3f}</div>'
                     f'<div class="ket">BIC · {ket}</div><div class="var">{chips}</div></div>')
    return '<div class="kartu-baris">' + "".join(kartu) + "</div>"


def html_metrik(daftar):
    """Kartu metrik kecil: [(label, nilai, keterangan, kelas)]"""
    k = "".join(f'<div class="metrik {kls}"><div class="lb">{lb}</div><div class="nl">{nl}</div><div class="sb">{sb}</div></div>'
                for lb, nl, sb, kls in daftar)
    return '<div class="metrik-baris">' + k + "</div>"


def tabel_hasil(daftar):
    baris = []
    for d in daftar:
        baris.append({
            "Metode": d["metode"], "Parameter": d["parameter"],
            "Seed": "-" if d["seed"] is None else str(d["seed"]),
            "BIC terbaik": round(d["bic"], 4), "Jumlah variabel": d["solusi"].count("1"),
            "Variabel terpilih": ", ".join(nama_variabel(d["solusi"])),
            "Evaluasi BIC": d["evaluasi"], "Evaluasi saat BIC terbaik pertama tercapai": d["eval_sampai_terbaik"],
            "Waktu (detik)": round(d["waktu"], 2),
        })
    return pd.DataFrame(baris)


def kalimat_pembacaan(daftar, stepwise_bic, bic_acuan):
    """Satu dua kalimat di bawah grafik, disusun dari angka yang benar-benar ada.
    Jika satu pengaturan dijalankan dengan beberapa seed, diringkas per pengaturan."""
    kal = []
    kelompok = {}
    for d in daftar:
        kelompok.setdefault((d["metode"], d["parameter"], d.get("peran")), []).append(d)
    if any(len(v) > 1 for v in kelompok.values()):
        for (m, par, peran), v in kelompok.items():
            b = np.array([x["bic"] for x in v])
            ev = np.array([x["eval_sampai_terbaik"] for x in v])
            capai = int(np.sum(b <= bic_acuan + 1e-6)) if bic_acuan is not None else 0
            lebih = int(np.sum(b < stepwise_bic - 1e-6))
            awalan = "Pembanding " if peran == "pembanding" else ""
            kal.append(f"{awalan}{m} ({par}), {len(v)} seed ({v[0]['seed']}–{v[-1]['seed']}): BIC akhir median {np.median(b):.3f} "
                       f"(terkecil {b.min():.3f}, terbesar {b.max():.3f}); {lebih} dari {len(v)} run lebih baik dari Stepwise, "
                       f"{capai} dari {len(v)} mencapai BIC acuan; median evaluasi sampai BIC terbaik {np.median(ev):.0f}; "
                       f"rata-rata waktu {np.mean([x['waktu'] for x in v]):.1f} detik.")
        return kal
    for d in daftar:
        banding = ("lebih kecil dari" if d["bic"] < stepwise_bic - 1e-6 else
                   "sama dengan" if abs(d["bic"] - stepwise_bic) < 1e-6 else "lebih besar dari")
        capai = (" dan mencapai BIC acuan terbaik yang ditemukan" if bic_acuan is not None and d["bic"] <= bic_acuan + 1e-6 else "")
        kal.append(f"{label_hasil(d)}: BIC terbaik {d['bic']:.3f} ({banding} Stepwise {stepwise_bic:.3f}){capai}, "
                   f"pertama kali tercapai pada evaluasi ke-{d['eval_sampai_terbaik']} dari {d['evaluasi']}, "
                   f"{d['solusi'].count('1')} variabel, {d['waktu']:.1f} detik.")
    # jika ada dua kurva dengan BIC akhir sama, tunjukkan apa yang berbeda
    if len(daftar) >= 2:
        for i in range(len(daftar)):
            for j in range(i + 1, len(daftar)):
                a, b = daftar[i], daftar[j]
                if abs(a["bic"] - b["bic"]) < 1e-6:
                    if a["solusi"] == b["solusi"]:
                        kal.append(f"{label_hasil(a)} dan {label_hasil(b)} berakhir pada BIC dan kombinasi variabel yang sama; "
                                   f"yang berbeda adalah jalannya: BIC tersebut pertama kali tercapai pada evaluasi ke-{a['eval_sampai_terbaik']} "
                                   f"lawan ke-{b['eval_sampai_terbaik']}, dan waktunya {a['waktu']:.1f} lawan {b['waktu']:.1f} detik.")
                    else:
                        kal.append(f"{label_hasil(a)} dan {label_hasil(b)} berakhir pada BIC yang sama tetapi kombinasi variabelnya berbeda.")
    return kal


# =============================================================================
# 4. STATUS SESI (hasil run tetap ada saat pindah menu)
# =============================================================================
def awal_sesi():
    for k, v in BAWAAN.items():
        st.session_state.setdefault("f_" + k, v)
    st.session_state.setdefault("f_metode", "SA dan GA")
    st.session_state.setdefault("hasil_run", [])         # hasil run terakhir
    st.session_state.setdefault("pembanding", [])        # hasil yang disimpan sebagai pembanding
    st.session_state.setdefault("pesan", "")


def metode_terpilih():
    m = st.session_state.get("f_metode", "SA dan GA")
    return ["SA", "GA"] if m == "SA dan GA" else [m]


def reset_parameter():
    for k, v in BAWAAN.items():
        st.session_state["f_" + k] = v
    st.session_state["f_metode"] = "SA dan GA"


def simpan_pembanding():
    for d in st.session_state["hasil_run"]:
        d2 = dict(d)
        d2["peran"] = "pembanding"
        d2["nama_kurva"] = "Pembanding: " + label_hasil(d)
        st.session_state["pembanding"].append(d2)
    st.session_state["pesan"] = f"{len(st.session_state['hasil_run'])} kurva disimpan sebagai pembanding."


def hapus_pembanding():
    st.session_state["pembanding"] = []


def preset_mutasi():
    """GA tanpa mutasi (pm = 0) disimpan sebagai pembanding, lalu GA dengan pm = 1/30
    dijalankan. Seed dan parameter lain sengaja dibiarkan sama."""
    ss = st.session_state
    seed, N, pc = ss["f_seed"], ss["f_N"], ss["f_pc"]
    um = dict(jatah=ss["f_jatah"], maks_var=ss["f_maks_var"])
    tanpa = jalankan_satu("GA", seed, N=N, pc=pc, pm=0.0, **um)
    tanpa["peran"], tanpa["nama_kurva"] = "pembanding", "Pembanding: " + label_hasil(tanpa)
    dengan = jalankan_satu("GA", seed, N=N, pc=pc, pm=1 / 30, **um)
    ss["pembanding"].append(tanpa)
    ss["hasil_run"] = [dengan]
    ss["f_metode"], ss["f_pm"], ss["f_ulangan"] = "GA", 1 / 30, 1
    ss["pesan"] = (f"Preset dijalankan. Yang diubah hanya peluang mutasi: pm = 0 (pembanding) lawan pm = 1/30; "
                   f"seed ({seed}), ukuran populasi ({N}), dan crossover ({pc:g}) sama persis.")


def preset_pendinginan():
    """SA dengan tiga laju pendinginan (0,80 dan 0,99 sebagai pembanding, 0,95 sebagai run ini)."""
    ss = st.session_state
    seed, p0 = ss["f_seed"], ss["f_p0"]
    um = dict(L=ss["f_L"], jatah=ss["f_jatah"], maks_var=ss["f_maks_var"])
    pemb = []
    for a in (0.80, 0.99):
        d = jalankan_satu("SA", seed, alpha=a, p0=p0, **um)
        d["peran"], d["nama_kurva"] = "pembanding", "Pembanding: " + label_hasil(d)
        pemb.append(d)
    utama = jalankan_satu("SA", seed, alpha=0.95, p0=p0, **um)
    ss["pembanding"].extend(pemb)
    ss["hasil_run"] = [utama]
    ss["f_metode"], ss["f_alpha"], ss["f_ulangan"] = "SA", 0.95, 1
    ss["pesan"] = (f"Preset dijalankan. Yang diubah hanya faktor pendinginan: α = 0,80 dan 0,99 (pembanding) "
                   f"lawan α = 0,95; seed ({seed}) dan p₀ ({p0:g}) sama persis.")


def ke_eksperimen():
    st.session_state["menu"] = "02 — Eksperimen SA & GA"


# =============================================================================
# 5. HALAMAN: EKSPERIMEN SA DAN GA
# =============================================================================
def angka_id(x, des=3):
    """Format angka gaya Indonesia: koma desimal, titik ribuan."""
    if des == 0:
        return f"{x:,.0f}".replace(",", ".")
    return f"{x:,.{des}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def narasi_run(daftar, sw, bic_acuan):
    """Narasi pendek (2-4 kalimat) untuk kotak 'Hasil run ini', disusun dari angka
    run yang sedang tampil. Evaluasi (banyak permintaan BIC) dibedakan dari waktu
    komputasi, karena keduanya tidak selalu searah."""
    runs = [d for d in daftar if d.get("peran") != "pembanding"]
    pemb = [d for d in daftar if d.get("peran") == "pembanding"]
    kal = []
    kelompok = {}
    for d in runs:
        kelompok.setdefault((d["metode"], d["parameter"]), []).append(d)
    if any(len(v) > 1 for v in kelompok.values()):
        for (m, par), v in kelompok.items():
            b = np.array([x["bic"] for x in v])
            capai = int(np.sum(b <= bic_acuan + 1e-6))
            kal.append(f"<b>{m}</b> ({par}) dijalankan untuk {len(v)} seed ({v[0]['seed']}–{v[-1]['seed']}): "
                       f"BIC akhir median {angka_id(np.median(b))} (terkecil {angka_id(b.min())}, terbesar {angka_id(b.max())}); "
                       f"{capai} dari {len(v)} run mencapai BIC acuan {angka_id(bic_acuan)}.")
    elif len(runs) == 2 and runs[0]["solusi"] == runs[1]["solusi"]:
        a, b = sorted(runs, key=lambda d: d["eval_sampai_terbaik"])
        k = runs[0]["solusi"].count("1")
        kal.append(f"Pada seed {runs[0]['seed']}, <b>{runs[0]['metode']}</b> dan <b>{runs[1]['metode']}</b> memilih "
                   f"{k} variabel yang sama dengan BIC {angka_id(runs[0]['bic'])}. "
                   f"{a['metode']} pertama kali mencapai nilai tersebut pada evaluasi ke-{angka_id(a['eval_sampai_terbaik'], 0)}, "
                   f"sedangkan {b['metode']} pada evaluasi ke-{angka_id(b['eval_sampai_terbaik'], 0)}.")
        c, d = sorted(runs, key=lambda x: x["waktu"])
        kal.append(f"Waktu komputasinya tidak otomatis searah dengan banyak evaluasi: {c['metode']} selesai dalam "
                   f"{angka_id(c['waktu'], 1)} detik, {d['metode']} {angka_id(d['waktu'], 1)} detik.")
    else:
        for d in runs:
            banding = ("lebih kecil dari" if d["bic"] < sw["bic"] - 1e-6 else
                       "sama dengan" if abs(d["bic"] - sw["bic"]) < 1e-6 else "lebih besar dari")
            kal.append(f"<b>{d['metode']}</b> ({d['parameter']}, seed {d['seed']}) menemukan model "
                       f"{d['solusi'].count('1')} variabel dengan BIC {angka_id(d['bic'])} ({banding} Stepwise), "
                       f"pertama kali tercapai pada evaluasi ke-{angka_id(d['eval_sampai_terbaik'], 0)} "
                       f"dari {angka_id(d['evaluasi'], 0)}, dalam {angka_id(d['waktu'], 1)} detik.")
        if len(runs) == 2:
            a, b = runs
            if abs(a["bic"] - b["bic"]) > 1e-6:
                m = a if a["bic"] < b["bic"] else b
                kal.append(f"Pada run ini {m['metode']} berakhir pada BIC yang lebih kecil; kombinasi variabel keduanya berbeda.")
    if pemb:
        isi = "; ".join(f"{p.get('nama_kurva', label_hasil(p)).replace('Pembanding: ', '')} (BIC {angka_id(p['bic'])})" for p in pemb)
        kal.append(f"Kurva pembanding yang tersimpan: {isi}.")
    return kal


def halaman_eksperimen():
    sw = hasil_stepwise()
    acuan, dari_berkas = muat_acuan()
    skn = muat_skenario()
    bic_acuan = skn["info"].get("bic_acuan") if skn and skn["info"] else None
    if bic_acuan is None:
        bic_acuan = min(acuan["SA"]["bic"], acuan["GA"]["bic"])

    st.markdown('SA dan GA <b>memilih variabel yang masuk model</b>; regresi logistik memakai variabel terpilih '
                'untuk menghitung peluang tumor ganas. Stepwise menjadi pembanding tanpa SA maupun GA — '
                'ketiganya memakai data latih, kriteria (BIC, makin kecil makin baik), dan batas variabel yang sama.',
                unsafe_allow_html=True)
    st.markdown('<div class="alur"><span>30 kandidat variabel</span>→<span>dipilih oleh <b>Stepwise</b>, <b>SA</b>, atau <b>GA</b></span>→'
                '<span>regresi logistik (MLE)</span>→<span>evaluasi pada data uji</span></div>', unsafe_allow_html=True)

    mode = st.radio("Mode", ["Satu run", "Ringkasan 30 ulangan (hasil eksperimen tersimpan)"],
                    horizontal=True, label_visibility="collapsed", key="mode")
    if mode == "Satu run":
        mode_satu_run(sw, acuan, dari_berkas, bic_acuan)
    else:
        mode_ringkasan(sw, skn, bic_acuan)


def mode_satu_run(sw, acuan, dari_berkas, bic_acuan):
    ss = st.session_state

    # ---- baris kontrol ringkas: metode, seed, ulangan, jalankan ----
    k1, k2, k3, k4 = st.columns([2.1, 1.0, 1.2, 1.4], vertical_alignment="bottom")
    with k1:
        st.radio("Metode", ["SA", "GA", "SA dan GA"], horizontal=True, key="f_metode")
    with k2:
        st.number_input("Seed", min_value=0, max_value=100000, step=1, key="f_seed",
                        help="Seed yang sama + parameter yang sama = hasil yang sama persis.")
    with k3:
        st.number_input("Ulangi berapa seed", min_value=1, max_value=10, step=1, key="f_ulangan",
                        help="1 = satu run. k > 1 = seed, seed+1, …, seed+k−1, untuk membedakan kebetulan dari pola.")
    with k4:
        jalankan = st.button("Jalankan", type="primary", **LEBAR)

    # ---- parameter rinci di panel lipat; hanya metode terpilih yang muncul ----
    pilih = metode_terpilih()
    with st.expander("Atur parameter SA dan GA", expanded=False):
        ka, kb, kc = st.columns(3)
        if "SA" in pilih:
            with ka:
                st.markdown("**Simulated Annealing**")
                st.slider("Faktor pendinginan α", 0.50, 0.999, step=0.005, key="f_alpha", format="%.3f",
                          help="Setiap L iterasi suhu dikalikan α. Notebook 3 mencoba 0,80 / 0,95 / 0,99.")
                st.slider("Peluang penerimaan awal p₀", 0.05, 0.99, step=0.01, key="f_p0", format="%.2f",
                          help="Menentukan suhu awal: T₀ = −d / ln(p₀). Notebook 3 mencoba 0,50 / 0,80 / 0,95.")
                st.number_input("L (iterasi per penurunan suhu)", min_value=1, max_value=500, step=1, key="f_L")
        if "GA" in pilih:
            with kb:
                st.markdown("**Algoritma Genetika**")
                st.number_input("Ukuran populasi N", min_value=4, max_value=300, step=1, key="f_N",
                                help="Notebook 3 mencoba 10 / 30 / 50.")
                st.slider("Peluang crossover pc", 0.0, 1.0, step=0.01, key="f_pc", format="%.2f",
                          help="Notebook 3 mencoba 0,10 / 0,50 / 0,80.")
                st.number_input("Peluang mutasi per bit pm", min_value=0.0, max_value=0.5, step=0.001,
                                key="f_pm", format="%.4f",
                                help="0 = tanpa mutasi; 1/30 ≈ 0,0333 (bawaan); Notebook 3 juga mencoba 0,20.")
        with kc:
            st.markdown("**Umum**")
            st.number_input("Jatah evaluasi BIC per run", min_value=200, max_value=20000, step=100, key="f_jatah",
                            help="Kriteria berhenti SA dan GA. Bawaan 3.000 (≈ 1 detik per 1.000 evaluasi).")
            st.number_input("Batas maksimum variabel", min_value=1, max_value=30, step=1, key="f_maks_var",
                            help="Bawaan 10 (alasan: kejadian per variabel dan separation).")
            st.button("Kembali ke parameter awal", on_click=reset_parameter)
        st.caption("Permintaan evaluasi yang mengulang model yang sama dijawab dari cache, jadi jumlah model berbeda yang "
                   "benar-benar dihitung bisa lebih sedikit dari jatah. Stepwise tidak memakai jatah: berjalan sampai aturan berhentinya terpenuhi.")

    p1, p2, p3 = st.columns([1.6, 1.5, 2.9])
    with p1:
        st.button("Preset: GA tanpa mutasi vs dengan mutasi", on_click=preset_mutasi,
                  help="Menjalankan GA pm = 0 (disimpan sebagai pembanding) lalu GA pm = 1/30. Hanya peluang mutasi yang berubah; seed dan parameter lain tetap.")
    with p2:
        st.button("Preset: pendinginan SA 0,80 / 0,95 / 0,99", on_click=preset_pendinginan,
                  help="Tiga run SA yang hanya berbeda faktor pendinginan α; seed dan p₀ tetap.")

    if jalankan:
        par = dict(alpha=ss["f_alpha"], p0=ss["f_p0"], L=ss["f_L"], N=ss["f_N"], pc=ss["f_pc"], pm=ss["f_pm"],
                   jatah=ss["f_jatah"], maks_var=ss["f_maks_var"])
        n_run = len(pilih) * int(ss["f_ulangan"])
        with st.spinner(f"Menjalankan {' dan '.join(pilih)} ({n_run} run) ..."):
            t0 = time.perf_counter()
            ss["hasil_run"] = jalankan_banyak(pilih, ss["f_seed"], ss["f_ulangan"], **par)
            lama = time.perf_counter() - t0
        ss["pesan"] = f"{n_run} run selesai dalam {lama:.1f} detik (seed {ss['f_seed']}" + \
            (f"–{ss['f_seed'] + ss['f_ulangan'] - 1}" if ss["f_ulangan"] > 1 else "") + ")."

    if ss["pesan"]:
        st.info(ss["pesan"])

    # ---- grafik selebar halaman ----
    run_ini = ss["hasil_run"]
    pemb = ss["pembanding"]
    ts = acuan_tanpa_seleksi()
    if run_ini and run_ini[0].get("maks_var", MAKS_VAR) != MAKS_VAR:
        sw = hasil_stepwise(run_ini[0]["maks_var"])     # pembanding dengan batas variabel yang sama
    if run_ini:
        st.markdown('<span class="label-run">Hasil run ini</span>', unsafe_allow_html=True)
        daftar = list(run_ini) + list(pemb)
    else:
        st.markdown(f'<span class="label-acuan">Hasil acuan notebook</span> &nbsp;<span class="catatan">'
                    f'SA dan GA seed 1 dengan parameter bawaan (run yang sama dengan Notebook 2). '
                    f'Tekan <b>Jalankan</b> untuk membuat run baru.</span>', unsafe_allow_html=True)
        daftar = [acuan["SA"], acuan["GA"]] + list(pemb)
    fig = grafik_konvergensi(daftar, sw["bic"], bic_acuan, "Perubahan BIC selama pencarian", bic_penuh=ts["bic_penuh"])
    st.plotly_chart(fig, **LEBAR, config={"displaylogo": False,
                    "toImageButtonOptions": {"format": "png", "filename": "konvergensi", "scale": 2}})
    st.markdown('<div class="catatan">Setiap kali garis turun, algoritma menemukan kombinasi variabel dengan BIC yang lebih kecil. '
                'Belah ketupat menandai evaluasi saat BIC terbaik pertama kali tercapai.</div>', unsafe_allow_html=True)

    # ---- kotak hasil run ini ----
    st.markdown('<div class="hasilbox">' + "<br>".join(narasi_run(daftar, sw, bic_acuan)) +
                f"<br><span style='color:{ABU};font-size:0.88rem'>Garis referensi: Stepwise BIC {angka_id(sw['bic'])} "
                f"({sw['solusi'].count('1')} variabel), pembanding tanpa SA/GA.</span></div>", unsafe_allow_html=True)

    b1, b2, _ = st.columns([1.4, 1.3, 3])
    with b1:
        st.button("Simpan sebagai pembanding", on_click=simpan_pembanding, disabled=not run_ini,
                  help="Kurva run ini tetap tergambar saat Anda menjalankan run berikutnya.")
    with b2:
        st.button("Hapus semua pembanding", on_click=hapus_pembanding, disabled=not pemb)

    # ---- tabel ringkas ----
    ringkas = pd.DataFrame([{
        "Metode": label_hasil(d) if d.get("peran") != "pembanding" else "Pembanding · " + label_hasil(d),
        "BIC terbaik": round(d["bic"], 4),
        "Jumlah variabel": d["solusi"].count("1"),
        "Evaluasi pertama mencapai terbaik": d["eval_sampai_terbaik"],
        "Waktu (detik)": round(d["waktu"], 2),
    } for d in [sw] + daftar])
    st.dataframe(ringkas, hide_index=True, **LEBAR)

    with st.expander("Lihat detail hasil (variabel terpilih, susunan 30 bit, konfigurasi, unduhan)"):
        tab = tabel_hasil([sw] + daftar)
        st.dataframe(tab, hide_index=True, **LEBAR)
        for d in [sw] + daftar:
            st.markdown(f"**{label_hasil(d)}** — BIC {angka_id(d['bic'], 4)} — {', '.join(nama_variabel(d['solusi']))}")
            st.markdown(html_kromosom(d["solusi"]), unsafe_allow_html=True)
        st.markdown(f"Tanpa seleksi sama sekali: model kosong (hanya intersep) BIC {angka_id(ts['bic_kosong'], 1)}, AUC uji {angka_id(ts['auc_kosong'], 2)}; "
                    f"model penuh 30 variabel BIC {angka_id(ts['bic_penuh'], 1)} "
                    f"({'ditaksir Firth karena terjadi separation' if ts['firth_penuh'] else 'MLE'}), AUC uji {angka_id(ts['auc_penuh'], 3)}. "
                    f"Model penuh cocok di data latih tetapi dihukum ln n per koefisien, sehingga BIC-nya jauh lebih besar; itulah gunanya seleksi variabel.")
        c1, c2, c3 = st.columns(3)
        with c1:
            tombol_unduh_csv(tab, "hasil_run.csv", "unduh_tab_run")
        with c2:
            tombol_unduh_fig(fig, "konvergensi.html", "unduh_fig_run")
        with c3:
            st.caption("PNG: ikon kamera di pojok kanan atas grafik.")
    st.caption("Persamaan regresi dan hasil pada data uji dari model-model di atas ada di menu **03 — Model & Evaluasi**.")


def mode_ringkasan(sw, skn, bic_acuan):
    if skn is None:
        st.warning("Berkas data/hasil_skenario.csv tidak ditemukan. Jalankan `python scripts/jalankan_skenario.py` "
                   "dari folder proyek (sekitar 10-40 menit), lalu unggah folder data/ ke GitHub.")
        return
    hasil, kurva, info = skn["hasil"], skn["kurva"], skn["info"]
    st.markdown(f'<span class="label-acuan">Hasil eksperimen tersimpan</span> <span class="catatan">'
                f'{info.get("total_jalan", len(hasil))} jalan: 12 pengaturan × {info.get("ulangan", 30)} seed, satu parameter diubah pada satu waktu, '
                f'jatah {info.get("jatah", JATAH):,} evaluasi BIC per jalan. Dihasilkan oleh scripts/jalankan_skenario.py (rancangan sama dengan Notebook 3) '
                f'pada {info.get("dibuat", "-")}; aplikasi tidak menjalankan ulang 360 percobaan.</span>', unsafe_allow_html=True)

    hasil = hasil.copy()
    hasil["capai_acuan"] = hasil["bic"] <= bic_acuan + 1e-6
    NILAI_BAWAAN = {"alpha": 0.95, "p0": 0.8, "N": 30, "pc": 0.8, "pm": 1 / 30}
    BAWAAN_LABEL = {"SA": "SA alpha=0.95", "GA": "GA N=30"}

    def nilai_par(label, par):
        bagian = label.split(" ")[1]
        return float(bagian.split("=")[1]) if bagian.startswith(par + "=") else NILAI_BAWAAN[par]

    def label_kelompok(m, par):
        lab = [l for l in hasil["label"].unique() if l.startswith(f"{m} {par}=")]
        if BAWAAN_LABEL[m] not in lab:
            lab.append(BAWAAN_LABEL[m])
        return sorted(lab, key=lambda l: nilai_par(l, par))

    def teks_lab(l, m, par):
        v = nilai_par(l, par)
        t = f"{par} = {teks_pm(v) if par == 'pm' else f'{v:g}'}"
        return t + (" (bawaan)" if l == BAWAAN_LABEL[m] else "")

    kiri, kanan = st.columns([3.1, 1.1], gap="medium")
    with kanan:
        st.markdown("#### Pilih parameter")
        m = st.radio("Metode", ["SA", "GA"], horizontal=True, key="r_metode")
        par = st.selectbox("Parameter yang diubah", ["alpha", "p0"] if m == "SA" else ["N", "pc", "pm"], key="r_par_" + m)
        tampil = st.radio("Grafik", ["Boxplot BIC akhir", "Pita konvergensi", "Frekuensi variabel terpilih"], key="r_tampil")
        st.caption("Nilai bawaan: SA α=0,95, p₀=0,80; GA N=30, pc=0,80, pm=1/30. Setiap kelompok berisi dua nilai yang diubah dan pengaturan bawaan.")

    lab = label_kelompok(m, par)
    sub = hasil[hasil["label"].isin(lab)]
    with kiri:
        if tampil == "Boxplot BIC akhir":
            fig = go.Figure()
            for i, l in enumerate(lab):
                b = sub.loc[sub["label"] == l, "bic"]
                fig.add_trace(go.Box(y=b, name=teks_lab(l, m, par), boxpoints="all", jitter=0.35, pointpos=0,
                                     marker=dict(color=GAYA[m]["color"], size=5, opacity=0.55),
                                     line=dict(color=GAYA[m]["color"]), fillcolor="rgba(255,255,255,0.6)"))
            fig.add_hline(y=sw["bic"], line=dict(color=ABU, dash="dot", width=2), annotation_text=f"Stepwise {sw['bic']:.3f}",
                          annotation_position="top left", annotation_font=dict(color=ABU))
            fig.add_hline(y=bic_acuan, line=dict(color=UNGU, dash="longdash", width=1), annotation_text=f"BIC acuan {bic_acuan:.3f}",
                          annotation_position="bottom left", annotation_font=dict(color=UNGU))
            fig.update_yaxes(title="BIC model terbaik tiap jalan")
            fig.update_layout(showlegend=False)
            gaya_fig(fig, 450, f"{m}: BIC akhir dari 30 ulangan untuk tiap nilai {par}")
            st.plotly_chart(fig, **LEBAR, config={"displaylogo": False})
            tombol_unduh_fig(fig, f"boxplot_{m}_{par}.html", "unduh_box")
        elif tampil == "Pita konvergensi":
            if kurva is None:
                st.warning("Berkas data/kurva_konvergensi.npz tidak tersedia, sehingga pita konvergensi tidak bisa digambar. "
                           "Jalankan scripts/jalankan_skenario.py untuk membuatnya.")
            else:
                fig = go.Figure()
                pola = ["solid", "dash", "dot"]
                x = np.arange(1, JATAH + 1)
                for i, l in enumerate(lab):
                    K = kurva["kurva"][kurva["label"] == l]
                    med, q1, q3 = np.median(K, 0), np.percentile(K, 25, 0), np.percentile(K, 75, 0)
                    warna = GAYA[m]["color"] if l == BAWAAN_LABEL[m] else WARNA_PEMBANDING[i % len(WARNA_PEMBANDING)]
                    rgba = "rgba(" + ",".join(str(int(warna[j:j + 2], 16)) for j in (1, 3, 5)) + ",0.15)"
                    fig.add_trace(go.Scatter(x=np.concatenate([x, x[::-1]]), y=np.concatenate([q3, q1[::-1]]),
                                             fill="toself", fillcolor=rgba, line=dict(width=0), showlegend=False, hoverinfo="skip"))
                    fig.add_trace(go.Scatter(x=x, y=med, mode="lines", name=f"{teks_lab(l, m, par)} (median {K.shape[0]} run)",
                                             line=dict(color=warna, dash=pola[i % 3], width=2.4)))
                fig.add_hline(y=sw["bic"], line=dict(color=ABU, dash="dot", width=2), annotation_text="Stepwise", annotation_font=dict(color=ABU))
                fig.add_hline(y=bic_acuan, line=dict(color=UNGU, dash="longdash", width=1))
                fig.update_xaxes(title="Permintaan evaluasi BIC ke-")
                fig.update_yaxes(title="BIC terbaik sejauh ini", range=[bic_acuan - 2, bic_acuan + 32])
                gaya_fig(fig, 450, f"{m}: median BIC terbaik (garis) dan rentang kuartil 25–75% (pita) dari 30 run")
                st.plotly_chart(fig, **LEBAR, config={"displaylogo": False})
                st.markdown('<div class="catatan">Pita menunjukkan sebaran antar-ulangan: pita lebar berarti hasil sangat bergantung pada seed. Garis median yang cepat turun menandakan kebanyakan run menemukan model baik lebih awal.</div>', unsafe_allow_html=True)
                tombol_unduh_fig(fig, f"pita_{m}_{par}.html", "unduh_pita")
        else:
            nama = muat_data()[4]
            pil = st.selectbox("Pengaturan", lab, format_func=lambda l: teks_lab(l, m, par), key="r_frek")
            S = sub[sub["label"] == pil]["solusi"]
            frek = np.zeros(30)
            for s in S:
                frek += np.array([int(b) for b in s])
            frek = pd.Series(100 * frek / len(S), index=nama).sort_values()
            frek = frek[frek > 0]
            fig = go.Figure(go.Bar(x=frek.values, y=frek.index, orientation="h", marker_color=GAYA[m]["color"],
                                   hovertemplate="%{y}: %{x:.0f}% run<extra></extra>"))
            fig.update_xaxes(title=f"Persen dari {len(S)} run yang memilih variabel ini")
            gaya_fig(fig, max(380, 22 * len(frek) + 80), f"Variabel yang terpilih pada {teks_lab(pil, m, par)}")
            st.plotly_chart(fig, **LEBAR, config={"displaylogo": False})
            acuan_vars = nama_variabel(info.get("model_acuan", "0" * 30)) if info else []
            st.markdown(f'<div class="catatan">Variabel model acuan (BIC {bic_acuan:.3f}): {", ".join(acuan_vars)}. '
                        f'Makin sering keempatnya muncul bersama, makin sering pengaturan ini sampai ke model acuan.</div>', unsafe_allow_html=True)
            tombol_unduh_fig(fig, f"frekuensi_{m}_{par}.html", "unduh_frek")

        # tabel ringkasan kelompok ini
        ring = sub.groupby("label", sort=False).agg(
            median_bic=("bic", "median"), q1=("bic", lambda s: s.quantile(0.25)), q3=("bic", lambda s: s.quantile(0.75)),
            bic_min=("bic", "min"), bic_maks=("bic", "max"), persen_capai_acuan=("capai_acuan", lambda s: 100 * s.mean()),
            median_eval_sampai_terbaik=("eval_sampai_terbaik", "median"), median_waktu=("waktu", "median"),
            rata_jumlah_var=("jumlah_var", "mean"), rata_akurasi_uji=("akurasi", "mean"), rata_auc_uji=("auc", "mean"), n=("seed", "size"))
        ring = ring.loc[lab].reset_index()
        ring.insert(0, "Pengaturan", [teks_lab(l, m, par) for l in ring["label"]])
        ring = ring.drop(columns="label")
        st.markdown("#### Ringkasan kelompok")
        st.dataframe(ring.round(3), hide_index=True, **LEBAR)
        # uji Kruskal-Wallis (sama dengan Notebook 3)
        data_k = [sub.loc[sub["label"] == l, "bic"].values for l in lab]
        semua = np.concatenate(data_k)
        H, pv = (np.nan, 1.0) if np.all(semua == semua[0]) else stats.kruskal(*data_k)
        data_e = [sub.loc[sub["label"] == l, "eval_sampai_terbaik"].values for l in lab]
        He, pve = stats.kruskal(*data_e)
        kal = []
        for _, r in ring.iterrows():
            kal.append(f"{r['Pengaturan']}: median BIC {r['median_bic']:.3f} (kuartil {r['q1']:.2f}–{r['q3']:.2f}), "
                       f"{r['persen_capai_acuan']:.0f}% run mencapai BIC acuan, median {r['median_eval_sampai_terbaik']:.0f} evaluasi sampai BIC terbaik, "
                       f"median waktu {r['median_waktu']:.1f} detik.")
        st.markdown("\n".join("- " + k for k in kal))
        st.markdown(f"Uji Kruskal-Wallis antar nilai {par}: untuk BIC akhir H = {H:.2f}, p = {pv:.3g} "
                    f"({'berbeda nyata pada taraf 5%' if pv < 0.05 else 'tidak berbeda nyata pada taraf 5%'}); "
                    f"untuk evaluasi sampai BIC terbaik H = {He:.2f}, p = {pve:.3g} "
                    f"({'berbeda nyata' if pve < 0.05 else 'tidak berbeda nyata'}).")
        st.markdown('<div class="catatan">Satu run hanya memberi satu contoh. Pola yang berulang pada 30 run (median, kuartil, persentase mencapai acuan) '
                    'adalah dasar yang lebih kuat untuk menilai pengaruh parameter daripada satu kurva di mode "Coba satu run".</div>', unsafe_allow_html=True)

    st.markdown("#### Seluruh pengaturan")
    semua_ring = hasil.groupby("label", sort=False).agg(
        median_bic=("bic", "median"), rata_bic=("bic", "mean"), sd_bic=("bic", "std"), bic_min=("bic", "min"),
        persen_capai_acuan=("capai_acuan", lambda s: 100 * s.mean()), median_eval_sampai_terbaik=("eval_sampai_terbaik", "median"),
        rata_waktu=("waktu", "mean"), rata_jumlah_var=("jumlah_var", "mean"), rata_akurasi_uji=("akurasi", "mean"), rata_auc_uji=("auc", "mean")).reset_index()
    X_latih, X_uji, y_latih, y_uji, nama = muat_data()
    pen = Penilai(X_latih, y_latih)
    ukur_sw = nilai_prediksi(pen, np.array([int(b) for b in sw["solusi"]], dtype=np.uint8), X_uji, y_uji)
    semua_ring.loc[len(semua_ring)] = ["Stepwise", sw["bic"], sw["bic"], 0.0, sw["bic"], 100.0 * (sw["bic"] <= bic_acuan + 1e-6),
                                       sw["evaluasi"], sw["waktu"], sw["solusi"].count("1"), ukur_sw["akurasi"], ukur_sw["auc"]]
    st.dataframe(semua_ring.round(3), hide_index=True, **LEBAR)
    c1, c2 = st.columns(2)
    with c1:
        tombol_unduh_csv(semua_ring.round(4), "ringkasan_skenario.csv", "unduh_ring", "Unduh ringkasan (CSV)")
    with c2:
        tombol_unduh_csv(hasil.drop(columns="capai_acuan"), "hasil_skenario_360_run.csv", "unduh_semua", "Unduh seluruh 360 run (CSV)")
    sa_b = hasil[hasil["label"] == "SA alpha=0.95"]
    ga_b = hasil[hasil["label"] == "GA N=30"]
    if len(sa_b) and len(ga_b):
        p_bic = stats.mannwhitneyu(sa_b["bic"], ga_b["bic"], alternative="two-sided").pvalue
        p_ev = stats.mannwhitneyu(sa_b["eval_sampai_terbaik"], ga_b["eval_sampai_terbaik"], alternative="two-sided").pvalue
        p_w = stats.mannwhitneyu(sa_b["waktu"], ga_b["waktu"], alternative="two-sided").pvalue
        st.markdown(f"SA bawaan lawan GA bawaan (uji Mann-Whitney dua arah): median BIC {sa_b['bic'].median():.3f} lawan {ga_b['bic'].median():.3f} (p = {p_bic:.3f}); "
                    f"{100 * sa_b['capai_acuan'].mean():.0f}% lawan {100 * ga_b['capai_acuan'].mean():.0f}% run mencapai BIC acuan; "
                    f"median evaluasi sampai BIC terbaik {sa_b['eval_sampai_terbaik'].median():.0f} lawan {ga_b['eval_sampai_terbaik'].median():.0f} (p = {p_ev:.3f}); "
                    f"median waktu {sa_b['waktu'].median():.1f} lawan {ga_b['waktu'].median():.1f} detik (p = {p_w:.3g}). "
                    f"Stepwise: BIC {sw['bic']:.3f}, tidak mencapai BIC acuan.")
    st.caption("BIC acuan 45,318 adalah BIC terbaik yang ditemukan di seluruh eksperimen dan dipastikan terbaik di antara semua model berukuran paling banyak lima variabel (pemeriksaan menyeluruh di Notebook 3). Untuk model berukuran 6–10 variabel pemeriksaan menyeluruh tidak dilakukan, jadi angka ini tidak disebut optimum global.")


# =============================================================================
# 6. HALAMAN: KENALI DATA
# =============================================================================
ARTI_CIRI = {
    "radius": "jari-jari inti sel (rata-rata jarak pusat ke tepi)",
    "texture": "tekstur (simpangan baku tingkat keabuan)",
    "perimeter": "keliling inti sel",
    "area": "luas inti sel",
    "smoothness": "kehalusan tepi (variasi lokal panjang jari-jari)",
    "compactness": "kepadatan bentuk (keliling² / luas − 1)",
    "concavity": "kecekungan (seberapa dalam lekukan tepi)",
    "concave_points": "banyaknya titik cekung pada tepi",
    "symmetry": "kesimetrisan inti sel",
    "fractal_dimension": "dimensi fraktal tepi (kekasaran garis tepi)",
}
ARTI_RINGKASAN = {"mean": "rata-rata dari semua inti sel pada citra",
                  "error": "galat baku (standard error) antar inti sel",
                  "worst": "rata-rata dari tiga nilai terbesar"}


def arti_variabel(v):
    if v.startswith("mean_"):
        r, c = "mean", v[5:]
    elif v.endswith("_error"):
        r, c = "error", v[:-6]
    else:
        r, c = "worst", v[6:]
    return f"{ARTI_RINGKASAN[r]} untuk {ARTI_CIRI[c]}"


def label_ramah(v):
    """Nama variabel yang mudah dipahami: 'Rata-rata keliling inti sel (mean_perimeter)'."""
    if v.startswith("mean_"):
        return f"Rata-rata {ARTI_CIRI[v[5:]].split(' (')[0]} ({v})"
    if v.endswith("_error"):
        return f"Galat baku {ARTI_CIRI[v[:-6]].split(' (')[0]} ({v})"
    return f"Nilai terbesar (rata-rata 3 tertinggi) {ARTI_CIRI[v[6:]].split(' (')[0]} ({v})"


def halaman_data():
    df = muat_data_asli()
    X_latih, X_uji, y_latih, y_uji, nama = muat_data()
    n = len(df)
    n_ganas = int((df["kelas"] == "Ganas").sum())
    n_jinak = int((df["kelas"] == "Jinak").sum())

    with st.expander("Informasi proyek"):
        st.markdown(f"""**{JUDUL_LENGKAP}**

{SUBJUDUL}

Marsella Amelia · NRP 6003252004 · Magister Statistika, Institut Teknologi Sepuluh Nopember ·
Mata kuliah Komputasi Statistika Intensif. Kode inti aplikasi (seleksi.py) sama dengan Notebook 1–3.""")

    st.markdown(f"Dari setiap sampel aspirasi jarum halus massa payudara, citra digitalnya diukur menjadi 30 angka: "
                f"10 ciri inti sel, masing-masing diringkas sebagai rata-rata (`mean_`), galat baku (`_error`), dan "
                f"rata-rata tiga nilai terbesar (`worst_`). Tidak ada data hilang dan tidak ada baris ganda. "
                f"Pertanyaannya: dari 30 pengukuran itu, kombinasi mana yang paling membantu membedakan tumor ganas dan jinak?")
    st.button("Mulai eksperimen →", type="primary", on_click=ke_eksperimen)

    st.markdown(f"#### {n} sampel · 30 variabel pengukuran")
    fig = go.Figure()
    fig.add_trace(go.Bar(y=[""], x=[n_jinak], orientation="h", name="Jinak", marker_color=UNGU,
                         text=f"Jinak: {n_jinak} ({100 * n_jinak / n:.1f}%)", textposition="inside",
                         insidetextanchor="middle", textfont=dict(size=15, color="#fff")))
    fig.add_trace(go.Bar(y=[""], x=[n_ganas], orientation="h", name="Ganas", marker_color=ROSE,
                         text=f"Ganas: {n_ganas} ({100 * n_ganas / n:.1f}%)", textposition="inside",
                         insidetextanchor="middle", textfont=dict(size=15, color="#fff")))
    fig.update_layout(barmode="stack", height=110, showlegend=False, margin=dict(l=10, r=10, t=8, b=8),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Inter, Segoe UI, Arial", size=14))
    fig.update_xaxes(visible=False, range=[0, n])
    fig.update_yaxes(visible=False)
    st.plotly_chart(fig, **LEBAR, config={"displaylogo": False, "staticPlot": True})
    st.markdown('<div class="catatan">Komposisi dataset penelitian, bukan prevalensi kanker payudara di populasi. '
                'Untuk analisis, data dibagi 70:30 secara berstrata (seed 2026): 398 data latih dan 171 data uji; '
                'standardisasi dipelajari hanya dari data latih. Warna di seluruh dashboard konsisten: '
                f'<span style="color:{UNGU};font-weight:600">ungu = jinak (0)</span>, '
                f'<span style="color:{ROSE};font-weight:600">raspberry = ganas (1)</span>.</div>', unsafe_allow_html=True)

    st.markdown("### Distribusi pengukuran menurut jenis tumor")
    g1, g2 = st.columns([2.6, 1.2], gap="medium", vertical_alignment="top")
    with g2:
        v = st.selectbox("Pilih pengukuran", nama, index=nama.index("mean_perimeter"),
                         format_func=label_ramah, key="d_var")
        dj = df.loc[df["kelas"] == "Jinak", v]
        dg = df.loc[df["kelas"] == "Ganas", v]
        q1j, medj, q3j = dj.quantile([0.25, 0.5, 0.75])
        q1g, medg, q3g = dg.quantile([0.25, 0.5, 0.75])
        st.markdown(f"""| | Jinak | Ganas |
|---|---|---|
| Median | {medj:,.4g} | {medg:,.4g} |
| Rentang antarkuartil | {q1j:,.4g} – {q3j:,.4g} | {q1g:,.4g} – {q3g:,.4g} |""")
        tinggi = "ganas" if medg > medj else "jinak"
        tumpang = not (min(q3j, q3g) < max(q1j, q1g))
        st.markdown(f'<div class="catatan" style="margin-top:8px">Median kelompok <b>{tinggi}</b> lebih tinggi. '
                    f'Rentang tengah (kuartil 25–75%) kedua kelompok '
                    f'{"masih bertumpang tindih, jadi pemisahan satu variabel ini saja belum tegas" if tumpang else "tidak bertumpang tindih — variabel ini sendirian sudah memisahkan sebagian besar sampel"}.</div>',
                    unsafe_allow_html=True)
    with g1:
        fig = go.Figure()
        for kls, d, warna in [("Jinak", dj, UNGU), ("Ganas", dg, ROSE)]:
            fig.add_trace(go.Box(y=d, name=kls, marker_color=warna, boxpoints="outliers", line=dict(width=2.2)))
        fig.update_yaxes(title=f"{v} (skala asli)")
        fig.update_layout(showlegend=False)
        gaya_fig(fig, 400, label_ramah(v))
        st.plotly_chart(fig, **LEBAR, config={"displaylogo": False})
    st.markdown('<div class="catatan">Kedua boxplot memakai skala yang sama. Ganti pengukuran di sebelah kanan: angka dan penjelasannya ikut berubah.</div>', unsafe_allow_html=True)

    st.markdown("### Hubungan antarvariabel")
    h1, h2 = st.columns([2.6, 1.2], gap="medium", vertical_alignment="top")
    with h2:
        vx = st.selectbox("Variabel X", nama, index=nama.index("mean_radius"), key="d_vx")
        vy = st.selectbox("Variabel Y", nama, index=nama.index("mean_perimeter"), key="d_vy")
        r = float(np.corrcoef(df[vx], df[vy])[0, 1])
        arah = "lebih besar" if r > 0 else "lebih kecil"
        kuat = abs(r)
        if kuat > 0.9:
            kal = (f"Pada sampel ini, inti sel dengan {vx.split('_', 1)[1].replace('_', ' ')} lebih besar cenderung memiliki "
                   f"{vy.split('_', 1)[1].replace('_', ' ')} {arah}. Kedua pengukuran membawa sebagian informasi yang serupa, "
                   f"sehingga memasukkan keduanya ke model belum tentu menambah banyak — inilah alasan seleksi variabel layak dilakukan.")
        elif kuat > 0.5:
            kal = f"Hubungannya cukup kuat ({'searah' if r > 0 else 'berlawanan arah'}), tetapi tidak sekuat pasangan radius–perimeter."
        else:
            kal = "Hubungan kedua pengukuran ini lemah; keduanya membawa informasi yang relatif berbeda."
        st.markdown(f'<div class="catatan">{kal}</div>', unsafe_allow_html=True)
    with h1:
        fig = go.Figure()
        for kls, warna in [("Jinak", UNGU), ("Ganas", ROSE)]:
            d = df[df["kelas"] == kls]
            fig.add_trace(go.Scatter(x=d[vx], y=d[vy], mode="markers", name=kls,
                                     marker=dict(color=warna, size=6, opacity=0.55)))
        fig.update_xaxes(title=vx)
        fig.update_yaxes(title=vy)
        gaya_fig(fig, 400, f"{vx} lawan {vy} — korelasi r = {r:.3f}")
        st.plotly_chart(fig, **LEBAR, config={"displaylogo": False})

    with st.expander("Lihat seluruh korelasi (peta 30 × 30)"):
        R = df[nama].corr()
        fig = go.Figure(go.Heatmap(z=R.values, x=nama, y=nama, zmin=-1, zmax=1,
                                   colorscale=[[0, UNGU], [0.5, "#ffffff"], [1, ROSE]], colorbar=dict(title="r")))
        gaya_fig(fig, 720)
        fig.update_xaxes(tickangle=60, tickfont=dict(size=10))
        fig.update_yaxes(tickfont=dict(size=10))
        st.plotly_chart(fig, **LEBAR, config={"displaylogo": False})
        st.markdown('<div class="catatan">Kelompok radius–perimeter–area saling berkorelasi hampir sempurna, begitu pula '
                    'compactness–concavity–concave_points.</div>', unsafe_allow_html=True)

    with st.expander("Lihat tabel statistik deskriptif"):
        st.caption(f"Ringkasan dihitung dari seluruh {n} sampel (skala asli, sebelum standardisasi).")
        saring = st.multiselect("Saring kelompok variabel", ["mean", "error", "worst"],
                                default=["mean", "error", "worst"], key="d_saring")
        pilih = [v for v in nama if (v.startswith("mean_") and "mean" in saring) or
                 (v.endswith("_error") and "error" in saring) or (v.startswith("worst_") and "worst" in saring)]
        desk = df[pilih].describe().T.rename(columns={
            "count": "n", "mean": "Rata-rata", "std": "Simpangan baku", "min": "Minimum",
            "25%": "Kuartil 1", "50%": "Median", "75%": "Kuartil 3", "max": "Maksimum"})
        desk.insert(0, "Variabel", desk.index)
        desk["n"] = desk["n"].astype(int)
        st.dataframe(desk.reset_index(drop=True).round(4), hide_index=True, **LEBAR, height=420)
        tombol_unduh_csv(desk.reset_index(drop=True).round(6), "statistik_deskriptif.csv", "unduh_desk")


# =============================================================================
# 7. HALAMAN: MODEL DAN EVALUASI
# =============================================================================
def daftar_model_tersedia():
    """Semua model yang bisa dilihat: acuan notebook, run ini, dan pembanding."""
    acuan, _ = muat_acuan()
    sw = hasil_stepwise()
    pilih = {"Acuan notebook — Stepwise": sw,
             "Acuan notebook — SA (seed 1, bawaan)": acuan["SA"],
             "Acuan notebook — GA (seed 1, bawaan)": acuan["GA"]}
    for d in st.session_state.get("hasil_run", []):
        pilih["Run ini — " + label_hasil(d)] = d
    for d in st.session_state.get("pembanding", []):
        pilih["Pembanding — " + label_hasil(d)] = d
    return pilih


def halaman_model():
    pilih = daftar_model_tersedia()
    X_latih, X_uji, y_latih, y_uji, nama = muat_data()
    st.markdown("SA dan GA **memilih kombinasi variabel**; regresi logistiklah yang menghitung peluang suatu sampel "
                "termasuk kelas ganas. BIC dipakai untuk memilih model pada **data latih**, sedangkan kemampuan "
                "klasifikasi dinilai pada **data uji** — BIC yang lebih kecil tidak otomatis berarti prediksi lebih akurat.")
    st.markdown("### Model yang dipilih")
    c1, c2 = st.columns([1.2, 2])
    with c1:
        kunci = st.selectbox("Model yang ditampilkan", list(pilih.keys()), key="m_pilih")
        d = pilih[kunci]
        batas = st.slider("Ambang klasifikasi (peluang ganas ≥ ambang → diprediksi ganas)", 0.1, 0.9, 0.5, 0.05, key="m_batas")
    vars_ = nama_variabel(d["solusi"])
    with c2:
        st.markdown(f"**{d['metode']}** — {d['parameter']}" + (f", seed {d['seed']}" if d["seed"] is not None else "") +
                    f". Model ini memakai **{len(vars_)} variabel**:")
        st.markdown("\n".join(f"- `{v}` — {arti_variabel(v)}" for v in vars_))
        with st.expander("Lihat susunan 30 bit"):
            st.markdown(html_kromosom(d["solusi"]), unsafe_allow_html=True)
            st.markdown('<div class="catatan">Bit 1 berarti variabel masuk model. Arahkan kursor ke kotak untuk melihat nama variabelnya.</div>', unsafe_allow_html=True)

    # jika SA dan GA acuan memilih panel yang sama
    acuan, _ = muat_acuan()
    if acuan["SA"]["solusi"] == acuan["GA"]["solusi"] and kunci.startswith("Acuan notebook") and d["metode"] != "Stepwise":
        st.info("Pada run acuan, SA dan GA memilih kombinasi variabel yang sama persis. Karena koefisien selalu ditaksir dengan MLE pada data latih yang sama, "
                "persamaan regresinya identik dan hasil prediksinya di data uji juga identik. Yang membedakan keduanya adalah jalan pencariannya (lihat grafik konvergensi), bukan model akhirnya.")

    m = taksir_model(d["solusi"])
    st.markdown("#### Persamaan regresi logistik (koefisien hasil fit pada data latih)")
    suku = []
    for b, v in zip(m["beta"][1:], vars_):
        nv = v.replace("_", r"\_")
        suku.append(("+ " if b >= 0 else "- ") + f"{abs(b):.3f}" + r"\,x_{\text{" + nv + "}}")
    persamaan = f"{m['beta'][0]:.3f} " + " ".join(suku)
    st.latex(r"\hat{P}(\text{ganas}\mid x)=\frac{1}{1+\exp\{-(\," + persamaan + r"\,)\}}")
    st.markdown("x adalah nilai yang sudah distandarkan (rata-rata 0 dan simpangan baku 1 menurut data latih). "
                + ("Karena iterasi MLE tidak konvergen (tanda separation), koefisien ditaksir dengan penaksir Firth." if m["firth"] else "Koefisien ditaksir dengan MLE (Newton-Raphson) dan iterasinya konvergen."))

    k1, k2 = st.columns([1.15, 1], gap="large")
    with k1:
        st.markdown("#### Kecocokan di data latih (BIC, kriteria pemilihan model)")
        st.metric("BIC pada data latih (398 pasien)", f"{m['bic']:.4f}", help="BIC = −2 ln L + k ln n. Inilah kriteria yang diminimumkan Stepwise, SA, dan GA.")
        tab = m["tabel"].copy()
        tampil = tab.copy()
        for kol in ["Koefisien", "SE"]:
            tampil[kol] = tampil[kol].map(lambda x: f"{x:.3f}")
        tampil["z"] = tampil["z"].map(lambda x: f"{x:.2f}")
        for kol in ["p-value Wald", "Odds ratio (per 1 SD)", "OR bawah 95%", "OR atas 95%"]:
            tampil[kol] = tampil[kol].map(lambda x: f"{x:.3g}")
        st.dataframe(tampil, hide_index=True, **LEBAR)
        st.markdown('<div class="catatan">Odds ratio dibaca sebagai perubahan odds tumor ganas untuk kenaikan <b>satu simpangan baku</b> variabel tersebut, '
                    'dengan prediktor lain tetap. Pada data ini kelas ganas dan jinak hampir terpisah sempurna, sehingga koefisien besar, '
                    'galat bakunya besar, dan interval kepercayaan Wald menjadi sangat lebar; yang lebih aman dibaca adalah arah (tanda) koefisien. '
                    'Ini hubungan statistik, bukan sebab-akibat.</div>', unsafe_allow_html=True)
        tombol_unduh_csv(tab, "koefisien_model.csv", "unduh_koef")
    with k2:
        st.markdown("### Hasil pada data uji")
        e = evaluasi_uji(d["solusi"], batas)
        u = e["ukur"]
        st.markdown(html_metrik([("ROC-AUC", f"{u['auc']:.3f}", "luas di bawah kurva ROC", "ungu"),
                                 ("Akurasi", f"{u['akurasi']:.3f}", f"ambang {batas:.2f}", "ungu"),
                                 ("Sensitivitas", f"{u['sensitivitas']:.3f}", "ganas yang terdeteksi", ""),
                                 ("Spesifisitas", f"{u['spesifisitas']:.3f}", "jinak yang benar", "")]), unsafe_allow_html=True)
        cm = e["cm"]
        fig = go.Figure(go.Heatmap(z=cm, x=["Prediksi jinak (0)", "Prediksi ganas (1)"], y=["Aktual jinak (0)", "Aktual ganas (1)"],
                                   text=[[f"TN = {cm[0, 0]}", f"FP = {cm[0, 1]}"], [f"FN = {cm[1, 0]}", f"TP = {cm[1, 1]}"]],
                                   texttemplate="%{text}", textfont=dict(size=16),
                                   colorscale=[[0, "#ffffff"], [1, ROSE]], showscale=False))
        fig.update_yaxes(autorange="reversed")
        gaya_fig(fig, 300, f"Confusion matrix data uji (ambang {batas:.2f})")
        st.plotly_chart(fig, **LEBAR, config={"displaylogo": False})
        pos = int(cm[1, 0] + cm[1, 1])
        st.markdown(f'<div class="catatan">Dari <b>{pos} sampel ganas</b> pada data uji, <b>{int(cm[1, 1])} berhasil dikenali</b> model '
                    f'dan {int(cm[1, 0])} terlewat (<b>false negative</b>: sampel ganas yang diprediksi jinak — kesalahan yang paling '
                    f'merugikan secara klinis). Dari {int(cm[0, 0] + cm[0, 1])} sampel jinak, {int(cm[0, 1])} keliru diprediksi ganas (false positive).</div>', unsafe_allow_html=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=e["fpr"], y=e["tpr"], mode="lines", name=f"{d['metode']} (AUC {u['auc']:.3f})", line=dict(color=GAYA[d["metode"]]["color"], width=2.5)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="tebakan acak", line=dict(color=ABU, dash="dot")))
    fig.update_xaxes(title="1 − spesifisitas", range=[-0.02, 1.02])
    fig.update_yaxes(title="Sensitivitas", range=[-0.02, 1.02])
    gaya_fig(fig, 380, "Kurva ROC di data uji")
    st.plotly_chart(fig, **LEBAR, config={"displaylogo": False})

    with st.expander("Detail statistika: multikolinearitas, separation, dan penaksir Firth"):
        st.markdown("**VIF variabel terpilih** (dihitung pada data latih; VIF > 10 biasanya dianggap multikolinearitas kuat):")
        vif = m["vif"].round(2).to_frame("VIF").reset_index().rename(columns={"index": "Variabel"})
        st.dataframe(vif, hide_index=True, **LEBAR_ISI)
        if (m["vif"] > 10).any():
            st.markdown(f"Ada variabel dengan VIF > 10: {', '.join(m['vif'][m['vif'] > 10].index)}. BIC hanya menilai kecocokan dan banyaknya parameter, "
                        "tidak memperhitungkan multikolinearitas, sehingga model dengan BIC terkecil bisa saja memuat pasangan variabel yang sangat berkorelasi. "
                        "Di Notebook 2 (bagian 17) ditunjukkan bahwa syarat VIF < 10 dapat dimasukkan ke objek Penilai (`batas_vif=10`) sehingga SA dan GA hanya mencari di antara model yang memenuhi syarat.")
        else:
            st.markdown("Semua VIF < 10; tidak ada tanda multikolinearitas kuat.")
        st.markdown("""
**Separation.** Jika suatu kombinasi variabel memisahkan kelas ganas dan jinak dengan sempurna pada data latih, MLE regresi logistik tidak ada
(koefisien terus membesar). Di `seleksi.py`, iterasi Newton-Raphson yang tidak konvergen dalam 25 langkah dipakai sebagai tanda separation;
model seperti itu ditaksir ulang dengan **penaksir Firth (1993)**, yang menambahkan koreksi pada fungsi skor sehingga koefisien tetap terhingga.
BIC model Firth dihitung dari log-likelihood biasa pada koefisien Firth, jadi semua model tetap dibandingkan dengan satu kriteria yang sama.

**Untuk apa hasil ini?** Dashboard ini adalah alat belajar tentang seleksi variabel dan perilaku SA/GA. Angka sensitivitas atau spesifisitas di sini
tidak dimaksudkan sebagai rekomendasi diagnosis klinis.
""")
    tab_uji = pd.DataFrame([{"Model": kunci, "Jumlah variabel": len(vars_), "Variabel": ", ".join(vars_), "BIC latih": round(m["bic"], 4),
                             "Ambang": batas, "ROC-AUC": round(u["auc"], 4), "Akurasi": round(u["akurasi"], 4),
                             "Sensitivitas": round(u["sensitivitas"], 4), "Spesifisitas": round(u["spesifisitas"], 4),
                             "TN": cm[0, 0], "FP": cm[0, 1], "FN": cm[1, 0], "TP": cm[1, 1]}])
    tombol_unduh_csv(tab_uji, "evaluasi_model.csv", "unduh_uji", "Unduh ringkasan evaluasi (CSV)")


# =============================================================================
# 8. HALAMAN: PANDUAN
# =============================================================================
def halaman_panduan():
    st.markdown("""
### Alur singkat memakai dashboard

1. **01 — Data & Statistik Deskriptif** memperkenalkan data: komposisi kelas, distribusi tiap pengukuran menurut jenis tumor, dan hubungan antarvariabel. Tombol **Mulai eksperimen** membawa langsung ke halaman eksperimen.
2. **02 — Eksperimen SA & GA**: pilih metode, seed, dan jumlah ulangan pada baris atas, lalu tekan **Jalankan**. Parameter rinci (α, p₀, L, N, pc, pm, jatah evaluasi, batas variabel) ada di panel lipat *Atur parameter SA dan GA* — hanya parameter metode yang dipilih yang ditampilkan. Saat dibuka pertama kali grafik berisi *Hasil acuan notebook*; hasil baru berlabel *Hasil run ini*.
3. Tekan **Simpan sebagai pembanding** supaya kurva run ini tetap tergambar, lalu ubah satu parameter (seed tetap) dan jalankan lagi — kedua kurva tertumpuk. Preset demo menyiapkan perbandingan mutasi GA dan pendinginan SA dengan satu klik, dan pesannya menyebutkan parameter mana yang berubah.
4. Mode **Ringkasan 30 ulangan** memakai hasil eksperimen tersimpan (12 pengaturan × 30 seed) untuk melihat pola yang berulang, bukan satu run saja.
5. **03 — Model & Evaluasi** menampilkan model yang dipilih (variabel, persamaan, BIC data latih) terpisah dari hasil pada data uji (confusion matrix, sensitivitas, spesifisitas, ROC-AUC).

Hasil run tetap tersimpan selama tab browser terbuka, termasuk saat berpindah menu; memuat ulang halaman menghapusnya.
""")

    st.markdown("### Arti parameter")
    st.dataframe(pd.DataFrame([
        ["SA", "α (faktor pendinginan)", "0,80 / 0,95 / 0,99", "Setiap 25 iterasi suhu dikalikan α. α kecil: suhu cepat turun, pencarian cepat menjadi 'serakah'. α dekat 1: suhu lama tinggi, lebih banyak menjelajah."],
        ["SA", "p₀ (peluang penerimaan awal)", "0,50 / 0,80 / 0,95", "Menentukan suhu awal: T₀ = −d / ln(p₀), d = rata-rata kenaikan BIC dari 30 langkah acak. p₀ besar berarti di awal solusi yang lebih buruk lebih sering diterima."],
        ["GA", "N (ukuran populasi)", "10 / 30 / 50", "Banyak kromosom per generasi. Jatah 3.000 evaluasi dibagi N, jadi N besar berarti lebih sedikit generasi."],
        ["GA", "pc (peluang crossover)", "0,10 / 0,50 / 0,80", "Peluang sepasang induk bertukar potongan bit (satu titik potong)."],
        ["GA", "pm (peluang mutasi per bit)", "0 / 1/30 / 0,20", "Setiap bit dibalik dengan peluang pm. pm = 0: tidak ada mutasi, populasi hanya mengombinasikan bit yang sudah ada."],
        ["Semua", "Seed", "bilangan bulat", "Benih bilangan acak. Seed dan parameter sama → hasil sama persis, sehingga pengaruh satu parameter bisa dilihat dengan adil."],
        ["Semua", "Jatah evaluasi", "3.000 (bebas 200–20.000)", "Banyaknya permintaan evaluasi BIC per run; dipakai sebagai kriteria berhenti SA dan GA supaya adil. Model yang sama tidak dihitung dua kali (cache)."],
        ["SA", "L", "bawaan 25", "Banyak iterasi sebelum suhu diturunkan sekali."],
        ["Semua", "Batas maksimum variabel", "bawaan 10", "Model paling banyak memuat sekian variabel."],
        ["Semua", "Ulangi dengan berapa seed", "1–10", "Menjalankan pengaturan yang sama untuk beberapa seed berurutan, untuk membedakan kebetulan dari pola."],
    ], columns=["Metode", "Parameter", "Nilai di Notebook 3 (di aplikasi bebas diatur)", "Arti"]), hide_index=True, **LEBAR)

    st.markdown("### Istilah di grafik dan tabel")
    st.markdown("""
- **BIC** = −2 ln L + k ln n, dihitung pada data latih (n = 398); k = banyak koefisien termasuk intersep. Makin kecil makin baik.
- **BIC terbaik sejauh ini**: nilai BIC terkecil yang sudah ditemukan sampai evaluasi ke-x. Garis turun = ada perbaikan; garis datar = belum ada perbaikan.
- **Evaluasi saat BIC terbaik pertama tercapai**: pada permintaan evaluasi ke berapa model terbaik run itu pertama kali ditemukan (ukuran kecepatan konvergensi).
- **BIC acuan terbaik yang ditemukan (45,318)**: BIC terkecil dari seluruh eksperimen, dengan variabel mean_perimeter, mean_concave_points, worst_texture, worst_area. Pemeriksaan menyeluruh di Notebook 3 memastikan ini terbaik untuk model berukuran ≤ 5 variabel; untuk 6–10 variabel tidak diperiksa menyeluruh.
- **Stepwise**: maju-mundur dari model kosong dengan kriteria BIC; tidak acak, jadi hasilnya satu (BIC 53,296).
""")

    st.markdown("### Contoh alur demo 3–5 menit")
    st.markdown("""
1. Buka **01 — Data & Statistik Deskriptif** sebentar: komposisi 357 jinak / 212 ganas, lalu tunjukkan mean_radius lawan mean_perimeter (r ≈ 1) sebagai alasan perlu seleksi variabel. Tekan **Mulai eksperimen**.
2. Di **02 — Eksperimen SA & GA**: tunjukkan garis Stepwise (BIC 53,296, 3 variabel) sebagai pembanding, dan kurva acuan SA/GA yang turun sampai 45,318.
3. Tekan preset **GA tanpa mutasi vs GA dengan mutasi** (atau lakukan manual: pm = 0 → Jalankan → Simpan sebagai pembanding → pm = 1/30 → Jalankan). Baca kedua kurva: kapan masing-masing berhenti membaik.
4. Buka **Ringkasan 30 ulangan**, pilih GA dan pm: tunjukkan boxplot dan persentase run yang mencapai BIC acuan, supaya kesimpulan tidak bergantung pada satu seed.
5. Buka **03 — Model & Evaluasi**: tunjukkan persamaan regresi model terpilih, odds ratio, dan confusion matrix di data uji (jelaskan arti false negative).
""")
    st.markdown("### Menjalankan sendiri")
    st.code("pip install -r requirements.txt\nstreamlit run app.py", language="bash")
    st.markdown("Kode sumber dan panduan lengkap (instalasi, unggah ke GitHub, deploy ke Streamlit Community Cloud) ada di README.md dan docs/PANDUAN.md di repository proyek.")


# =============================================================================
# 9. KERANGKA UTAMA
# =============================================================================
MENU = ["01 — Data & Statistik Deskriptif", "02 — Eksperimen SA & GA", "03 — Model & Evaluasi", "04 — Panduan"]


def main():
    awal_sesi()
    with st.sidebar:
        st.markdown("<h2 style='margin:0 0 6px 0'>Menu</h2>", unsafe_allow_html=True)
        halaman = st.radio("Halaman", MENU, label_visibility="collapsed", key="menu")
        n_run, n_p = len(st.session_state["hasil_run"]), len(st.session_state["pembanding"])
        st.markdown(f"<div class='sb-status'>Sesi ini: <b>{n_run}</b> run terakhir · <b>{n_p}</b> pembanding<br>"
                    f"Warna: <span style='color:{ROSE};font-weight:700'>■ SA</span> "
                    f"<span style='color:{UNGU};font-weight:700'>■ GA</span> "
                    f"<span style='color:{ABU};font-weight:700'>■ Stepwise</span></div>", unsafe_allow_html=True)

    st.markdown(f"""
    <div class="kop">
      <h1>{JUDUL}</h1>
      <p class="sub">Simulated Annealing dan Algoritma Genetika memilih variabel; regresi logistik memprediksi tumor ganas — data WDBC, 569 sampel, 30 variabel.</p>
    </div>""", unsafe_allow_html=True)

    if halaman == MENU[0]:
        halaman_data()
    elif halaman == MENU[1]:
        halaman_eksperimen()
    elif halaman == MENU[2]:
        halaman_model()
    else:
        halaman_panduan()


if __name__ == "__main__":
    main()
