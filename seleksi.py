"""
seleksi.py
Kode inti Final Project Komputasi Statistika Intensif (Topik B)
Seleksi variabel regresi logistik dengan Stepwise, Simulated Annealing (SA),
dan Algoritma Genetika (GA) pada data Breast Cancer Wisconsin (Diagnostic).

Penulis : Marsella Amelia (NRP 6003252004)

Isi modul:
  1. siapkan_data()     : membaca data, membagi latih/uji, menstandarkan x
  2. Penilai            : menaksir regresi logistik (MLE, Firth bila perlu)
                          dan menghitung BIC satu model (satu deretan 0/1)
  3. stepwise()         : stepwise maju-mundur berbasis BIC
  4. simulated_annealing()
  5. algoritma_genetika()
  6. nilai_prediksi()   : akurasi, sensitivitas, spesifisitas, AUC di data uji

Catatan penting:
  - SA dan GA HANYA memilih variabel (deretan 0/1).
    Koefisien beta selalu ditaksir dengan MLE (Newton-Raphson / IRLS).
  - Satu model paling banyak MAKS_VAR = 10 variabel (alasan: kejadian per
    variabel dan separation, lihat rancangan).
  - Semua metode diberi jatah yang sama: banyaknya evaluasi BIC.
"""

import time
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

MAKS_VAR = 10  # batas jumlah variabel dalam satu model


# =============================================================================
# 1. DATA
# =============================================================================
def siapkan_data(seed=2026, proporsi_uji=0.30):
    """Membaca data WDBC, y = 1 untuk ganas, membagi data latih/uji secara
    berstrata, lalu menstandarkan x memakai rata-rata dan sd data latih."""
    d = load_breast_cancer()
    X = d.data
    y = (d.target == 0).astype(int)            # di sklearn 0 = malignant
    nama = [n.replace(" ", "_") for n in d.feature_names]

    X_latih, X_uji, y_latih, y_uji = train_test_split(
        X, y, test_size=proporsi_uji, stratify=y, random_state=seed)

    rata, sd = X_latih.mean(axis=0), X_latih.std(axis=0)
    X_latih = (X_latih - rata) / sd
    X_uji = (X_uji - rata) / sd
    return X_latih, X_uji, y_latih, y_uji, nama


# =============================================================================
# 2. MENAKSIR REGRESI LOGISTIK DAN MENGHITUNG BIC
# =============================================================================
def _sigmoid(eta):
    return 1.0 / (1.0 + np.exp(-np.clip(eta, -35, 35)))


def _loglik(y, eta):
    # log L = sum[ y*eta - ln(1 + e^eta) ], ditulis stabil secara numerik
    return float(np.sum(y * eta - np.logaddexp(0.0, eta)))


def taksir_logistik(X, y, maks_iter=25, tol=1e-8):
    """MLE regresi logistik dengan Newton-Raphson (IRLS).
    Mengembalikan (beta, konvergen). X sudah berisi kolom intersep.
    Jika terjadi separation, MLE tidak ada: koefisien terus membesar dan
    iterasi tidak pernah konvergen. Pada data ini, model yang tidak terpisah
    selalu konvergen kurang dari 20 iterasi (dicek pada 300 model acak dengan
    uji pemrograman linear), jadi 'tidak konvergen dalam 25 iterasi' dipakai
    sebagai tanda separation."""
    beta = np.zeros(X.shape[1])
    for _ in range(maks_iter):
        p = _sigmoid(X @ beta)
        W = p * (1 - p)
        gradien = X.T @ (y - p)
        hessian = (X * W[:, None]).T @ X
        try:
            langkah = np.linalg.solve(hessian + 1e-10 * np.eye(len(beta)), gradien)
        except np.linalg.LinAlgError:
            return beta, False
        beta = beta + langkah
        if np.max(np.abs(langkah)) < tol:
            return beta, True
    return beta, False


def taksir_firth(X, y, maks_iter=25, tol=1e-5):
    """Penaksir Firth (1993): skor dimodifikasi dengan elemen diagonal
    matriks hat, sehingga koefisien tetap terhingga walau ada separation.
    U*(beta) = X'(y - p + h(0,5 - p)),  h = diag(W^1/2 X (X'WX)^-1 X' W^1/2)"""
    beta = np.zeros(X.shape[1])
    I = 1e-10 * np.eye(X.shape[1])
    for _ in range(maks_iter):
        p = _sigmoid(X @ beta)
        W = p * (1 - p)
        info = (X * W[:, None]).T @ X + I
        L = np.linalg.cholesky(info)
        Z = np.linalg.solve(L, (X * np.sqrt(W)[:, None]).T)   # Z'Z = matriks hat
        h = np.sum(Z * Z, axis=0)
        skor = X.T @ (y - p + h * (0.5 - p))
        langkah = np.linalg.solve(info, skor)
        besar = np.max(np.abs(langkah))
        if besar > 5:                      # batasi langkah agar stabil
            langkah *= 5 / besar
        beta = beta + langkah
        if besar < tol:
            break
    return beta


class Penilai:
    """Menghitung BIC untuk satu model (deretan 0/1).
    - Hasil disimpan (cache) agar model yang sama tidak dihitung dua kali.
    - self.evaluasi menghitung berapa kali BIC diminta (dipakai sebagai jatah).
    - batas_vif (pilihan): jika diisi, misalnya 10, model yang memuat variabel
      dengan VIF > batas_vif dianggap tidak layak (BIC = tak hingga), sehingga
      tidak akan dipilih oleh stepwise, SA, maupun GA. Bawaan: None (mati).
    """

    def __init__(self, X, y, batas_vif=None):
        self.X, self.y = X, y
        self.n = len(y)
        self.batas_vif = batas_vif
        self.cache = {}
        self.evaluasi = 0
        self.pakai_firth = 0
        self.ditolak_vif = 0

    def vif_maks(self, idx):
        """VIF terbesar di antara variabel model (diagonal invers matriks korelasi)."""
        if len(idx) < 2:
            return 1.0
        R = np.corrcoef(self.X[:, idx].T)
        try:
            return float(np.max(np.diag(np.linalg.inv(R))))
        except np.linalg.LinAlgError:
            return np.inf

    def bic(self, s):
        """s: array 0/1 sepanjang p. BIC = -2 ln L + k ln n."""
        self.evaluasi += 1
        kunci = np.asarray(s, dtype=np.uint8).tobytes()
        if kunci in self.cache:
            return self.cache[kunci]
        idx = np.flatnonzero(s)
        if self.batas_vif is not None and self.vif_maks(idx) > self.batas_vif:
            self.ditolak_vif += 1
            self.cache[kunci] = np.inf          # model tidak layak
            return np.inf
        Xs = np.column_stack([np.ones(self.n), self.X[:, idx]])
        beta, ok = taksir_logistik(Xs, self.y)
        if not ok:
            beta = taksir_firth(Xs, self.y)
            self.pakai_firth += 1
        k = Xs.shape[1]                       # jumlah koefisien termasuk intersep
        nilai = -2 * _loglik(self.y, Xs @ beta) + k * np.log(self.n)
        self.cache[kunci] = nilai
        return nilai

    def koefisien(self, s):
        idx = np.flatnonzero(s)
        Xs = np.column_stack([np.ones(self.n), self.X[:, idx]])
        beta, ok = taksir_logistik(Xs, self.y)
        return beta if ok else taksir_firth(Xs, self.y)


# =============================================================================
# 3. STEPWISE MAJU-MUNDUR (pembanding, tanpa SA/GA)
# =============================================================================
def stepwise(penilai, p, maks_var=MAKS_VAR):
    """Mulai dari model kosong. Tiap langkah coba semua 'tambah satu' dan
    'buang satu', pilih yang paling menurunkan BIC. Berhenti jika tak ada."""
    t0 = time.perf_counter()
    s = np.zeros(p, dtype=np.uint8)
    terbaik = penilai.bic(s)
    riwayat = [terbaik]
    while True:
        kandidat = []
        for j in range(p):
            s2 = s.copy()
            s2[j] = 1 - s2[j]
            if s2.sum() > maks_var:
                continue
            kandidat.append((penilai.bic(s2), j))
        b, j = min(kandidat)
        if b < terbaik - 1e-9:
            s[j] = 1 - s[j]
            terbaik = b
            riwayat.append(terbaik)
        else:
            break
    return dict(solusi=s, bic=terbaik, riwayat=riwayat,
                evaluasi=penilai.evaluasi, waktu=time.perf_counter() - t0)


# =============================================================================
# 4. SIMULATED ANNEALING
# =============================================================================
def solusi_awal_acak(rng, p, maks_var=MAKS_VAR):
    """Initial solution: model acak berisi 1 sampai maks_var variabel."""
    s = np.zeros(p, dtype=np.uint8)
    k = rng.integers(1, maks_var + 1)
    s[rng.choice(p, k, replace=False)] = 1
    return s


def tetangga(rng, s, maks_var=MAKS_VAR):
    """Balik satu bit acak. Jika hasilnya > maks_var variabel, undi ulang."""
    while True:
        s2 = s.copy()
        j = rng.integers(len(s))
        s2[j] = 1 - s2[j]
        if s2.sum() <= maks_var:
            return s2


def simulated_annealing(penilai, p, rng, jatah=3000, alpha=0.95, p0=0.8,
                        L=25, s_awal=None, maks_var=MAKS_VAR):
    """SA untuk seleksi variabel.
    alpha : laju pendinginan, T = alpha*T setiap L iterasi
    p0    : peluang menerima solusi lebih buruk di awal (menentukan T0)
    Stopping criterion: jatah evaluasi BIC habis."""
    t0 = time.perf_counter()
    e0 = penilai.evaluasi
    s = solusi_awal_acak(rng, p, maks_var) if s_awal is None else s_awal.copy()
    f = penilai.bic(s)
    # jika memakai syarat VIF dan model awal tidak layak, undi ulang model awal
    while not np.isfinite(f) and penilai.evaluasi - e0 < jatah:
        s = solusi_awal_acak(rng, p, maks_var)
        f = penilai.bic(s)

    # suhu awal: rata-rata kenaikan BIC dari 30 langkah acak, T0 = -d/ln(p0)
    # (tetangga yang tidak layak, BIC tak hingga, tidak ikut dihitung)
    naik = []
    for _ in range(30):
        d = penilai.bic(tetangga(rng, s, maks_var)) - f
        if np.isfinite(d) and d > 0:
            naik.append(d)
    d_rata = np.mean(naik) if naik else 1.0
    T = -d_rata / np.log(p0)

    terbaik_s, terbaik_f = s.copy(), f
    riwayat = []                     # BIC terbaik setelah tiap evaluasi
    iterasi = 0
    while penilai.evaluasi - e0 < jatah:
        s2 = tetangga(rng, s, maks_var)
        f2 = penilai.bic(s2)
        selisih = f2 - f
        if selisih <= 0 or rng.random() < np.exp(-selisih / T):
            s, f = s2, f2            # terima
        if f < terbaik_f:
            terbaik_s, terbaik_f = s.copy(), f
        riwayat.append(terbaik_f)
        iterasi += 1
        if iterasi % L == 0:
            T *= alpha               # turunkan suhu
    return dict(solusi=terbaik_s, bic=terbaik_f, riwayat=riwayat,
                T_akhir=T, evaluasi=penilai.evaluasi - e0,
                waktu=time.perf_counter() - t0)


# =============================================================================
# 5. ALGORITMA GENETIKA
# =============================================================================
def perbaiki(rng, s, maks_var=MAKS_VAR):
    """Jika kromosom memuat > maks_var variabel, buang kelebihannya secara acak."""
    idx = np.flatnonzero(s)
    if len(idx) > maks_var:
        buang = rng.choice(idx, len(idx) - maks_var, replace=False)
        s[buang] = 0
    return s


def algoritma_genetika(penilai, p, rng, jatah=3000, N=30, pc=0.8, pm=None,
                       maks_var=MAKS_VAR):
    """GA untuk seleksi variabel.
    N  : ukuran populasi
    pc : peluang crossover satu titik
    pm : peluang mutasi per gen (default 1/p)
    Seleksi turnamen ukuran 2, elitisme 1.
    Stopping criterion: jatah evaluasi BIC habis."""
    t0 = time.perf_counter()
    e0 = penilai.evaluasi
    pm = 1.0 / p if pm is None else pm

    # initial solution: N kromosom acak
    pop = np.array([solusi_awal_acak(rng, p, maks_var) for _ in range(N)])
    fit = np.array([penilai.bic(c) for c in pop])
    riwayat = [fit.min()] * N
    generasi = 0

    while penilai.evaluasi - e0 < jatah:
        # --- seleksi turnamen: ambil 2 acak, BIC terkecil jadi induk ---
        a, b = rng.integers(N, size=(2, N))
        induk = np.where((fit[a] <= fit[b])[:, None], pop[a], pop[b])

        # --- crossover satu titik ---
        anak = induk.copy()
        for i in range(0, N - 1, 2):
            if rng.random() < pc:
                titik = rng.integers(1, p)
                anak[i, titik:], anak[i + 1, titik:] = induk[i + 1, titik:], induk[i, titik:]

        # --- mutasi bit-flip per gen ---
        balik = rng.random(anak.shape) < pm
        anak = np.where(balik, 1 - anak, anak).astype(np.uint8)

        # --- perbaikan batas maks_var ---
        for i in range(N):
            perbaiki(rng, anak[i], maks_var)

        fit_anak = np.empty(N)
        for i in range(N):
            if penilai.evaluasi - e0 >= jatah:
                fit_anak[i:] = np.inf
                break
            fit_anak[i] = penilai.bic(anak[i])
            riwayat.append(min(min(riwayat), fit_anak[i]))

        # --- elitisme: kromosom terbaik lama menggantikan anak terburuk ---
        e = np.argmin(fit)
        w = np.argmax(fit_anak)
        anak[w], fit_anak[w] = pop[e], fit[e]

        pop, fit = anak, fit_anak
        generasi += 1

    i = np.argmin(fit)
    return dict(solusi=pop[i].copy(), bic=fit[i], riwayat=riwayat,
                generasi=generasi, evaluasi=penilai.evaluasi - e0,
                waktu=time.perf_counter() - t0)


# =============================================================================
# 6. KEMAMPUAN PREDIKSI DI DATA UJI
# =============================================================================
def nilai_prediksi(penilai, s, X_uji, y_uji, batas=0.5):
    """Akurasi, sensitivitas, spesifisitas, dan AUC model terpilih di data uji."""
    beta = penilai.koefisien(s)
    idx = np.flatnonzero(s)
    Xu = np.column_stack([np.ones(len(y_uji)), X_uji[:, idx]])
    prob = _sigmoid(Xu @ beta)
    tebak = (prob >= batas).astype(int)
    tp = np.sum((tebak == 1) & (y_uji == 1)); tn = np.sum((tebak == 0) & (y_uji == 0))
    fp = np.sum((tebak == 1) & (y_uji == 0)); fn = np.sum((tebak == 0) & (y_uji == 1))
    # AUC = peluang skor pasien ganas > skor pasien jinak (Mann-Whitney)
    pos, neg = prob[y_uji == 1], prob[y_uji == 0]
    auc = (np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])) / (len(pos) * len(neg))
    return dict(akurasi=(tp + tn) / len(y_uji), sensitivitas=tp / (tp + fn),
                spesifisitas=tn / (tn + fp), auc=auc)
