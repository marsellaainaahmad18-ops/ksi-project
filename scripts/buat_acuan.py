"""
scripts/buat_acuan.py
Membuat berkas data/acuan_notebook2.json: hasil "run acuan" yang sama dengan
Notebook 2, yaitu Stepwise, SA (seed 1, alpha 0,95, p0 0,8) dan GA (seed 1,
N 30, pc 0,8, pm 1/30), masing-masing dengan riwayat BIC terbaik sejauh ini.

Berkas ini dipakai dashboard untuk mengisi grafik saat aplikasi pertama kali
dibuka (label "Hasil acuan notebook"), supaya halaman tidak kosong dan tidak
perlu menghitung ulang setiap kali aplikasi dimuat. Jika berkas ini tidak ada,
dashboard menghitungnya sendiri (sekitar 10 detik) dan menyimpannya di cache.

Cara menjalankan (dari folder proyek):
    python scripts/buat_acuan.py
"""
import json
import os
import sys

import numpy as np

AKAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AKAR)
from seleksi import (Penilai, siapkan_data, stepwise, simulated_annealing,  # noqa: E402
                     algoritma_genetika)


def main():
    X_latih, X_uji, y_latih, y_uji, nama = siapkan_data()
    p = X_latih.shape[1]
    keluar = {}

    pen = Penilai(X_latih, y_latih)
    h = stepwise(pen, p)
    keluar["Stepwise"] = dict(solusi="".join(map(str, h["solusi"])), bic=float(h["bic"]),
                             riwayat=[float(v) for v in h["riwayat"]], evaluasi=int(h["evaluasi"]),
                             waktu=float(h["waktu"]), parameter="maju-mundur, kriteria BIC", seed=None)

    pen = Penilai(X_latih, y_latih)
    h = simulated_annealing(pen, p, np.random.default_rng(1), jatah=3000, alpha=0.95, p0=0.8)
    keluar["SA"] = dict(solusi="".join(map(str, h["solusi"])), bic=float(h["bic"]),
                       riwayat=[float(v) for v in h["riwayat"]], evaluasi=int(h["evaluasi"]),
                       waktu=float(h["waktu"]), parameter="alpha=0.95, p0=0.8", seed=1,
                       alpha=0.95, p0=0.8)

    pen = Penilai(X_latih, y_latih)
    h = algoritma_genetika(pen, p, np.random.default_rng(1), jatah=3000, N=30, pc=0.8, pm=1 / 30)
    keluar["GA"] = dict(solusi="".join(map(str, h["solusi"])), bic=float(h["bic"]),
                       riwayat=[float(v) for v in h["riwayat"]], evaluasi=int(h["evaluasi"]),
                       waktu=float(h["waktu"]), parameter="N=30, pc=0.8, pm=1/30", seed=1,
                       N=30, pc=0.8, pm=1 / 30, generasi=int(h["generasi"]))

    folder = os.path.join(AKAR, "data")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "acuan_notebook2.json"), "w") as f:
        json.dump(keluar, f)
    for k, v in keluar.items():
        print(f"{k:9s} BIC {v['bic']:.4f}  variabel: {[nama[i] for i, b in enumerate(v['solusi']) if b == '1']}")


if __name__ == "__main__":
    main()
