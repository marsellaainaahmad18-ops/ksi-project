"""
scripts/jalankan_skenario.py
Menghasilkan ulang berkas hasil eksperimen 30 ulangan yang dibaca dashboard.

Rancangannya sama persis dengan Notebook 3: 12 pengaturan (satu parameter
diubah pada satu waktu, parameter lain pada nilai bawaan) x 30 seed (1..30),
jatah 3.000 evaluasi BIC per jalan, data latih yang sama (seed pembagian 2026).

Keluaran (ditulis ke folder data/ di tingkat atas proyek):
  data/hasil_skenario.csv       satu baris per jalan (360 baris)
  data/kurva_konvergensi.npz    riwayat "BIC terbaik sejauh ini" per jalan,
                                dipakai untuk pita konvergensi (median dan
                                kuartil) di dashboard
  data/info_skenario.json       BIC acuan, BIC stepwise, waktu pembuatan

Cara menjalankan (dari folder proyek, bukan dari dalam scripts/):
    python scripts/jalankan_skenario.py
Lama: sekitar 10-40 menit tergantung komputer. Dashboard TIDAK menjalankan
ini sendiri; cukup dijalankan sekali lalu hasilnya ikut diunggah ke GitHub.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

# supaya seleksi.py di tingkat atas proyek bisa diimpor dari mana pun
AKAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AKAR)
from seleksi import (Penilai, siapkan_data, stepwise, simulated_annealing,  # noqa: E402
                     algoritma_genetika, nilai_prediksi)

ULANGAN = 30
JATAH = 3000

SKENARIO = [
    # (metode, parameter yang diubah, nilai, argumen lengkap)
    ("SA", "alpha", 0.80, dict(alpha=0.80, p0=0.8)),
    ("SA", "alpha", 0.95, dict(alpha=0.95, p0=0.8)),   # bawaan
    ("SA", "alpha", 0.99, dict(alpha=0.99, p0=0.8)),
    ("SA", "p0", 0.50, dict(alpha=0.95, p0=0.5)),
    ("SA", "p0", 0.95, dict(alpha=0.95, p0=0.95)),
    ("GA", "N", 10, dict(N=10, pc=0.8, pm=1 / 30)),
    ("GA", "N", 30, dict(N=30, pc=0.8, pm=1 / 30)),    # bawaan
    ("GA", "N", 50, dict(N=50, pc=0.8, pm=1 / 30)),
    ("GA", "pc", 0.1, dict(N=30, pc=0.1, pm=1 / 30)),
    ("GA", "pc", 0.5, dict(N=30, pc=0.5, pm=1 / 30)),
    ("GA", "pm", 0.0, dict(N=30, pc=0.8, pm=0.0)),
    ("GA", "pm", 0.2, dict(N=30, pc=0.8, pm=0.2)),
]


def kurva_penuh(riwayat, jatah=JATAH):
    """Riwayat BIC terbaik dibuat sepanjang jatah (sama dengan Notebook 3)."""
    r = list(riwayat)
    if len(r) < jatah:
        r = [r[0]] * (jatah - len(r)) + r
    return np.array(r[:jatah], dtype=np.float64)


def main():
    X_latih, X_uji, y_latih, y_uji, nama = siapkan_data()
    p = X_latih.shape[1]

    pen = Penilai(X_latih, y_latih)
    sw = stepwise(pen, p)

    catatan, kurva, label_kurva = [], [], []
    mulai = time.perf_counter()
    for metode, param, nilai, arg in SKENARIO:
        label = f"{metode} {param}={nilai:g}"
        for seed in range(1, ULANGAN + 1):
            rng = np.random.default_rng(seed)
            pen = Penilai(X_latih, y_latih)
            if metode == "SA":
                h = simulated_annealing(pen, p, rng, jatah=JATAH, **arg)
            else:
                h = algoritma_genetika(pen, p, rng, jatah=JATAH, **arg)
            kv = kurva_penuh(h["riwayat"])
            ukur = nilai_prediksi(pen, h["solusi"], X_uji, y_uji)
            catatan.append({
                "metode": metode, "parameter": param, "nilai": nilai, "label": label,
                "seed": seed, "bic": h["bic"], "jumlah_var": int(h["solusi"].sum()),
                "solusi": "".join(map(str, h["solusi"])),
                "eval_sampai_terbaik": int(np.argmax(kv <= h["bic"] + 1e-9)) + 1,
                "waktu": h["waktu"], "akurasi": ukur["akurasi"], "auc": ukur["auc"],
            })
            kurva.append(kv.astype(np.float32))      # disimpan float32 supaya berkas kecil
            label_kurva.append(label)
        print(f"{label:16s} selesai ({time.perf_counter() - mulai:6.0f} detik berjalan)", flush=True)

    hasil = pd.DataFrame(catatan)
    folder = os.path.join(AKAR, "data")
    os.makedirs(folder, exist_ok=True)
    hasil.to_csv(os.path.join(folder, "hasil_skenario.csv"), index=False)
    np.savez_compressed(os.path.join(folder, "kurva_konvergensi.npz"),
                        kurva=np.vstack(kurva), label=np.array(label_kurva),
                        seed=hasil["seed"].values)
    patokan = float(min(hasil["bic"].min(), sw["bic"]))
    info = {
        "bic_acuan": patokan,
        "model_acuan": hasil.loc[hasil["bic"].idxmin(), "solusi"],
        "bic_stepwise": float(sw["bic"]),
        "solusi_stepwise": "".join(map(str, sw["solusi"])),
        "ulangan": ULANGAN, "jatah": JATAH, "total_jalan": len(hasil),
        "dibuat": time.strftime("%Y-%m-%d %H:%M"),
        "lama_detik": round(time.perf_counter() - mulai),
    }
    with open(os.path.join(folder, "info_skenario.json"), "w") as f:
        json.dump(info, f, indent=2)
    print("Selesai. BIC acuan:", round(patokan, 4), "| total jalan:", len(hasil))


if __name__ == "__main__":
    main()
