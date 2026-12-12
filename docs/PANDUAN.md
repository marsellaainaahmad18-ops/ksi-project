# Panduan Instalasi, Akses, dan Penggunaan Dashboard

Dashboard: *Seleksi Variabel Regresi Logistik dengan Simulated Annealing dan Algoritma Genetika*
(studi kasus data WDBC).
Marsella Amelia | NRP 6003252004 | Magister Statistika ITS | Komputasi Statistika Intensif.

Bagian ini disusun supaya bisa langsung dipakai sebagai lampiran laporan (panduan akses dan user
manual). Ganti placeholder `[URL_GITHUB_SAYA]` dan `[URL_STREAMLIT_SAYA]` dengan tautan asli setelah
repository diunggah dan aplikasi dideploy.

## 1. Akses aplikasi

Ada dua cara mengakses, dengan dua tautan yang berbeda fungsinya.

**a. Lewat browser, tanpa instalasi.** Buka `[URL_STREAMLIT_SAYA]` di Chrome, Edge, Firefox, atau
Safari (laptop atau HP). Pembukaan pertama setelah aplikasi lama tidak dibuka bisa memerlukan sekitar
satu menit karena server gratis "membangunkan" aplikasi; pembukaan berikutnya cepat. Tidak perlu
akun apa pun.

**b. Dijalankan di komputer sendiri.** Kode sumber ada di `[URL_GITHUB_SAYA]`. Klik tombol hijau
**Code** lalu **Download ZIP**, ekstrak, buka terminal/Anaconda Prompt di folder hasil ekstrak, lalu:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Browser membuka `http://localhost:8501`. Cara ini dipakai bila internet bermasalah. Dibutuhkan Python
3.9 ke atas (diuji pada Python 3.13; paket: streamlit, plotly, numpy, pandas, scipy, scikit-learn).

## 2. Susunan layar

Bagian atas setiap halaman memuat judul singkat dashboard. Menu ada di sisi kiri: **01 — Data &
Statistik Deskriptif**, **02 — Eksperimen SA & GA**, **03 — Model & Evaluasi**, **04 — Panduan**.
Halaman 01 adalah pembuka: memperkenalkan data dan memuat tombol **Mulai eksperimen** yang langsung
membuka halaman eksperimen; identitas lengkap proyek ada di panel "Informasi proyek" halaman itu.
Hasil run yang sudah dibuat tetap tersimpan saat berpindah menu (hilang jika halaman dimuat ulang).

## 3. Menu 02 — Eksperimen SA & GA

Halaman ini adalah pusat demo. Ada dua mode yang dipilih lewat tombol radio di atas grafik.

### Mode "Satu run"

Saat pertama dibuka, grafik sudah terisi dengan label **Hasil acuan notebook**: kurva SA dan GA seed 1
dengan parameter bawaan, sama dengan run di Notebook 2, dibaca dari `data/acuan_notebook2.json`.

Baris atas berisi kontrol utama: pilihan metode (SA / GA / SA dan GA), seed, jumlah ulangan seed, dan
tombol **Jalankan**. Parameter rinci ada di panel lipat **Atur parameter SA dan GA** — hanya parameter
metode yang sedang dipilih yang ditampilkan:

| Kontrol | Nilai (bawaan = Notebook 2/3) | Arti |
|---|---|---|
| Jalankan SA / Jalankan GA | centang | metode yang dijalankan (boleh keduanya) |
| Faktor pendinginan α | 0,50–0,999 (bawaan 0,95) | setiap L iterasi suhu dikalikan α |
| Peluang penerimaan awal p₀ | 0,05–0,99 (bawaan 0,80) | menentukan suhu awal T₀ = −d / ln(p₀) |
| L | 1–500 (bawaan 25) | iterasi per penurunan suhu |
| Ukuran populasi N | 4–300 (bawaan 30) | kromosom per generasi |
| Peluang crossover pc | 0–1 (bawaan 0,80) | peluang sepasang induk bertukar potongan |
| Peluang mutasi per bit pm | 0–0,5 (bawaan 1/30 ≈ 0,0333) | peluang setiap bit dibalik; 0 = tanpa mutasi |
| Jatah evaluasi BIC | 200–20.000 (bawaan 3.000) | kriteria berhenti SA dan GA |
| Batas maksimum variabel | 1–30 (bawaan 10) | model paling banyak memuat sekian variabel |
| Seed | bilangan bulat (bawaan 1) | benih bilangan acak |
| Ulangi dengan berapa seed | 1–10 (bawaan 1) | menjalankan pengaturan yang sama untuk seed berurutan |

Semua parameter bebas diatur sehingga dosen dapat meminta nilai apa pun (misalnya pc = 0,3 atau pm = 0,05)
dan hasilnya langsung dihitung. Nilai yang dicoba di Notebook 3 (α 0,80/0,95/0,99; p₀ 0,50/0,80/0,95;
N 10/30/50; pc 0,10/0,50/0,80; pm 0/1/30/0,20) tetap tersedia untuk perbandingan dengan hasil tersimpan.
Di grafik juga ditampilkan dua titik acuan tanpa seleksi variabel: model kosong dan model penuh 30
variabel, untuk menjawab pertanyaan "tanpa SA/GA bagaimana".

Setiap run SA/GA diberi jatah 3.000 permintaan evaluasi BIC. Permintaan untuk model yang sudah pernah
dihitung dijawab dari cache, jadi jumlah model berbeda yang dihitung bisa lebih kecil dari 3.000.
Stepwise tidak memakai jatah: ia berjalan sampai tidak ada langkah yang menurunkan BIC.

Tombol:

- **Jalankan**: menjalankan metode terpilih. Menggeser kontrol tidak menghitung apa pun; perhitungan hanya terjadi saat tombol ini ditekan. Hasil muncul
  dengan label **Hasil run ini**, lengkap dengan parameter, seed, dan lama run.
- **Simpan sebagai pembanding**: kurva run ini disimpan dan tetap tergambar ketika run berikutnya
  dibuat, sehingga dua pengaturan bisa dibandingkan pada satu grafik.
- **Kembali ke parameter awal**: mengembalikan semua kontrol ke nilai bawaan.
- **Hapus semua pembanding**: membersihkan kurva pembanding.
- Preset **GA tanpa mutasi vs GA dengan mutasi**: menjalankan GA pm = 0 (disimpan sebagai
  pembanding) lalu GA pm = 1/30, dengan seed, N, dan pc yang sedang dipilih.
- Preset **Pendinginan SA: α 0,80 / 0,95 / 0,99**: tiga run SA dengan seed dan p₀ yang sama.

Cara manual untuk membandingkan dua nilai satu parameter (misalnya mutasi): centang hanya GA, pilih
pm = 0, tekan **Jalankan**, tekan **Simpan sebagai pembanding**, ganti pm menjadi 1/30
(seed dan parameter lain tetap), tekan **Jalankan** lagi. Kedua kurva tertumpuk.

Membaca grafik utama:

- Sumbu X: permintaan evaluasi BIC ke-berapa. Satuan ini sama untuk SA dan GA, sehingga keduanya
  bisa dibandingkan secara adil (satu generasi GA memakai N evaluasi, satu iterasi SA satu evaluasi).
- Sumbu Y: BIC terbaik yang sudah ditemukan sampai titik itu. Makin rendah makin baik.
- Garis turun berarti ditemukan kombinasi variabel dengan BIC lebih kecil; garis datar berarti belum
  ditemukan perbaikan. Belah ketupat menandai evaluasi saat BIC terbaik pertama kali tercapai.
- Garis putus-putus abu-abu: BIC akhir Stepwise (pembanding). Garis ungu: BIC acuan terbaik yang
  ditemukan (45,318).
- Hanya riwayat yang benar-benar tercatat yang digambar. Kurva SA mulai pada evaluasi ke-32 karena 31
  evaluasi pertama dipakai untuk model awal dan menentukan suhu awal.

Di bawah grafik ada kalimat pembacaan yang disusun dari angka run itu sendiri, tabel hasil (metode,
parameter, seed, BIC terbaik, jumlah dan nama variabel, jumlah evaluasi, evaluasi saat BIC terbaik
pertama tercapai, waktu), tombol unduh tabel (CSV) dan grafik (HTML interaktif; PNG lewat ikon kamera
di pojok kanan atas grafik), serta susunan 30 bit setiap model.

### Mode "Ringkasan 30 ulangan"

Memakai hasil eksperimen tersimpan di `data/hasil_skenario.csv`: 12 pengaturan (satu parameter
diubah pada satu waktu) × 30 seed = 360 run, rancangan yang sama dengan Notebook 3. Aplikasi tidak
menjalankan ulang 360 percobaan.

Pilih metode (SA/GA) dan parameter yang diubah; kelompoknya berisi dua nilai yang diubah dan
pengaturan bawaan. Tiga tampilan: **Boxplot BIC akhir** (30 titik per pengaturan), **Pita
konvergensi** (median BIC terbaik dan rentang kuartil 25–75% dari 30 run), dan **Frekuensi variabel
terpilih** (persen run yang memilih setiap variabel). Di bawahnya: tabel ringkasan kelompok (median
dan kuartil BIC, persen run yang mencapai BIC acuan, median evaluasi sampai BIC terbaik, median
waktu), hasil uji Kruskal-Wallis, tabel seluruh 12 pengaturan + Stepwise, perbandingan SA bawaan lawan
GA bawaan (Mann-Whitney), dan tombol unduh CSV.

## 4. Menu 01 — Data & Statistik Deskriptif

Halaman pembuka. Komposisi kelas digambar sebagai satu batang (357 jinak, 212 ganas, dengan jumlah dan
persentase pada grafik). Bagian "Distribusi pengukuran menurut jenis tumor" menampilkan dua boxplot
sejajar per kelas dengan skala sama, median dan rentang antarkuartil per kelas, serta satu-dua kalimat
pembacaan yang ikut berubah saat pengukuran diganti. Bagian "Hubungan antarvariabel" menampilkan
diagram pencar dua variabel dengan nilai korelasi pada judul (bawaan mean_radius lawan mean_perimeter).
Peta korelasi 30 × 30 dan tabel statistik deskriptif (n, rata-rata, simpangan baku, median, kuartil,
minimum, maksimum; bisa disaring dan diunduh; dihitung dari seluruh 569 sampel) ada di panel lipat.

## 5. Menu 03 — Model & Evaluasi

Dua bagian terpisah: **Model yang dipilih** dan **Hasil pada data uji**.
Pilih model: acuan notebook (Stepwise, SA, GA), run ini, atau pembanding. Ditampilkan variabel
terpilih beserta artinya, persamaan regresi logistik dengan koefisien hasil fit, tabel koefisien
dengan SE, uji Wald, odds ratio per kenaikan satu simpangan baku beserta interval kepercayaan 95%,
BIC data latih, lalu ROC-AUC, akurasi, sensitivitas, spesifisitas, confusion matrix (kelas positif =
ganas; ambang bawaan 0,5 dan bisa digeser), dan kurva ROC pada data uji. Bagian **Detail statistika**
memuat VIF, catatan separation, dan penaksir Firth. Semua angka di sini adalah hasil pembelajaran
statistika, bukan rekomendasi diagnosis.

## 6. Contoh alur demo (3–5 menit)

1. Halaman 01: tunjukkan komposisi kelas dan contoh mean_radius lawan mean_perimeter (r ≈ 1), lalu tekan Mulai eksperimen.
2. Halaman 02: tunjukkan garis Stepwise (BIC 53,296; 3 variabel) dan kurva acuan SA/GA (45,318).
3. Jalankan preset GA tanpa mutasi vs dengan mutasi; baca kedua kurva.
4. Ringkasan 30 ulangan: GA, parameter pm; tunjukkan boxplot dan persen mencapai acuan.
5. Halaman 03: persamaan model SA/GA, odds ratio, confusion matrix di data uji.

Naskah lengkap ada di `docs/NASKAH_DEMO.md`.

## 7. Pemecahan masalah

| Gejala | Penyebab | Cara memperbaiki |
|---|---|---|
| Streamlit Cloud menyatakan `app.py` tidak ditemukan | `app.py` ada di dalam subfolder atau *Main file path* salah | pastikan `app.py` di tingkat teratas repository dan *Main file path* = `app.py` |
| `ModuleNotFoundError` | `requirements.txt` tidak ada di tingkat teratas / belum `pip install` | letakkan `requirements.txt` sejajar `app.py`, lalu **Reboot** aplikasi; lokal: `pip install -r requirements.txt` |
| Peringatan berkas hasil eksperimen tidak ditemukan | folder `data` tidak terunggah | unggah folder `data`, atau jalankan `python scripts/jalankan_skenario.py` lalu unggah hasilnya |
| Aplikasi lama sekali saat pertama dibuka | aplikasi gratis sedang "tidur"; atau `acuan_notebook2.json` tidak ada | tunggu sampai selesai; buka tautan 10 menit sebelum presentasi; pastikan berkas acuan terunggah |
| Tema tidak pink | `.streamlit/config.toml` tidak terunggah | buat berkas itu lewat **Add file → Create new file** di GitHub |
| Internet kelas bermasalah | — | jalankan secara lokal: `streamlit run app.py` |

## 8. Cara upload ke GitHub dan deploy ke Streamlit Community Cloud

Langkah lengkapnya, termasuk cara memperbarui satu berkas setelah revisi dan cara menguji tautan dari
jendela samaran, ada di `README.md` bagian "Cara upload ke GitHub lewat browser" dan "Dari GitHub
sampai dashboard bisa dibuka dosen".
