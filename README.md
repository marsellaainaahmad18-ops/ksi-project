# Seleksi Variabel Regresi Logistik dengan Simulated Annealing dan Algoritma Genetika

Dashboard interaktif (Python + Streamlit + Plotly) untuk EAS Komputasi Statistika Intensif.
Studi kasus: klasifikasi tumor payudara pada data Wisconsin Diagnostic Breast Cancer (WDBC).

**Marsella Amelia | NRP 6003252004**
Magister Statistika, Institut Teknologi Sepuluh Nopember

| Tautan | Kegunaan |
|---|---|
| Kode sumber (GitHub): [URL_GITHUB_SAYA] | melihat dan mengunduh seluruh kode, data hasil eksperimen, dan panduan |
| Aplikasi (Streamlit Community Cloud): [URL_STREAMLIT_SAYA] | membuka dan mencoba dashboard di browser tanpa instalasi |

> Ganti kedua placeholder di atas dengan tautan asli setelah repository diunggah dan aplikasi dideploy
> (lihat `docs/PANDUAN.md`). Jangan mencantumkan tautan sebelum aplikasi benar-benar bisa dibuka.

## Apa yang dilakukan dashboard ini

Dari 30 ciri inti sel, dicari kombinasi variabel yang paling membantu regresi logistik membedakan
tumor ganas (y = 1) dan jinak (y = 0). Tiga pendekatan dibandingkan dengan data, kriteria (BIC pada
data latih), dan batas (paling banyak 10 variabel) yang sama:

1. regresi logistik dengan seleksi **Stepwise** (pembanding statistika tanpa SA/GA),
2. regresi logistik dengan seleksi **Simulated Annealing (SA)**,
3. regresi logistik dengan seleksi **Algoritma Genetika (GA)**.

SA dan GA hanya memilih variabel. Koefisien regresi selalu ditaksir dengan MLE (Newton-Raphson;
penaksir Firth jika terjadi separation). Kemampuan prediksi dinilai pada data uji yang tidak pernah
dipakai untuk memilih variabel.

Empat menu: **01 — Data & Statistik Deskriptif** (komposisi kelas, distribusi tiap pengukuran menurut
jenis tumor dengan narasi yang ikut berubah, hubungan antarvariabel, tabel statistik deskriptif),
**02 — Eksperimen SA & GA** (simulator: semua parameter, jatah evaluasi, batas variabel, dan seed
bebas diatur lalu dijalankan ulang dalam hitungan detik, dengan grafik konvergensi selebar halaman;
plus mode *Ringkasan 30 ulangan* dari hasil tersimpan), **03 — Model & Evaluasi** (model yang dipilih
terpisah dari hasil pada data uji), dan **04 — Panduan**.

## Struktur proyek

```
dashboard-seleksi-variabel-sa-ga/
  app.py                      aplikasi Streamlit (seluruh tampilan)
  seleksi.py                  kode inti: data, BIC, Stepwise, SA, GA, ukuran prediksi (sama dengan notebook)
  requirements.txt            dependensi Python
  README.md                   berkas ini
  .gitignore
  .streamlit/config.toml      tema warna
  data/
    acuan_notebook2.json      run acuan Notebook 2 (Stepwise, SA seed 1, GA seed 1) untuk grafik awal
    hasil_skenario.csv        hasil eksperimen 30 ulangan: 12 pengaturan x 30 seed (360 baris)
    kurva_konvergensi.npz     riwayat BIC terbaik tiap jalan (untuk pita konvergensi)
    info_skenario.json        BIC acuan, BIC stepwise, waktu pembuatan
  scripts/
    jalankan_skenario.py      membuat ulang tiga berkas hasil eksperimen (10-40 menit, sekali saja)
    buat_acuan.py             membuat ulang acuan_notebook2.json (sekitar 10 detik)
  notebooks/                  tiga notebook analisis (eksplorasi, seleksi & uji model, analisis parameter)
  docs/
    PANDUAN.md                instalasi, unggah ke GitHub, deploy ke Streamlit Cloud, penggunaan, pemecahan masalah
    NASKAH_DEMO.md            naskah demo 3-5 menit
    RINGKASAN_BAB4.md         ringkasan untuk Bab IV laporan
    screenshot/               tangkapan layar tiap halaman (bahan laporan dan PPT)
```

Aplikasi hanya memakai path relatif terhadap lokasi `app.py`. Data WDBC dimuat dari scikit-learn
(`load_breast_cancer`), jadi tidak ada berkas data mentah yang perlu diunduh.

## Menjalankan secara lokal

Diuji dengan Python 3.13 (Linux) dan paket pada `requirements.txt`; Python 3.9-3.12 juga seharusnya
bisa karena tidak ada sintaks khusus versi baru.

```bash
cd dashboard-seleksi-variabel-sa-ga
pip install -r requirements.txt
streamlit run app.py
```

Browser akan membuka `http://localhost:8501`. Jika tidak terbuka otomatis, ketik alamat itu sendiri.
Cara ini juga menjadi cadangan untuk demo jika internet kelas bermasalah.

## Cara upload ke GitHub lewat browser (tanpa git)

1. Ekstrak berkas ZIP di komputer. Buka folder `dashboard-seleksi-variabel-sa-ga` dan pastikan
   `app.py` dan `requirements.txt` ada langsung di dalamnya (bukan di dalam folder lain lagi).
2. Masuk ke https://github.com, klik tanda **+** di kanan atas, pilih **New repository**.
   Isi *Repository name* `dashboard-seleksi-variabel-sa-ga`, pilih **Public**, centang
   **Add a README file** (supaya branch `main` langsung ada), lalu klik **Create repository**.
3. Di halaman repository, klik **Add file** lalu **Upload files**. Buka folder proyek di komputer,
   pilih **semua isi folder** (`app.py`, `seleksi.py`, `requirements.txt`, `README.md`, folder
   `data`, `scripts`, `docs`, `notebooks`), lalu seret ke area unggah. Jangan mengunggah berkas ZIP-nya, dan jangan
   menyeret folder pembungkus `dashboard-seleksi-variabel-sa-ga` itu sendiri; yang diunggah adalah
   isinya. GitHub menerima seretan folder (`data/`, `scripts/`, `docs/`) dari Chrome atau Edge.
4. Gulir ke bawah, isi pesan commit (misalnya "unggah dashboard"), pastikan pilihan
   **Commit directly to the main branch**, lalu klik **Commit changes**. README.md hasil langkah 2
   akan tertimpa oleh README proyek; itu memang yang diinginkan.
5. Periksa hasilnya di halaman utama repository: `app.py`, `requirements.txt`, `seleksi.py` harus
   tampil di daftar paling atas (bukan di dalam subfolder), dan folder `data`, `scripts`, `docs`
   harus terlihat. Klik folder `data` dan pastikan ada `hasil_skenario.csv`,
   `kurva_konvergensi.npz`, `acuan_notebook2.json`, `info_skenario.json`.
6. Folder tersembunyi `.streamlit` sering tidak ikut terseret dari Windows/Mac Finder. Jika di
   repository tidak ada folder `.streamlit`, buat manual: klik **Add file** lalu **Create new file**,
   di kotak nama berkas ketik `.streamlit/config.toml` (tanda `/` otomatis membuat folder), tempel
   isi berkas `.streamlit/config.toml` dari komputer, lalu **Commit changes**. Tanpa berkas ini
   aplikasi tetap jalan, hanya warnanya menjadi tema bawaan Streamlit.
7. **Memperbarui satu berkas setelah revisi** (misalnya `app.py`): buka berkas itu di GitHub, klik
   ikon pensil (**Edit this file**), tempel isi baru, lalu **Commit changes**. Atau klik **Add file**
   lalu **Upload files** dan unggah `app.py` yang baru; berkas dengan nama sama akan tertimpa.
   Streamlit Cloud otomatis memasang ulang aplikasi beberapa menit setelah commit.

## Dari GitHub sampai dashboard bisa dibuka dosen (Streamlit Community Cloud)

1. Buka https://share.streamlit.io dan masuk dengan **Continue with GitHub**. Saat diminta,
   izinkan Streamlit mengakses akun GitHub (boleh dibatasi hanya ke repository ini).
2. Klik **Create app** (atau **New app**), pilih **Deploy a public app from GitHub**.
3. Isi: *Repository* `nama-akun-github/dashboard-seleksi-variabel-sa-ga`, *Branch* `main`,
   *Main file path* `app.py`. Di *App URL* boleh diisi nama pendek, misalnya
   `seleksi-variabel-sa-ga` (alamat menjadi `https://seleksi-variabel-sa-ga.streamlit.app`).
4. Klik **Advanced settings**, pilih *Python version* **3.12** (bawaan Community Cloud; 3.11 juga
   bisa). Tidak perlu mengisi *Secrets*. Klik **Save**, lalu **Deploy**. Versi Python tidak bisa
   diubah setelah aplikasi dideploy (harus hapus dan deploy ulang), dan berkas `runtime.txt` tidak
   dibaca oleh Community Cloud.
5. Tunggu 2-5 menit (log pemasangan terlihat di kanan). Begitu muncul halaman dashboard, salin
   alamatnya dari bilah alamat browser. Itulah [URL_STREAMLIT_SAYA].
6. Uji dari **jendela samaran/incognito** (Ctrl+Shift+N di Chrome) tanpa login: jika dashboard
   terbuka dan tombol **Jalankan eksperimen** bekerja, tautan siap dibagikan ke dosen.
7. Aplikasi gratis yang tidak dibuka beberapa hari akan "tidur"; pembukaan pertama memerlukan
   sekitar satu menit untuk bangun. Buka tautannya 10 menit sebelum presentasi.

Dua tautan yang dicantumkan di laporan dan dibedakan artinya:

- **URL GitHub** = `https://github.com/nama-akun/dashboard-seleksi-variabel-sa-ga` untuk melihat
  dan mengunduh source code;
- **URL aplikasi Streamlit** = `https://nama-app.streamlit.app` untuk membuka dashboard.

Tempat mengganti placeholder: tabel di awal README ini, bagian "Akses aplikasi" di
`docs/PANDUAN.md`, serta Lampiran 1 dan Bab IV laporan.

## Pemecahan masalah

| Gejala | Penyebab | Cara memperbaiki |
|---|---|---|
| Streamlit Cloud: *"Main module does not exist"* atau `app.py` tidak ditemukan | `app.py` terunggah di dalam subfolder (misalnya `dashboard-seleksi-variabel-sa-ga/app.py`), atau *Main file path* salah | Pastikan `app.py` ada di tingkat teratas repository; isi *Main file path* persis `app.py`. Jika terlanjur di subfolder, unggah ulang isi folder ke tingkat atas |
| `ModuleNotFoundError: No module named 'plotly'` (atau paket lain) | `requirements.txt` tidak ada di tingkat atas, atau namanya salah, atau lokal belum `pip install` | Pastikan `requirements.txt` sejajar dengan `app.py`; di Streamlit Cloud klik **Manage app** lalu **Reboot**; lokal jalankan `pip install -r requirements.txt` |
| `ModuleNotFoundError: No module named 'seleksi'` | `seleksi.py` tidak terunggah atau tidak sejajar dengan `app.py` | Unggah `seleksi.py` ke tingkat atas repository |
| Mode *Ringkasan 30 ulangan* menampilkan peringatan "Berkas data/hasil_skenario.csv tidak ditemukan" | Folder `data` tidak ikut terunggah | Unggah folder `data` beserta isinya, atau jalankan `python scripts/jalankan_skenario.py` di komputer (10-40 menit) lalu unggah hasilnya |
| Aplikasi sangat lama saat pertama dibuka (lebih dari 1 menit) | Aplikasi gratis sedang "tidur" dan harus dipasang ulang, atau `acuan_notebook2.json` tidak ada sehingga run acuan dihitung dulu | Tunggu sampai selesai (hanya pembukaan pertama); buka tautan sebelum kelas; pastikan `data/acuan_notebook2.json` terunggah |
| Warna tidak pink, memakai tema bawaan | `.streamlit/config.toml` tidak terunggah | Buat berkas `.streamlit/config.toml` lewat **Create new file** (langkah 6 di atas) |
| Run SA/GA di Streamlit Cloud lebih lambat daripada di laptop | Server gratis memakai CPU kecil | Normal; satu run SA/GA tetap selesai dalam belasan detik. Untuk demo yang mulus bisa juga memakai versi lokal |

## Membuat ulang berkas hasil eksperimen

Berkas di `data/` sudah disertakan sehingga aplikasi tidak perlu menghitung 360 percobaan. Jika
ingin membuatnya ulang (misalnya setelah mengubah `seleksi.py`):

```bash
python scripts/buat_acuan.py          # sekitar 10 detik
python scripts/jalankan_skenario.py   # 10-40 menit, menulis tiga berkas ke data/
```

Rancangan skenarionya sama dengan Notebook 3 (12 pengaturan x 30 seed, jatah 3.000 evaluasi BIC).
Rata-rata BIC tiap pengaturan sama dengan hasil Notebook 3; waktu komputasi dan beberapa angka
kecil bisa berbeda antar komputer.

## Pengujian yang sudah dilakukan

Uji lokal (Python 3.13, Streamlit 1.68, Plotly 7.2) memakai `streamlit.testing.AppTest` dan
screenshot browser: halaman utama terbuka dengan grafik acuan, data tersimpan terbaca, run SA dan GA
berjalan, parameter mutasi 0 benar-benar diterapkan (GA pm = 0 berhenti membaik lebih awal), dua
hasil bisa ditumpuk sebagai pembanding, parameter bebas (misalnya pc = 0,3, jatah 1.000) dan ulangan
3 seed untuk SA dan GA sekaligus berjalan, tabel CSV dan grafik bisa diunduh, dan berpindah menu tidak
menjalankan ulang eksperimen. Angka run acuan cocok dengan Notebook 2 (Stepwise BIC 53,2964; SA dan
GA seed 1 BIC 45,3183; akurasi uji 0,936; AUC 0,977/0,973). Pengujian di Streamlit Community Cloud
belum dilakukan dari akun pembuat; lakukan langkah 6 di bagian deploy setelah mengunggah.
