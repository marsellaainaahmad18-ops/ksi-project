# Ringkasan untuk Bab IV (Hasil dan Pembahasan)

Bahan ini merangkum apa yang ditampilkan aplikasi dan hasil nyata dari notebook/aplikasi. Angka-angka
di bawah diambil dari Notebook 2 dan 3 serta berkas `data/` yang dipakai aplikasi; sesuaikan
pembulatan dengan gaya laporan.

## 4.1 Cara kerja aplikasi

Aplikasi dibangun dengan Python, Streamlit, dan Plotly, memakai modul `seleksi.py` yang sama dengan
notebook, sehingga angka di aplikasi dan di notebook berasal dari kode yang sama. Alurnya: data WDBC
(569 sampel, 30 prediktor, ganas = 1) dibagi 70:30 secara berstrata dengan seed 2026 (398 latih, 171
uji); prediktor distandarkan memakai rata-rata dan simpangan baku data latih; satu model dinyatakan
sebagai deretan 30 bit (bit 1 = variabel masuk), paling banyak 10 variabel; kriteria pemilihan adalah
BIC = −2 ln L + k ln n pada data latih dengan koefisien MLE (penaksir Firth bila iterasi tidak
konvergen karena separation); data uji hanya dipakai untuk evaluasi akhir.

Empat menu. *Eksperimen SA dan GA* adalah halaman demo: mode "Coba satu run" menjalankan SA dan/atau
GA dengan parameter dan seed pilihan pengguna (jatah 3.000 permintaan evaluasi BIC per run) dan
menggambar kurva BIC terbaik sejauh ini terhadap jumlah evaluasi, dengan BIC akhir Stepwise sebagai
garis pembanding; kurva run dapat disimpan sebagai pembanding supaya dua pengaturan tertumpuk pada
satu grafik. Mode "Ringkasan 30 ulangan" membaca hasil eksperimen tersimpan (12 pengaturan × 30
seed) dan menampilkan boxplot, pita konvergensi, frekuensi variabel terpilih, dan uji Kruskal-Wallis.
*Kenali Data* menjelaskan arti 30 variabel dan sebarannya. *Model dan Evaluasi* menampilkan
persamaan regresi, odds ratio per satu simpangan baku, BIC latih, serta ROC-AUC, sensitivitas,
spesifisitas, dan confusion matrix di data uji. *Panduan* memuat petunjuk pemakaian.

Saat aplikasi dibuka, grafik langsung terisi run acuan Notebook 2 (dibaca dari berkas, berlabel
"Hasil acuan notebook"); hasil run baru diberi label "Hasil run ini" beserta parameter dan seed-nya.
Hasil disimpan di sesi sehingga berpindah menu tidak menghitung ulang. Tabel dan grafik bisa diunduh
(CSV, HTML, PNG).

## 4.2 Perbandingan performa metode

Run acuan (seed 1, parameter bawaan), Notebook 2:

| Metode | BIC latih | Variabel | Evaluasi BIC | Akurasi uji | Sensitivitas | Spesifisitas | AUC uji |
|---|---|---|---|---|---|---|---|
| Stepwise | 53,296 | worst_texture, worst_area, worst_smoothness (3) | 181 | 0,936 | 0,906 | 0,953 | 0,973 |
| SA (α 0,95; p₀ 0,8) | 45,318 | mean_perimeter, mean_concave_points, worst_texture, worst_area (4) | 3.000 | 0,936 | 0,922 | 0,944 | 0,977 |
| GA (N 30; pc 0,8; pm 1/30) | 45,318 | sama dengan SA (4) | 3.000 | 0,936 | 0,922 | 0,944 | 0,977 |

Stepwise berhenti pada model tiga variabel dengan BIC 53,296 karena tidak ada lagi langkah tambah
atau buang satu variabel yang menurunkan BIC (optimum lokal). SA dan GA, dengan jatah 3.000 evaluasi,
menemukan model empat variabel dengan BIC 45,318, yang di Notebook 3 dipastikan terbaik di antara
seluruh 174.437 model berukuran paling banyak lima variabel (pemeriksaan menyeluruh untuk 6–10
variabel tidak dilakukan, sehingga disebut "BIC acuan terbaik yang ditemukan", bukan optimum global).
Di data uji, ketiga model memberi akurasi yang sama (0,936), sedangkan model SA/GA sedikit lebih baik
pada AUC (0,977 lawan 0,973) dan sensitivitas (0,922 lawan 0,906) dengan spesifisitas sedikit lebih
rendah. Pada validasi silang 10-fold yang diulang 5 kali, AUC rata-rata 0,994 (SA/GA) lawan 0,991
(Stepwise). Uji G kedua model signifikan (p < 10⁻¹⁰⁰), Hosmer-Lemeshow tidak menolak kesesuaian, dan
semua koefisien signifikan pada uji LR. Catatan: model SA/GA memuat mean_perimeter dan worst_area
dengan VIF 12,45 dan 10,27; BIC tidak memperhitungkan multikolinearitas. Bila syarat VIF < 10
dimasukkan ke dalam Penilai, model terbaik yang ditemukan SA/GA adalah model enam variabel dengan BIC
51,463 (masih lebih kecil dari Stepwise dengan syarat yang sama, 63,354).

Karena SA dan GA memilih panel yang sama, persamaan regresi dan seluruh ukuran prediksinya identik;
yang membedakan keduanya adalah jalan pencariannya. Pada 30 ulangan dengan parameter bawaan (Notebook
3): SA mencapai BIC acuan pada 60% ulangan, GA 77%; median evaluasi sampai BIC terbaik 1.601 (SA)
lawan 1.151 (GA), p Mann-Whitney 0,057; median BIC akhir keduanya 45,318 (p = 0,226); waktu per run
SA lebih singkat (median 6,1 lawan 8,3 detik di laptop, p < 0,001). Stepwise jauh lebih cepat (0,2
detik, 181 evaluasi) tetapi tidak pernah mencapai BIC acuan.

## 4.3 Pengaruh variasi parameter

Eksperimen Notebook 3: satu parameter diubah pada satu waktu, 30 seed, jatah 3.000 evaluasi.

| Metode | Parameter | Nilai | % capai BIC acuan | BIC rata-rata | Median evaluasi sampai terbaik |
|---|---|---|---|---|---|
| SA | α | 0,80 / **0,95** / 0,99 | 30 / **60** / 3 | 52,15 / **47,37** / 56,36 | 470 / **1.601** / 2.215 |
| SA | p₀ | 0,50 / **0,80** / 0,95 | 60 / **60** / 40 | 47,69 / **47,37** / 48,63 | 1.018 / **1.601** / 2.258 |
| GA | N | 10 / **30** / 50 | 77 / **77** / 80 | 47,34 / **46,54** / 46,40 | 1.019 / **1.151** / 1.501 |
| GA | pc | 0,10 / 0,50 / **0,80** | 47 / 77 / **77** | 47,94 / 46,30 / **46,54** | 1.616 / 1.470 / **1.151** |
| GA | pm | 0 / **1/30** / 0,20 | 3 / **77** / 0 | 59,23 / **46,54** / 59,71 | 315 / **1.151** / 1.820 |

Uji Kruskal-Wallis pada BIC akhir: α berpengaruh nyata (p < 0,001), p₀ tidak (p = 0,166), N tidak
(p = 0,824), pc berpengaruh (p = 0,044), pm berpengaruh nyata (p < 0,001). Pada evaluasi sampai BIC
terbaik: α, p₀, dan pm berpengaruh nyata; N dan pc tidak.

Pembacaan:

- **Laju pendinginan SA (α).** α = 0,80 mendingin terlalu cepat: pencarian menjadi serakah sejak
  awal, cepat berhenti (median 470 evaluasi) dan sering terjebak (hanya 30% mencapai acuan). α = 0,99
  terlalu lambat: suhu masih tinggi saat jatah habis, sehingga BIC akhirnya buruk (3%). α = 0,95
  adalah titik tengah dengan hasil terbaik.
- **Peluang penerimaan awal SA (p₀).** Tidak mengubah BIC akhir secara nyata, tetapi mengubah
  kecepatan: p₀ besar berarti suhu awal tinggi dan lebih lama "mengembara" sebelum menetap.
- **Ukuran populasi GA (N).** Dengan jatah evaluasi yang sama, populasi 10, 30, dan 50 memberi
  BIC akhir yang tidak berbeda nyata; populasi besar hanya memerlukan lebih banyak evaluasi sampai
  terbaik.
- **Crossover GA (pc).** pc = 0,10 menurunkan persentase mencapai acuan menjadi 47% karena
  pertukaran bit antar induk jarang terjadi; pc 0,5 dan 0,8 setara.
- **Mutasi GA (pm).** Parameter paling menentukan. Tanpa mutasi (pm = 0), populasi cepat seragam
  dan pencarian berhenti dini (median 315 evaluasi, hanya 3% mencapai acuan). Mutasi terlalu besar
  (0,20, sekitar enam bit per kromosom) membuat pencarian hampir acak dan tidak ada ulangan yang
  mencapai acuan. Mutasi kecil (1/30, rata-rata satu bit) memberi keseimbangan terbaik.

Di aplikasi, pengaruh ini dapat ditunjukkan langsung: preset "GA tanpa mutasi vs GA dengan mutasi"
(seed sama) memperlihatkan kurva pm = 0 yang mendatar lebih awal dibanding kurva pm = 1/30. Contoh
dari pengujian aplikasi dengan seed 7: GA pm = 0 berhenti pada BIC 60,43 (7 variabel), GA pm = 1/30
mencapai 45,318 (4 variabel). Satu run hanya memberi satu contoh; pola yang berulang pada 30 ulangan
di mode "Ringkasan 30 ulangan" yang menjadi dasar kesimpulan.

Catatan reproduksi: berkas `data/hasil_skenario.csv` yang dibaca aplikasi dihasilkan ulang oleh
`scripts/jalankan_skenario.py` dengan rancangan dan seed yang sama dengan Notebook 3. Rata-rata BIC
tiap pengaturan sama dengan notebook (satu pengaturan, GA pc = 0,5, berbeda tipis: 46,29 lawan
46,30); waktu komputasi bergantung pada komputer.
