# Naskah Demo Dashboard (3–5 menit)

Marsella Amelia | NRP 6003252004

Sebelum mulai: buka tautan aplikasi 10 menit lebih awal supaya sudah "bangun", atau jalankan
`streamlit run app.py` di laptop sebagai cadangan. Pastikan menu berada di **01 — Data & Statistik Deskriptif** (halaman pembuka), dan belum ada run.

---

**(0:00) Tujuan seleksi variabel.** *Menu: 01 — Data & Statistik Deskriptif, lalu tekan "Mulai eksperimen"*

"Data yang saya pakai adalah Wisconsin Diagnostic Breast Cancer: 569 sampel, 30 ukuran inti sel,
responsnya tumor ganas atau jinak. Modelnya regresi logistik. Pertanyaannya: dari 30 variabel ini,
kombinasi mana yang sebaiknya masuk model? Ada lebih dari satu miliar kombinasi, jadi tidak mungkin
dicoba semua. Di sini SA dan GA bertugas memilih variabel; koefisien regresinya tetap ditaksir dengan
MLE. Ukuran yang diminimumkan adalah BIC pada data latih, dan setiap metode dibatasi paling banyak
sepuluh variabel."

Tunjuk baris alur di panel atas: 30 kandidat → dipilih → regresi logistik → evaluasi di data uji.

**(0:45) Stepwise sebagai pembanding.** *Tunjuk garis putus-putus abu-abu di grafik*

"Pembanding tanpa SA atau GA adalah stepwise: mulai dari model kosong, tiap langkah menambah atau
membuang satu variabel yang paling menurunkan BIC. Hasilnya BIC 53,296 dengan tiga variabel:
worst_texture, worst_area, worst_smoothness. Kurva SA dan GA yang ada di layar adalah run acuan seed 1
dengan parameter bawaan; keduanya turun melewati garis stepwise dan berhenti di 45,318 dengan empat
variabel. Sumbu X-nya jumlah permintaan evaluasi BIC, supaya SA dan GA dibandingkan dengan satuan
yang sama: satu generasi GA itu tiga puluh evaluasi, satu iterasi SA satu evaluasi."

**(1:30) Mengubah satu parameter.** *Tekan preset "GA tanpa mutasi vs GA dengan mutasi"* (atau
manual: centang GA saja, pm = 0, Jalankan, Simpan sebagai pembanding, ganti pm = 1/30, Jalankan)

"Sekarang saya ubah satu parameter saja: peluang mutasi GA. Seed, populasi, dan crossover saya biarkan
sama, jadi perbedaan yang muncul memang karena mutasi."

Tunggu beberapa detik sampai pesan "Preset dijalankan" muncul, lalu tunjuk kedua kurva.

**(2:15) Membaca grafik konvergensi.**

"Kurva pembanding adalah GA tanpa mutasi. Perhatikan ia cepat mendatar: tanpa mutasi, populasi
hanya bisa mengombinasikan bit yang sudah ada, dan setelah beberapa generasi semua kromosom mirip,
sehingga tidak ada kombinasi baru yang dicoba. Kurva yang satu lagi, GA dengan mutasi 1/30, terus
menemukan perbaikan dan [baca dari kalimat di bawah grafik: BIC akhirnya ..., pertama kali tercapai
pada evaluasi ke-...]. Garis turun berarti ditemukan kombinasi dengan BIC lebih kecil, garis datar
berarti belum ada perbaikan."

Jika kebetulan kedua BIC akhir sama: "Hasil akhirnya sama, tetapi yang berbeda adalah evaluasi saat
BIC itu pertama kali tercapai, yaitu ... lawan ..., dan ini baru satu seed."

Bila sempat, *klik mode "Ringkasan 30 ulangan", pilih GA dan pm*: "Supaya tidak bergantung pada satu
seed, ini hasil 30 ulangan dari Notebook 3: tanpa mutasi hanya 3% run yang mencapai BIC acuan,
dengan mutasi 1/30 sekitar 77%, dan mutasi 0,20 tidak ada yang mencapai; uji Kruskal-Wallis-nya
signifikan. Parameter lain yang berpengaruh nyata adalah laju pendinginan SA; ukuran populasi dan
p₀ tidak berpengaruh nyata pada BIC akhir, p₀ hanya pada kecepatannya."

**(3:30) Model terpilih dan hasil di data uji.** *Menu: 03 — Model & Evaluasi, pilih "Acuan notebook — SA"*

"Ini model yang dipilih SA, sama dengan pilihan GA: mean_perimeter, mean_concave_points,
worst_texture, worst_area. Persamaan regresi logistiknya ditampilkan dengan koefisien hasil fit, dan
odds ratio dibaca per kenaikan satu simpangan baku. Karena data ini hampir terpisah sempurna,
koefisiennya besar dan interval kepercayaannya lebar, jadi yang saya baca adalah arahnya."

Gulir ke bagian kanan: "Di data uji, 171 pasien yang tidak pernah dipakai untuk memilih variabel,
akurasinya 0,936 dan AUC 0,977; model stepwise akurasinya sama, AUC 0,973. Confusion matrix:
false negative enam, artinya enam sampel ganas yang diprediksi jinak; itu kesalahan yang paling
dihindari secara klinis, dan ambangnya bisa digeser kalau mau menukar sensitivitas dengan
spesifisitas."

**(4:30) Penutup.**

"Jadi dashboard ini memperlihatkan tiga hal: stepwise sebagai pembanding, SA dan GA yang menemukan
BIC lebih kecil dengan jatah evaluasi yang sama, dan pengaruh parameter yang bisa dilihat langsung
dengan mengubah satu kontrol lalu menjalankan ulang. Kode dan data hasil eksperimen ada di GitHub,
dan aplikasinya bisa dibuka lewat tautan Streamlit tanpa instalasi."

---

Catatan untuk diri sendiri:

- Kalimat angka yang muncul di bawah grafik selalu dihitung dari run yang sedang tampil; baca dari
  layar, jangan hafalan, karena seed lain memberi angka berbeda.
- Jangan menyebut 45,318 sebagai optimum global. Sebut "BIC acuan terbaik yang ditemukan", dan
  pemeriksaan menyeluruh baru sampai lima variabel.
- Jika dosen minta parameter tertentu (misalnya crossover 0,1), ubah di form, tekan Jalankan, dan
  baca hasilnya apa adanya.
