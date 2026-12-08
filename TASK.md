# Extractive Question Answering with Abstention

## 1. Tujuan dan definisi selesai

Temukan jawaban berupa potongan teks dari konteks berbahasa Inggris. Keluarkan status tanpa jawaban jika konteks tidak mendukung jawaban, dan ukur kemampuan menjawab dan menahan jawaban secara terpisah.

Kerjakan proyek dari direktori ini. Mulai dengan memeriksa data lokal, jalankan pelatihan dan evaluasi, muat ulang model untuk inferensi, lalu selesaikan visualisasi dan laporan. Simpan metrik dan contoh prediksi dari eksekusi yang benar-benar dijalankan. Jika model utama kalah dari baseline, laporkan perbandingan akhir apa adanya. Gunakan temuan dari validasi untuk membantu menjelaskan selisih.

## 2. Penyiapan lingkungan

1. Periksa versi Python, RAM, ruang disk, dan perangkat komputasi yang tersedia. Gunakan lingkungan virtual dengan versi Python yang kompatibel dengan dependensi proyek. Catat versi Python dan perangkat yang benar-benar dipakai.
2. Buat `requirements.txt` berisi dependensi yang dipakai beserta versinya. Gunakan `datasets` untuk membaca data lokal, pustaka pemodelan yang diperlukan untuk metode di bawah, dan pustaka plotting yang dapat berjalan tanpa antarmuka grafis.
3. Buat `run.py` sebagai titik masuk utama dengan subperintah `prepare`, `train`, `evaluate`, `visualize`, dan `predict`. Pisahkan implementasi ke modul jika membantu keterbacaan. Resolusikan lokasi data dan output dari direktori proyek ini. Sediakan opsi global `--output-dir` agar smoke run dan eksperimen terpisah dapat memakai lokasi keluaran sendiri.
4. Untuk smoke run, gunakan sejumlah kecil baris dari split train dan split tuning. Periksa bahwa pemuatan data, pelatihan singkat, penyimpanan model, pemuatan ulang, serta prediksi berjalan. Simpan hasil terpisah memakai `--output-dir outputs/smoke` dan dokumentasikan cara menentukan subset smoke run.

Contoh urutan perintah dari root proyek setelah kode dan dependensi tersedia.

```text
python -m pip install -r requirements.txt
python run.py --help
python run.py prepare --seed 42
python run.py train --seed 42
python run.py evaluate
python run.py visualize
python run.py predict --input examples/inference.jsonl --output outputs/predictions/examples.jsonl
```

Mulai dengan seed `42` dan simpan seed yang dijalankan di konfigurasi. Jika perlu membatasi komputasi, lakukan pilot sebelum pelatihan penuh. Tetapkan ukuran subset secara deterministik di dalam split masing-masing dan simpan ID yang digunakan. Pertahankan aturan pengelompokan dan prosedur evaluasi di bagian berikut. Jelaskan cakupan hasil dan ukuran aktual jika memakai subset.

## 3. Kontrak dataset

SQuAD v2 lokal menyediakan 130.319 pertanyaan `train` dan 11.873 `validation`. Gunakan `question`, `context`, `answers.text`, dan `answers.answer_start`. Gunakan `id` untuk menggabungkan prediksi dan `title` untuk pembagian. Ada 43.498 pertanyaan tanpa jawaban di train dan 5.945 di validation.

- Muat dataset lokal memakai `datasets.load_from_disk("dataset")`. Cocokkan split, kolom, tipe, dan ukuran awal dengan `dataset/manifest.json` serta metadata split. Catat nama sumber, konfigurasi, dan revisi.
- Kerjakan normalisasi, pembagian data, dan pembuatan fitur di kode proyek. Simpan seluruh turunan di luar `dataset/` agar salinan sumber tetap dapat dimuat ulang.
- Tetapkan ID stabil. Gunakan ID bawaan bila tersedia. Sertakan nama split asal dan indeks baris asal dalam tabel pembagian agar setiap contoh dapat ditelusuri.

## 4. Audit dan pembagian data

### Pemeriksaan

1. Cek ID ganda dan pertanyaan atau konteks kosong. Pastikan daftar `text` dan `answer_start` sama panjang, setiap offset berada dalam konteks, dan `context[start:start+len(text)]` persis sama dengan teks jawaban.
2. Gunakan daftar kosong sebagai indikator tanpa jawaban. Hitung contoh dengan lebih dari satu referensi, rasio tanpa jawaban, panjang konteks dan pertanyaan, serta jumlah pertanyaan per judul. Pertahankan semua referensi valid untuk evaluasi.
3. Periksa overlap judul dan konteks antar split. Normalisasi hanya untuk kunci audit agar pembandingan teks tidak mengubah offset karakter asli.

### Split, duplikasi, dan kebocoran

1. Pakai validation resmi sebagai evaluasi akhir. Sisihkan sekitar 10% dari train resmi untuk tuning dengan pengelompokan berdasarkan `title` dan seed tetap. Periksa keseimbangan label dapat dijawab dan tanpa jawaban. Laporkan rasio aktual, jumlah judul, dan jumlah pertanyaan.
2. Tempatkan konteks yang identik dalam satu peran data, termasuk kasus konteks yang muncul pada judul berbeda. Jika ada overlap dengan evaluasi akhir, keluarkan salinan atau grup terkait dari train sumber dengan aturan yang tercatat.
3. Bekukan daftar ID evaluasi serta daftar ID tuning sebelum membuat jendela konteks. Seluruh jendela dari pertanyaan yang sama memakai peran data yang sama.

### Artefak tahap prepare

- Simpan `outputs/data_audit.json` dengan skema, ukuran awal dan akhir, data kosong atau invalid, jumlah duplikasi dan overlap, aturan penyaringan, serta statistik yang diperlukan oleh visualisasi.
- Simpan `outputs/splits/assignments.jsonl` dengan `source_split`, `row_index`, `example_id`, dan `role` untuk setiap baris. Untuk baris yang dikeluarkan, cantumkan `reason`. Simpan seed dan identitas daftar pembagian agar train dan evaluate memuat daftar yang sama.
- Periksa bahwa data yang dipakai pada train, tuning, dan evaluasi akhir memiliki pembagian sesuai aturan di atas. Periksa kelas, label, atau kelompok yang diperlukan masih terwakili setelah penyaringan. Tetapkan keputusan sebelum memeriksa skor evaluasi akhir.

## 5. Preprocessing, baseline, dan pelatihan

### Preprocessing

1. Tokenisasi pasangan pertanyaan dan konteks. Gunakan jendela konteks dengan overlap. Mulai dari batas input 384 token dan overlap 128 token bila cocok dengan tokenizer serta model. Ukur cakupan span dan simpan pengaturan final yang dipakai.
2. Simpan pemetaan posisi token konteks ke offset karakter. Untuk sebuah jendela, pilih jawaban referensi pertama yang seluruhnya tercakup dan valid, atau gunakan posisi khusus tanpa jawaban jika jendela tidak memuat referensi lengkap. Pertahankan label pertanyaan asli saat melakukan evaluasi antarkonteks.
3. Saat decoding, pertimbangkan hanya rentang yang berada pada token konteks, berurutan, dan berada di bawah batas panjang jawaban yang disetel dengan validasi. Gabungkan kandidat per `id` dan potong jawabannya dari teks konteks asli.

### Eksperimen dan pemilihan model

1. Jalankan baseline yang selalu abstain. Latih encoder ringkas dengan head posisi awal dan akhir serta skor null. Gunakan checkpoint dasar yang belum di-fine-tune pada SQuAD jika tersedia dan catat sumber checkpoint, revisi, konfigurasi serta penanganan label null. Bila checkpoint tidak tersedia, gunakan encoder ringan yang dilatih dari awal agar baseline dan model terlatih tetap dapat dibandingkan.
2. Tetapkan aturan penggabungan skor lintas jendela. Contohnya gunakan skor null minimum dari jendela dan skor span sah tertinggi, lalu hitung selisih `skor_null - skor_span`. Simpan skor dan arah pembanding; perlakukan contoh tanpa kandidat span sah sebagai tanpa jawaban.
3. Pada tuning, pilih checkpoint dan ambang abstensi berdasarkan token F1 SQuAD v2 serta periksa hasil per kelompok. Kunci ambang yang membuat model abstain ketika selisih melebihi batas yang dipilih. Simpan konfigurasi panjang konteks, overlap, panjang jawaban, dan ambang.

- Latih baseline dan kandidat pada data train yang ditetapkan. Fit transformasi yang mempelajari statistik, kosakata, bobot, atau parameter di train. Pakai validasi untuk pemilihan kandidat, hyperparameter, ambang, checkpoint, dan aturan decoding. Kunci konfigurasi sebelum tahap evaluasi akhir.
- Catat setiap eksperimen di `outputs/training/experiments.csv`, termasuk nama model, parameter, jumlah contoh, seed, durasi, metrik validasi, dan status. Catat peringatan seperti kegagalan konvergensi atau checkpoint yang berhenti lebih awal. Simpan keputusan dan alasan pemilihan di `outputs/training/selection.json`.
- Simpan baseline yang dapat dijalankan ulang dan model terpilih di `outputs/models/`. Sertakan preprocessing, tokenizer atau kosakata, daftar label, ambang, serta pengaturan decoding jika dipakai. Jika baseline tidak memerlukan bobot, simpan konfigurasi dan aturan yang cukup untuk menjalankannya kembali. Simpan konfigurasi efektif di `outputs/effective_config.json`, termasuk revisi data dan referensi pembagian.
- Jika suatu tahap gagal, simpan catatan penyebab dan konfigurasi. Lanjutkan dengan konfigurasi yang layak atau checkpoint lengkap. Gunakan satu pasangan model dan pembagian yang jelas ketika menghasilkan prediksi, metrik, dan grafik akhir.

## 6. Evaluasi akhir dan pemeriksaan kesalahan

1. Hitung Exact Match dan token F1 bergaya SQuAD v2 dengan normalisasi evaluator yang dicatat dan kecocokan tertinggi terhadap seluruh referensi. Hitung juga EM serta token F1 untuk kelompok dapat dijawab dan tanpa jawaban. Skor evaluasi akhir memakai ambang yang dipilih pada tuning.
2. Laporkan precision dan recall deteksi tanpa jawaban, jumlah false abstentions, serta jumlah jawaban yang dikeluarkan pada pertanyaan tanpa jawaban. Cek selisih baseline untuk kedua kelompok karena baseline abstain dapat memperoleh skor dari contoh tanpa jawaban.
3. Simpan jawaban final, status abstain, kandidat span dan offset bila ada, selisih skor, serta seluruh referensi per ID. Tinjau span parsial, pemilihan jawaban pada konteks yang tidak mendukung pertanyaan, dan kasus konteks panjang atau jawaban dekat batas jendela.

- Jalankan baseline dan model terpilih pada ID evaluasi akhir yang sama setelah keputusan dikunci. Beri nama split yang benar pada semua tabel dan grafik. Laporkan jumlah contoh yang mendasari setiap metrik atau kelompok.
- Simpan angka akhir di `outputs/metrics/final.json`. Simpan satu baris per contoh per model di `outputs/predictions/evaluation.jsonl`, dengan ID, model, split, target, keluaran, dan skor yang diperlukan untuk menghitung ulang metrik. Catat aturan pembulatan, satuan, dan kelompok tanpa dukungan.
- Pilih contoh pemeriksaan dengan aturan yang dicatat. Sertakan contoh berhasil dan gagal sejauh tersedia, kaitkan temuan dengan hipotesis yang dapat diperiksa, dan bedakan pengamatan kualitatif dari hasil metrik agregat.

## 7. Inferensi dari model tersimpan

- Masukan minimal adalah `{"question":"Where is the library?","context":"The library is on King Street."}`. Kembalikan `answer`, `no_answer`, dan `start` serta `end` eksklusif. Saat abstain, gunakan jawaban kosong dan offset `null`.
- Jalankan contoh yang memiliki jawaban, tanpa jawaban, konteks yang menghasilkan beberapa jendela, dan input kosong. Untuk setiap jawaban yang dikeluarkan, cek bahwa `context[start:end]` persis sama dengan `answer`.

- Buat `examples/inference.jsonl` dengan contoh buatan baru yang sesuai skema. Jalankan `predict` dalam proses baru dan periksa format serta jumlah keluaran sesuai input valid.
- Berikan pesan yang mencantumkan nomor baris dan penyebab jika input kosong atau skemanya salah. Gunakan artefak tersimpan untuk menjalankan preprocessing, pemetaan label, ambang, dan decoding yang sama dengan evaluasi.

## 8. Visualisasi PNG wajib

| Berkas | Isi |
|---|---|
| `01_answerability_by_split.png` | Jumlah dan proporsi pertanyaan dengan dan tanpa jawaban. |
| `02_context_lengths.png` | Distribusi panjang konteks serta jumlah jendela yang dihasilkan. |
| `03_validation_abstention_threshold.png` | Exact Match dan token F1 pada berbagai ambang tuning, dengan ambang terpilih. |
| `04_final_qa_metrics.png` | EM dan token F1 baseline dan model untuk seluruh pertanyaan serta kedua kelompok. |

Hasilkan gambar dengan `python run.py visualize` dari audit, prediksi, dan metrik yang tersimpan. Simpan setiap gambar sebagai PNG di `outputs/figures/`. Beri judul, satuan, label sumbu, legenda, dan nama split sesuai kebutuhan. Pastikan gambar dapat dibuka, angka cocok dengan artefak sumber, dan panel, label, serta legenda terbaca utuh pada ukuran ekspor. Masukkan gambar yang paling informatif ke laporan dan tautkan PNG lainnya memakai path relatif.

## 9. Aplikasi Streamlit wajib

1. Buat aplikasi Streamlit sebagai bagian wajib dari proyek agar pengguna dapat mencoba inferensi dengan input sendiri dan melihat hasilnya secara interaktif.
2. Pakai model, preprocessing, dan ambang atau decoding yang disimpan oleh pipeline. Sediakan validasi input, pesan kesalahan yang terbaca, dan hasil yang sesuai kontrak inferensi. Gunakan `.streamlit/config.toml` dengan tema berikut.

   ```toml
   [theme]
   base = "dark"
   ```

3. Jalankan aplikasi dengan perintah yang didokumentasikan, misalnya `python -m streamlit run app.py`. Buka setiap halaman di browser pada ukuran desktop, coba input valid dan invalid, serta periksa navigasi dan tampilan tema gelap.
4. Inventarisasi semua halaman yang dapat diakses. Pada setiap halaman, tampilkan hasil representatif, tunggu grafik dan konten dinamis selesai dirender, buka bagian yang diperlukan, lalu gulir untuk memuat konten yang muncul saat digulir. Atur teks, tabel, dan grafik agar semua konten penting dapat terlihat tanpa gulir horizontal atau panel internal yang menyembunyikan hasil.
5. Ambil satu screenshot PNG *full-page* untuk setiap halaman, dari bagian teratas sampai terbawah. Simpan sebagai `outputs/screenshots/<nama-halaman>.png`. Buka kembali setiap gambar dan cek bagian atas, tengah, dan bawah untuk memastikan konten lengkap, terbaca, serta bebas dari bagian terpotong, tumpang tindih, atau pemuatan yang belum selesai. Ulangi tangkapan jika ada masalah. Tautkan seluruh screenshot dan sebutkan cara menjalankan aplikasi di laporan.

## 10. Isi final_report.md

Buat `final_report.md` di root proyek setelah menjalankan eksperimen. Sertakan bagian berikut.

1. **Ringkasan hasil** — tujuan, model terpilih, metrik utama aktual, dan temuan terpenting.
2. **Data dan pembagian** — sumber, revisi, skema, tabel ukuran sebelum dan sesudah penyaringan, strategi split, dan hasil audit risiko kebocoran.
3. **Metode** — preprocessing, baseline, kandidat, pengaturan pelatihan, perangkat, seed, prosedur pemilihan, dan alasan keputusan.
4. **Hasil evaluasi** — tabel baseline dan model terpilih, ukuran setiap split, metrik utama dan pendukung, serta selisih performa. Pisahkan hasil validasi dari hasil evaluasi akhir. Jika evaluasi tidak dapat menghitung metrik tertentu, jelaskan sebabnya.
5. **Visualisasi dan pemeriksaan kesalahan** — gambar PNG, interpretasi yang terhubung dengan grafik, contoh prediksi dan referensi, serta pola kesalahan dan keterbatasan.
6. **Reproduksi dan penggunaan** — perintah lengkap yang benar-benar dipakai, contoh inferensi, tautan artefak utama. Sertakan perintah menjalankan aplikasi Streamlit dan tautan ke seluruh screenshot.

## 11. Pemeriksaan sebelum selesai

- [ ] `prepare`, `train`, `evaluate`, `visualize`, dan `predict` telah dijalankan dari root proyek dengan konfigurasi yang dicatat.
- [ ] Pembagian data, ukuran aktual, dan semua penyaringan dapat ditelusuri melalui artefak. Evaluasi membandingkan model pada ID yang sama dengan keputusan yang dikunci dari validasi.
- [ ] Baseline dan model terpilih menghasilkan prediksi evaluasi. Metrik dapat dihitung ulang dari prediksi dan konfigurasi evaluator.
- [ ] Model yang dimuat ulang dapat memproses contoh baru dalam proses terpisah. Pemeriksaan spesifik proyek di bagian inferensi telah dijalankan.
- [ ] Semua visualisasi wajib berupa PNG yang sudah dibuka dan diperiksa. `final_report.md` memuat angka aktual dan tautan lokalnya dapat dibuka.
- [ ] Aplikasi Streamlit tersedia, dapat dijalankan, dan memakai tema gelap, semua halaman telah diuji, dan setiap halaman memiliki screenshot PNG *full-page* yang utuh.
