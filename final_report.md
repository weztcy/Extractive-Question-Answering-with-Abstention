# Laporan Akhir: Extractive Question Answering with Abstention (SQuAD v2)

## 1. Ringkasan Hasil

Proyek ini membangun pipeline lengkap untuk **Extractive Question Answering with Abstention** pada dataset lokal **SQuAD v2** (`rajpurkar/squad_v2`) berbahasa Inggris. Sistem mengekstrak potongan teks jawaban (*exact character span*) bila konteks mendukung pertanyaan, atau mengeluarkan status tanpa jawaban (`no_answer: true`, jawaban kosong `""`, offset `null`) bila konteks tidak mendukung jawaban.

- **Model terpilih:** `electra_small` berbasis checkpoint dasar [`google/electra-small-discriminator`](https://huggingface.co/google/electra-small-discriminator) (revisi `fa8239aadc095e9164941d05878b98afe9b953c3`, 13.483.522 parameter, belum di-fine-tune pada SQuAD).
- **Ambang abstensi terkunci (dari split `tuning`):** `0.545899` pada selisih skor `min_null_score - best_span_score` (abstain jika `score_diff > 0.545899` atau tidak ada kandidat span sah).
- **Metrik utama pada evaluasi akhir (`eval`, n = 11.873):**
  - **Overall Exact Match (EM):** **69,95%** (`electra_small`) vs **50,10%** (baseline `always_abstain`) — selisih **+19,85 pp**.
  - **Overall Token F1:** **73,14%** (`electra_small`) vs **50,10%** (baseline `always_abstain`) — selisih **+23,04 pp**.
  - **Kelompok Dapat Dijawab (n = 5.928):** EM **69,80%** dan Token F1 **76,20%** (baseline: 0,05%).
  - **Kelompok Tanpa Jawaban (n = 5.945):** EM/F1 **70,09%** (baseline: 100,00% karena selalu abstain).
  - **Deteksi Tanpa Jawaban:** Precision **83,49%**, Recall **70,09%**, F1 **76,21%** (`824` *false abstentions*, `1.778` *false answers* pada pertanyaan tanpa jawaban).
- **Temuan terpenting:** Pada split `tuning` (n = 13.200), encoder ringan `electra_small` (3 epoch, Token F1 **71,80%**) mengungguli `distilbert_base` (2 epoch, Token F1 **65,32%**) sebesar **+6,48 poin F1** sekaligus melatih lebih cepat (~31,0 menit vs ~52,2 menit pada GPU RTX 3060 Laptop 6 GB). Kalibrasi ambang pada `tuning` memungkinkan keseimbangan presisi abstensi dan ekstraksi jawaban tanpa menyentuh split `eval` sebelum keputusan dikunci.

---

## 2. Data dan Pembagian

### Sumber, Revisi, dan Skema

Data dimuat secara lokal dari [dataset/](dataset) menggunakan `datasets.load_from_disk("dataset")` tanpa memodifikasi direktori sumber, dan dicocokkan terhadap [dataset/manifest.json](dataset/manifest.json) serta metadata split (`dataset/train/dataset_info.json`, `dataset/validation/dataset_info.json`):

- **Repositori sumber:** `rajpurkar/squad_v2` (konfigurasi `squad_v2`, `manifest.spec.config: null`)
- **Revisi:** `3ffb306f725f7d2ce8394bc1873b24868140c412`
- **Waktu unduh lokal:** `2026-12-04T01:59:00.892546+00:00`
- **Kolom dan tipe:** `id` (`string`), `title` (`string`), `context` (`string`), `question` (`string`), `answers` (`text: List[string]`, `answer_start: List[int32]`).

### Audit Integritas dan Ukuran Sebelum/Sesudah Penyaringan

Audit penuh tersimpan di [outputs/data_audit.json](outputs/data_audit.json) dan daftar penugasan setiap baris di [outputs/splits/assignments.jsonl](outputs/splits/assignments.jsonl).

| Tahap / Peran | Total Pertanyaan | Dapat Dijawab | Tanpa Jawaban | Rasio Tanpa Jawaban | Judul Unik | Konteks Unik | Multi-Referensi |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Raw `train`** | 130.319 | 86.821 | 43.498 | 33,38% | 442 | 19.029 | 0 |
| **Raw `validation`** | 11.873 | 5.928 | 5.945 | 50,07% | 35 | 1.204 | 5.927 |
| **Frozen `train`** (~90% dari train) | 117.119 | 78.005 | 39.114 | 33,40% | 396 | 17.051 | 0 |
| **Frozen `tuning`** (~10% dari train) | 13.200 | 8.816 | 4.384 | 33,21% | 46 | 1.978 | 0 |
| **Frozen `eval`** (official `validation`) | 11.873 | 5.928 | 5.945 | 50,07% | 35 | 1.204 | 5.927 |

Pemeriksaan kualitas baris menunjukkan **0** ID duplikat (dalam split maupun lintas split), **0** pertanyaan/konteks kosong, **0** ketidaksesuaian panjang `text` vs `answer_start`, dan **0** offset di luar batas atau tidak cocok dengan `context[start:start+len(text)]`. Panjang konteks pada `eval` memiliki median **716 karakter** (rata-rata 810,97; p95 1.436,4; maksimum 4.063 karakter), sedangkan pada `train` median **693 karakter** (maksimum 3.706 karakter) dan `tuning` median **680 karakter** (maksimum 2.702 karakter).

### Strategi Split dan Audit Risiko Kebocoran

1. **Evaluasi akhir beku:** Split `validation` resmi (11.873 baris) ditetapkan langsung sebagai peran `eval`.
2. **Audit overlap lintas split:** Menggunakan kunci normalisasi khusus audit (*lowercase* + kolaps spasi tanpa mengubah teks atau offset asli), ditemukan **0** overlap `title` dan **0** overlap konteks ternormalisasi antara `train` dan `validation` resmi, serta **0** konteks yang muncul di lebih dari satu `title`.
3. **Pembagian terkelompok (`train` vs `tuning`):** Baris `train` yang memenuhi syarat digabungkan memakai *Union-Find* berdasarkan kesamaan `title` maupun kesamaan konteks ternormalisasi (menghasilkan 442 komponen terhubung), lalu disisihkan ~10% (`13.200` baris / `10,13%`) ke `tuning` secara deterministik (`seed = 42`) dengan stratifikasi rasio tanpa jawaban antar kelompok sehingga keseimbangan label terjaga (`33,40%` di `train` vs `33,21%` di `tuning`).
4. **Verifikasi pasca-split:** Pemeriksaan otomatis memastikan `train_tuning_context_overlap = 0`, `train_eval_context_overlap = 0`, `tuning_eval_context_overlap = 0`, `train_tuning_title_overlap = 0`, `train_eval_title_overlap = 0`, dan `tuning_eval_title_overlap = 0`. Daftar ID dibekukan sebelum pembuatan jendela konteks.

---

## 3. Metode

### Lingkungan dan Perangkat Komputasi

- **Python & venv:** Python `3.15.2` di lingkungan virtual `.venv`
- **Pustaka utama:** `torch==2.14.1+cu130`, `transformers==5.26.0`, `datasets==5.2.0`, `accelerate==1.16.0`, `matplotlib==3.11.2`, `streamlit==1.68.0` (lihat [requirements.txt](requirements.txt))
- **Perangkat:** GPU **NVIDIA GeForce RTX 3060 Laptop GPU** (VRAM 6,0 GB, CUDA 13.0) pada Windows 11 AMD64, RAM sistem ~15,86 GiB (`17.024.741.376` bytes), dengan variabel `HF_DEACTIVATE_ASYNC_LOAD=1` di kode startup untuk menghindari bug *multithreaded safetensors slicing* pada `transformers 5.26.0` di Windows.
- **Seed:** `42` (disimpan di [outputs/effective_config.json](outputs/effective_config.json)).

### Preprocessing dan Jendela Konteks

- **Tokenisasi:** Pasangan `(question, context)` ditokenisasi dengan jendela geser (`max_length = 384`, `doc_stride = 128`, `truncation="only_second"`).
- **Cakupan span & ekspansi jendela:**
  - `train`: 117.119 pertanyaan menghasilkan **118.409 jendela** (rata-rata 1,011 jendela/pertanyaan; 1.235 pertanyaan multi-jendela; **100,0%** / 78.005 dari 78.005 pertanyaan berjawaban memiliki span referensi pertama yang tercakup penuh minimal di satu jendela).
  - `tuning`: 13.200 pertanyaan menghasilkan **13.345 jendela** (138 pertanyaan multi-jendela).
  - `eval`: 11.873 pertanyaan menghasilkan **12.134 jendela** (210 pertanyaan multi-jendela).
- **Pelabelan null saat latih:** Jendela dari pertanyaan tanpa jawaban atau jendela yang tidak memuat span jawaban lengkap dipetakan ke indeks token khusus posisi `0` (`cls_index`, yaitu `[CLS]`).
- **Decoding:** Hanya token konteks (`sequence_ids == 1`) dengan `start_idx <= end_idx` dan panjang span token `<= 30` (`max_answer_length = 30`, `n_best_size = 20`) yang dipertimbangkan. Potongan jawaban selalu diambil dari string `context` asli memakai `offset_mapping`.

### Baseline, Kandidat, dan Pemilihan Model

1. **Baseline (`always_abstain`):** Selalu mengeluarkan `answer = ""`, `no_answer = true`, `start = null`, `end = null` ([outputs/models/always_abstain/model_config.json](outputs/models/always_abstain/model_config.json)).
2. **Kandidat 1 (`electra_small`):** `google/electra-small-discriminator` (13.483.522 param), dilatih 3 epoch, `batch_size = 32`, `lr = 1.5e-4`, `weight_decay = 0.01`, `warmup_ratio = 0.1`, FP16 AMP, AdamW dengan *linear warmup & decay*.
3. **Kandidat 2 (`distilbert_base`):** `distilbert/distilbert-base-uncased` (66.364.418 param), dilatih 2 epoch, `batch_size = 32`, `lr = 3e-5`, `weight_decay = 0.01`, `warmup_ratio = 0.1`, FP16 AMP.
4. **Agregasi lintas jendela dan kalibrasi ambang:** Untuk setiap `example_id`, dihitung `min_null_score = min_w (start_logit_w[cls] + end_logit_w[cls])`, `best_span_score = max_w (start_logit_w[i] + end_logit_w[j])`, dan `score_diff = min_null_score - best_span_score`. Pada akhir setiap epoch di split `tuning`, seluruh titik potong `score_diff` disapu secara eksak untuk memilih ambang yang memaksimalkan SQuAD v2 Token F1. Model abstain bila tidak ada kandidat span sah atau `score_diff > threshold`.
5. **Keputusan pemilihan:** `electra_small` (Epoch 3, `threshold = 0.545899`) meraih Tuning Token F1 **71,80%** dibandingkan `distilbert_base` (**65,32%**) dan `always_abstain` (**33,21%**), sehingga `electra_small` dikunci ke [outputs/models/selected/](outputs/models/selected) sebelum menjalankan evaluasi akhir.

---

## 4. Hasil Evaluasi

Evaluasi menggunakan normalisasi resmi SQuAD v2 (*lowercase*, hapus tanda baca ASCII, hapus artikel `a`/`an`/`the`, kolaps spasi), mengambil skor maksimum terhadap seluruh referensi valid pada pertanyaan berjawaban, serta memberi skor 1,0 untuk string kosong pada pertanyaan tanpa jawaban.

### A. Hasil Split Validasi/Tuning (n = 13.200: 8.816 Berjawaban, 4.384 Tanpa Jawaban)

Catatan eksperimen lengkap tersedia di [outputs/training/experiments.csv](outputs/training/experiments.csv) dan keputusan pemilihan di [outputs/training/selection.json](outputs/training/selection.json).

| Model | Epoch | Ambang | Overall EM (%) | Overall F1 (%) | Has-Ans F1 (%) | No-Ans F1 (%) | Durasi (detik) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `always_abstain` (baseline) | 0 | — | 33,21 | 33,21 | 0,00 | 100,00 | 0,10 |
| `distilbert_base` | 2 | -0,2197 | 58,21 | 65,32 | 63,98 | 68,00 | 3.129,54 |
| **`electra_small` (terpilih)** | **3** | **0,5459** | **64,15** | **71,80** | **69,99** | **75,43** | **1.859,56** |

### B. Hasil Evaluasi Akhir (`eval`, n = 11.873: 5.928 Berjawaban, 5.945 Tanpa Jawaban)

Metrik final tersimpan di [outputs/metrics/final.json](outputs/metrics/final.json) dan prediksi baris demi baris di [outputs/predictions/evaluation.jsonl](outputs/predictions/evaluation.jsonl).

| Model | Overall EM (%) | Overall F1 (%) | Has-Ans EM (%) | Has-Ans F1 (%) | No-Ans EM/F1 (%) | Abstain Prec (%) | Abstain Rec (%) | False Abstentions | False Answers (Unans) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `always_abstain` (baseline) | 50,10 | 50,10 | 0,05 | 0,05 | 100,00 | 50,07 | 100,00 | 5.928 | 0 |
| **`electra_small` (terpilih)** | **69,95** | **73,14** | **69,80** | **76,20** | **70,09** | **83,49** | **70,09** | **824** | **1.778** |
| **Selisih (`electra_small` - baseline)** | **+19,85 pp** | **+23,04 pp** | **+69,75 pp** | **+76,15 pp** | **-29,91 pp** | **+33,42 pp** | **-29,91 pp** | **-5.104** | **+1.778** |

**Penjelasan selisih kelompok:**
- Pada kelompok **tanpa jawaban**, baseline `always_abstain` otomatis mencapai **100,00%** karena tidak pernah mengeluarkan jawaban, sedangkan `electra_small` mencapai **70,09%** (mengenali 4.167 dari 5.945 pertanyaan tanpa jawaban). Namun baseline gagal total menjawab pertanyaan yang memang memiliki jawaban (Has-Ans F1 **0,05%**).
- Catatan khusus pada `always_abstain` di kelompok berjawaban (`0,05%`, yaitu **3 dari 5.928** contoh: ID `5725bad5271a42140099d0c1`, `5730b7ce069b5314008322c4`, dan `57340d124776f419006617bf`): pada ketiga baris SQuAD v2 validation ini, salah satu anotator referensi menulis string `"."` yang setelah normalisasi tanda baca SQuAD v2 menjadi `""`, sehingga prediksi kosong cocok dengan salah satu referensi.
- Dibandingkan saat `tuning`, `electra_small` memiliki Has-Ans F1 lebih tinggi di `eval` (**76,20%** vs 69,99%) antara lain karena `eval` menyediakan beberapa referensi jawaban per pertanyaan (5.927 dari 5.928 baris berjawaban memiliki >1 referensi), sedangkan `tuning` hanya memiliki 1 referensi per baris. Sebaliknya, No-Ans F1 di `eval` sedikit lebih rendah (**70,09%** vs 75,43%) dan proporsi pertanyaan tanpa jawaban lebih besar (`50,07%` vs `33,21%`).

---

## 5. Visualisasi dan Pemeriksaan Kesalahan

### Grafik Wajib (`outputs/figures/`)

![Distribusi Answerability per Split](outputs/figures/01_answerability_by_split.png)

![Distribusi Panjang Konteks dan Jendela](outputs/figures/02_context_lengths.png)

![Kalibrasi Ambang Abstensi di Tuning](outputs/figures/03_validation_abstention_threshold.png)

![Perbandingan Metrik QA Final](outputs/figures/04_final_qa_metrics.png)

**Interpretasi grafik:**
1. [01_answerability_by_split.png](outputs/figures/01_answerability_by_split.png) menunjukkan konsistensi rasio label hasil split terkelompok (`train` 33,4% tanpa jawaban; `tuning` 33,2%), sementara `eval` memiliki proporsi seimbang 50,1% tanpa jawaban.
2. [02_context_lengths.png](outputs/figures/02_context_lengths.png) memperlihatkan mayoritas konteks berada pada 300–1.199 karakter (~87–90% di tiap split), sehingga dengan `max_length = 384` dan `doc_stride = 128`, ~98,2% contoh `eval` (`11.663` dari `11.873`) cukup diproses dalam 1 jendela dan `210` contoh (`1,8%`) dipecah menjadi 2–3 jendela.
3. [03_validation_abstention_threshold.png](outputs/figures/03_validation_abstention_threshold.png) menunjukkan pertukaran langsung antara *Answerable F1* (kurva hijau putus-putus, naik seiring ambang melonggar) dan *Unanswerable EM/F1* (kurva merah muda putus-putus, turun seiring ambang melonggar). Titik puncak F1 keseluruhan pada `tuning` (`71,80%`) tercapai pada `threshold = 0,5459`.
4. [04_final_qa_metrics.png](outputs/figures/04_final_qa_metrics.png) merangkum lonjakan kinerja `electra_small` secara keseluruhan (+23,04 pp F1) dan pada pertanyaan berjawaban (+76,15 pp F1) dibandingkan baseline.

### Pemeriksaan Kesalahan Terstruktur

Hasil inspeksi disimpan di [outputs/metrics/error_analysis.json](outputs/metrics/error_analysis.json). Ringkasan jumlah kasus pada `eval`:
- **Exact match berjawaban:** `4.137` kasus
- **Exact match tanpa jawaban (abstain tepat):** `4.167` kasus
- **Span parsial (`0 < F1 < 1.0`):** `633` kasus
- **Jawaban salah pada pertanyaan tanpa jawaban (*false answers*):** `1.778` kasus
- **Abstensi salah pada pertanyaan berjawaban (*false abstentions*):** `824` kasus
- **Konteks panjang multi-jendela (>1 jendela):** `210` kasus dengan **EM 71,43%** dan **Token F1 75,70%** (tetap kompetitif bahkan melampaui rata-rata keseluruhan `69,95%` / `73,14%`).

| Pola | ID Contoh | Pertanyaan | Referensi | Prediksi Model (`score_diff`) | Pengamatan & Hipotesis |
|---|---|---|---|---|---|
| **Berhasil (multi-jendela, 3 win)** | `5726c3da708984140094d0db` | *What did the Court of Justice reason were controlled in all member states in Josemans v Burgemeester van Maastricht?* | `narcotic drugs` | `narcotic drugs` (`-4,402`) | Model mampu menemukan span di offset `2318..2332` pada jendela lanjut melalui agregasi `best_span_score` lintas jendela. |
| **Berhasil (abstain tepat)** | `5a6ce4fa4eec6b001a80a689` | *What is never involved in a review of prescribed medications?* | `<unanswerable>` | `<abstained>` (`+25,941`) | Negasi kontradiktif (`never involved`) terdeteksi kuat pada skor null sehingga `score_diff` jauh di atas `0,5459`. |
| **Span parsial (F1 = 0,977)** | `57264586f1498d1400e8dac9` | *Was the Use of the DATANET 1 name correct* | `use of the name was incorrect...` | `this use of the name was incorrect...` (`-8,417`) | Jawaban secara semantik tepat, hanya berbeda batas pronomina awal (`this`) dan tanda titik akhir. |
| **Span parsial (F1 = 0,973)** | `57299c2c6aef051400155024` | *Under what condition is an element irreducible?* | `it is not a unit and cannot be written...` | `if it is not a unit and cannot be written...` (`-9,318`) | Konjungsi awal (`if`) ikut terekstrak, menyebabkan penalti kecil pada EM meski F1 sangat tinggi. |
| **False answer (unanswerable)** | `5ad508665b96ef001a10aa6b` | *How old was Chopin when he moved to Wola with his family?* | `<unanswerable>` | `seven months old` (`-21,611`) | Konteks menyebut Chopin pindah ke *Warsaw* pada usia 7 bulan (lahir di *Żelazowa Wola*); jebakan substitusi entitas lokasi menipu encoder ringan (`13,5M` param). |
| **False answer (unanswerable)** | `5a7b37ce21c2de001afe9ddd` | *What is the average precipitation rate in July?* | `<unanswerable>` | `83.0 °F (28.3 °C)` (`-18,875`) | Pertanyaan menanyakan *precipitation rate*, namun model tertarik pada angka statistik bulan Juli berupa suhu (`°F/°C`). |
| **False abstention (answerable)** | `5737a0acc3c5551400e51f48` | *What didn't Newton's mechanics affext?* | `three-dimensional objects` | `<abstained>` (`+16,505`) | Typo `affext` dan bentuk negasi `didn't` menyerupai pola pertanyaan unanswerable di SQuAD v2 sehingga memicu *over-abstention*. |
| **False abstention (answerable)** | `57287ddf3acd2414000dfa42` | *Who had no real military power during the Yuan?* | `the Ministry of War` | `<abstained>` (`+14,501`) | Kata negasi `no real` pada pertanyaan berjawaban memicu skor null tinggi karena sering berasosiasi dengan pertanyaan negatif tak terjawab. |

**Keterbatasan yang teramati:**
1. Encoder `electra_small` (13,5M parameter) rentan terhadap pertanyaan SQuAD v2 yang memakai *plausible entity/unit distractor* (misalnya suhu ketika ditanya curah hujan, atau entitas lokasi yang mirip).
2. Pertanyaan berjawaban yang mengandung kata negasi (`didn't`, `no real`) atau salah ketik lebih berisiko mengalami *false abstention* karena model mengasosiasikan penanda negasi dengan kelas tanpa jawaban.
3. Penyesuaian ambang tunggal (`0,5459`) dari `tuning` (rasio tanpa jawaban 33,2%) ke `eval` (rasio tanpa jawaban 50,1%) membuat rasio abstensi relatif konservatif (Recall no-answer 70,09%, Precision 83,49%).

---

## 6. Reproduksi dan Penggunaan

### Penyiapan Lingkungan Virtual dan Dependensi

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Perintah Pipeline Penuh yang Dijalankan (`seed = 42`)

```powershell
.\.venv\Scripts\python.exe run.py --help
.\.venv\Scripts\python.exe run.py prepare --seed 42
.\.venv\Scripts\python.exe run.py train --seed 42
.\.venv\Scripts\python.exe run.py evaluate
.\.venv\Scripts\python.exe run.py visualize
.\.venv\Scripts\python.exe run.py predict --input examples/inference.jsonl --output outputs/predictions/examples.jsonl
```

### Cara Menjalankan dan Mengonfigurasi *Smoke Run*

Untuk verifikasi cepat sebelum pelatihan penuh, opsi `--smoke` memilih subset deterministik di dalam masing-masing split (`240` train, `80` tuning, `80` eval) dengan aturan pengelompokan tetap terjaga, dan menyimpannya ke direktori terpisah `--output-dir outputs/smoke` (atau kustomisasi ukuran melalui `--max-train-rows`, `--max-tuning-rows`, `--max-eval-rows` pada subperintah `prepare`):

```powershell
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke prepare --seed 42 --smoke
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke train --seed 42 --smoke
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke evaluate
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke visualize
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke predict --input examples/inference.jsonl --output outputs/smoke/predictions/examples.jsonl
```

*Cakupan hasil smoke run (`outputs/smoke`):* seluruh tahap (`prepare`, `train`, `evaluate`, `visualize`, `predict`) berhasil dijalankan pada 240/80/80 contoh (1 epoch `electra_small_smoke`), hanya untuk memverifikasi integritas kode dan bukan sebagai ukuran performa model penuh.

### Contoh Inferensi (`examples/inference.jsonl` -> `outputs/predictions/examples.jsonl`)

Lima contoh buatan pada [examples/inference.jsonl](examples/inference.jsonl) telah dijalankan ulang dari model tersimpan [outputs/models/selected/](outputs/models/selected) dan menghasilkan [outputs/predictions/examples.jsonl](outputs/predictions/examples.jsonl), dengan verifikasi otomatis `context[start:end] == answer` untuk setiap jawaban non-abstain:

| ID | Jenis Uji | Pertanyaan | `answer` | `no_answer` | `[start, end)` | `num_windows` | `score_diff` |
|---|---|---|---|---|---|---:|---:|
| `ex-answerable-1` | Dapat dijawab (minimal) | *Where is the library?* | `King Street` | `false` | `[18, 29)` | 1 | -13,041 |
| `ex-answerable-2` | Dapat dijawab | *Which telescope discovered the exoplanet in 2021?* | `the Horizon Space Telescope` | `false` | `[109, 136)` | 1 | -7,398 |
| `ex-unanswerable-1` | Tanpa jawaban | *What color is the library roof?* | `""` | `true` | `null` | 1 | +17,846 |
| `ex-unanswerable-2` | Tanpa jawaban | *Who funded the Horizon Space Telescope mission?* | `""` | `true` | `null` | 1 | +10,326 |
| `ex-multiwindow-1` | Konteks panjang multi-jendela | *What was the final output wattage of the prototype turbine?* | `6.8 megawatts` | `false` | `[2909, 2922)` | **2** | -5,887 |

Pengujian validasi input `predict` juga terverifikasi menghasilkan exit code `1` dengan pesan eksplisit nomor baris dan penyebabnya (mis. `Input file '...' is empty.` dan `Line 1: Missing required field(s): context.`).

### Aplikasi Streamlit Tema Gelap & Screenshot *Full-Page*

Konfigurasi tema gelap didefinisikan di [.streamlit/config.toml](.streamlit/config.toml) (`base = "dark"`), dengan aplikasi utama di [app.py](app.py). Jalankan dari root proyek:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Ketiga halaman yang dapat diakses telah diuji di browser Chromium desktop (`1440px`), diperiksa nol *horizontal overflow*, diuji input valid maupun input kosong tidak valid, serta diambil screenshot *full-page* dari atas hingga bawah:

1. **Inference Playground:** [outputs/screenshots/inference-playground.png](outputs/screenshots/inference-playground.png)
2. **Evaluation & Thresholds:** [outputs/screenshots/evaluation-thresholds.png](outputs/screenshots/evaluation-thresholds.png)
3. **Data Audit & Errors:** [outputs/screenshots/data-audit-errors.png](outputs/screenshots/data-audit-errors.png)

### Tautan Artefak Utama

- Konfigurasi efektif: [outputs/effective_config.json](outputs/effective_config.json)
- Audit data & daftar split: [outputs/data_audit.json](outputs/data_audit.json), [outputs/splits/assignments.jsonl](outputs/splits/assignments.jsonl), [outputs/splits/split_meta.json](outputs/splits/split_meta.json)
- Pelatihan & seleksi: [outputs/training/experiments.csv](outputs/training/experiments.csv), [outputs/training/selection.json](outputs/training/selection.json), [outputs/training/window_stats.json](outputs/training/window_stats.json)
- Model tersimpan: [outputs/models/always_abstain/model_config.json](outputs/models/always_abstain/model_config.json), [outputs/models/selected/qa_config.json](outputs/models/selected/qa_config.json)
- Evaluasi & kesalahan: [outputs/metrics/final.json](outputs/metrics/final.json), [outputs/metrics/error_analysis.json](outputs/metrics/error_analysis.json), [outputs/predictions/evaluation.jsonl](outputs/predictions/evaluation.jsonl)
- Inferensi contoh: [examples/inference.jsonl](examples/inference.jsonl), [outputs/predictions/examples.jsonl](outputs/predictions/examples.jsonl)
- Visualisasi PNG: [01_answerability_by_split.png](outputs/figures/01_answerability_by_split.png), [02_context_lengths.png](outputs/figures/02_context_lengths.png), [03_validation_abstention_threshold.png](outputs/figures/03_validation_abstention_threshold.png), [04_final_qa_metrics.png](outputs/figures/04_final_qa_metrics.png)
