# CekSehat

CekSehat adalah aplikasi web berbasis Flask untuk **skrining awal kesehatan**. Pengguna menuliskan keluhan dalam Bahasa Indonesia melalui chatbot. Sistem mengekstrak gejala dengan NLP, mengajukan pertanyaan lanjutan, lalu mengurutkan kemungkinan kondisi menggunakan model Machine Learning.

> **Penting:** CekSehat bukan alat diagnosis, bukan pengganti tenaga medis, dan belum divalidasi secara klinis. Hasilnya hanya informasi skrining awal. Jangan menunda pertolongan medis untuk keluhan berat atau tanda bahaya.

## Fitur

- Input keluhan bebas melalui chatbot.
- Ekstraksi gejala Bahasa Indonesia, termasuk variasi kata, negasi, dan jawaban tidak pasti.
- Pertanyaan lanjutan adaptif berdasarkan informasi yang belum diketahui.
- Pemeriksaan tanda bahaya sebelum dan selama skrining.
- Pemeringkatan 20 kondisi kesehatan dengan model Naive Bayes tiga-nilai.
- Validasi kecukupan informasi; hasil dapat ditahan jika bukti belum memadai.
- Akun opsional, profil pengguna, dan riwayat percakapan tersimpan di SQLite.

## Teknologi

| Bagian | Teknologi |
|---|---|
| Backend | Python 3.11, Flask |
| NLP | Pemrosesan teks dan pemetaan gejala berbasis aturan |
| Machine Learning | scikit-learn, EvidenceNB (Naive Bayes tiga-nilai) |
| Pengolahan data | Pandas, NumPy |
| Model | joblib |
| Frontend | HTML, CSS, JavaScript |
| Penyimpanan akun/riwayat | SQLite |

## Menjalankan aplikasi

### Windows PowerShell

Dari folder utama proyek:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python run.py
```

### Linux / macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python run.py
```

Buka **http://127.0.0.1:5000** di browser.

## Konfigurasi opsional

Atur environment variable sebelum menjalankan aplikasi.

| Variabel | Fungsi |
|---|---|
| `CEKSEHAT_SECRET_KEY` | Secret key Flask yang tetap. Gunakan nilai acak dan rahasiakan saat deployment. |
| `CEKSEHAT_HTTPS=1` | Mengaktifkan cookie `Secure`; gunakan saat aplikasi berjalan melalui HTTPS. |
| `CEKSEHAT_DEBUG=1` | Mengaktifkan debug untuk pengembangan lokal saja. |
| `CEKSEHAT_DATABASE` | Lokasi file database SQLite khusus. |
| `CEKSEHAT_INSTANCE` | Folder instance untuk database dan file lokal jika `CEKSEHAT_DATABASE` tidak diatur. |
| `CEKSEHAT_LLM_PROVIDER` | Opsional: `openai`, `openai_compatible`, atau `gemini`. |
| `CEKSEHAT_LLM_MODEL` | Nama model LLM yang digunakan untuk ekstraksi gejala. |
| `CEKSEHAT_LLM_API_KEY` | API key penyedia LLM. Jangan masukkan ke Git. |
| `CEKSEHAT_LLM_BASE_URL` | Base URL opsional untuk endpoint yang kompatibel. |
| `CEKSEHAT_LLM_TIMEOUT` | Batas waktu permintaan LLM dalam detik (default 6). |

LLM bersifat opsional dan hanya digunakan jika konfigurasi tersedia serta pengguna memberi persetujuan. LLM membantu ekstraksi gejala, bukan menentukan penyakit. Jika tidak tersedia atau gagal, sistem kembali menggunakan NLP lokal.

## Alur skrining

1. Pengguna menuliskan keluhan melalui chatbot.
2. Sistem memeriksa tanda bahaya dan menghentikan alur skrining biasa bila ditemukan indikasi darurat.
3. NLP lokal (dan LLM opsional dengan persetujuan) mengekstrak gejala, status negasi, dan informasi terkait.
4. Chatbot mengumpulkan jawaban melalui pertanyaan lanjutan adaptif.
5. Model mengurutkan kondisi berdasarkan gejala yang diketahui. Gejala yang belum diketahui tidak diperlakukan sebagai gejala negatif.
6. Validasi menilai apakah bukti cukup. Jika tidak, sistem menyampaikan bahwa hasil belum dapat diberikan secara memadai.

Skor model adalah skor pemeringkatan internal, **bukan probabilitas klinis**.

## Dataset dan model

- `dataset/Training.csv` dan `dataset/Testing.csv`: sumber data tabular untuk proses training dan evaluasi.
- `dataset/nlp_eval/`: contoh data evaluasi NLP dalam format JSONL. Data sintetis dan data nyata harus dibedakan; jangan memasukkan identitas atau informasi pribadi.
- `models/ceksehat_model.pkl`: model terlatih yang digunakan aplikasi.
- `models/ceksehat_model_meta.json`: metadata model, termasuk fitur, label, versi dependensi, dan hash.

Data telah melalui pemilihan 20 label, pemetaan/penggabungan fitur, dan deduplikasi pada pipeline aplikasi. Dataset ini memiliki keterbatasan pola yang terstruktur dan tidak mewakili keragaman pasien. Metrik evaluasi hanya menggambarkan performa terhadap data uji yang tersedia, bukan akurasi klinis.

## Pengembangan, training, dan pengujian

Pasang dependensi pengembangan:

```bash
pip install -r requirements-dev.txt
```

Jalankan perintah dari folder utama proyek:

```bash
python -m scripts.audit_dataset
python -m scripts.train
python -m scripts.evaluate_nlp
python -m scripts.analyze_followups
python -m pytest
```

Perintah training memperbarui file model dan laporan evaluasi di `models/` serta `reports/`. Jalankan hanya ketika memang ingin melatih ulang model. Evaluasi NLP membaca data dari `dataset/nlp_eval/`; laporan default ditulis ke `reports/nlp_baseline.md`.

Contoh skrining melalui terminal:

```bash
python -m examples.cli_screening
```

## Struktur proyek

```text
ceksehat-final/
├── app/                    # Aplikasi Flask dan logika skrining
│   ├── ml/                 # Pemuatan data dan implementasi model
│   ├── static/             # JavaScript, CSS, favicon
│   └── templates/          # Template halaman HTML
├── assets/                 # Aset visual pendukung
├── dataset/                # Dataset ML dan data evaluasi NLP
│   └── nlp_eval/
├── docs/                   # Laporan akhir, cakupan label, dokumentasi
│   └── archive/             # Catatan perencanaan lama
├── examples/               # Contoh penggunaan melalui terminal
├── models/                 # Model terlatih dan metadata
├── notebooks/              # Notebook eksplorasi dataset
├── reports/                # Hasil audit, evaluasi, dan confusion matrix
├── scripts/                # Script audit, kurasi, training, dan evaluasi
├── tests/                  # Pengujian otomatis
├── requirements.txt        # Dependensi runtime
├── requirements-dev.txt    # Dependensi pengembangan dan pengujian
└── run.py                  # Entry point untuk menjalankan Flask
```

## Penyimpanan dan deployment

- Pengguna dapat mencoba skrining sebagai tamu. Login/registrasi bersifat opsional.
- Riwayat akun disimpan di SQLite. Secara default, database berada di `instance/ceksehat.sqlite3`; folder `instance/` tidak dilacak Git.
- Penyimpanan sesi tamu berada di memori proses dan dapat hilang saat server dimatikan.
- `python run.py` menjalankan server pengembangan Flask, bukan server produksi.
- Untuk deployment, gunakan HTTPS, secret key yang kuat, database dan penyimpanan persisten, backup terenkripsi, serta kebijakan retensi dan penghapusan data. Jangan gunakan debug mode di server publik.

## Batasan

Cakupan model dibatasi pada 20 kondisi yang ditetapkan di `app/diseases.py`. Sistem tidak memberikan resep atau dosis obat, tidak mengukur tingkat risiko klinis, dan tidak dapat memastikan penyebab keluhan. Pengguna tetap perlu berkonsultasi dengan tenaga kesehatan untuk penilaian medis.
