# Evaluasi model

**Baca dulu:** dataset berisi pola gejala sintetis yang sangat rapi (tiap penyakit hampir selalu satu pola inti dengan 1-2 gejala dihilangkan). Angka tinggi di bawah mengukur kemampuan mengenali pola dataset ini, **bukan** akurasi pada pasien.

- Pola unik: 218; latih 152, holdout 66 (stratified, seed 42).
- Pola holdout yang identik dengan data latih: 0.
- Jarak pola holdout ke pola latih terdekat (jumlah gejala berbeda): median 2, maks 5. Pola uji sangat mirip pola latih walau tidak identik.
- Skenario `k gejala`: hanya k gejala positif diketahui; sisanya tidak diketahui.
- Precision/Recall/F1 = rata-rata makro 20 kelas.

## Cross-validation (3-fold x 10, hanya data latih)

| Model | Skenario | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| DecisionTree | lengkap | 0.709 | 0.751 | 0.706 | 0.693 |
| DecisionTree | 5 gejala | 0.550 | 0.640 | 0.560 | 0.540 |
| DecisionTree | 4 gejala | 0.488 | 0.614 | 0.505 | 0.489 |
| DecisionTree | 3 gejala | 0.391 | 0.557 | 0.406 | 0.399 |
| RandomForest | lengkap | 0.939 | 0.949 | 0.943 | 0.935 |
| RandomForest | 5 gejala | 0.850 | 0.886 | 0.862 | 0.846 |
| RandomForest | 4 gejala | 0.784 | 0.831 | 0.801 | 0.776 |
| RandomForest | 3 gejala | 0.686 | 0.741 | 0.712 | 0.669 |
| EvidenceNB(alpha=0.1) | lengkap | 0.932 | 0.944 | 0.937 | 0.929 |
| EvidenceNB(alpha=0.1) | 5 gejala | 0.904 | 0.909 | 0.911 | 0.897 |
| EvidenceNB(alpha=0.1) | 4 gejala | 0.878 | 0.893 | 0.887 | 0.874 |
| EvidenceNB(alpha=0.1) | 3 gejala | 0.819 | 0.857 | 0.831 | 0.820 |
| EvidenceNB(alpha=0.5) | lengkap | 0.926 | 0.943 | 0.929 | 0.922 |
| EvidenceNB(alpha=0.5) | 5 gejala | 0.895 | 0.898 | 0.902 | 0.886 |
| EvidenceNB(alpha=0.5) | 4 gejala | 0.872 | 0.889 | 0.882 | 0.868 |
| EvidenceNB(alpha=0.5) | 3 gejala | 0.816 | 0.850 | 0.829 | 0.817 |
| EvidenceNB(alpha=1.0) | lengkap | 0.905 | 0.905 | 0.899 | 0.886 |
| EvidenceNB(alpha=1.0) | 5 gejala | 0.893 | 0.893 | 0.900 | 0.882 |
| EvidenceNB(alpha=1.0) | 4 gejala | 0.868 | 0.884 | 0.878 | 0.863 |
| EvidenceNB(alpha=1.0) | 3 gejala | 0.812 | 0.844 | 0.825 | 0.811 |

**Dipilih: EvidenceNB(alpha=0.1)** (F1 rata-rata skenario parsial tertinggi: DecisionTree 0.476, RandomForest 0.764, EvidenceNB(alpha=0.1) 0.864, EvidenceNB(alpha=0.5) 0.857, EvidenceNB(alpha=1.0) 0.852).

## Holdout

| Model | Skenario | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| DecisionTree | lengkap | 0.712 | 0.681 | 0.667 | 0.652 |
| DecisionTree | 5 gejala | 0.573 | 0.595 | 0.547 | 0.529 |
| DecisionTree | 4 gejala | 0.511 | 0.576 | 0.487 | 0.468 |
| DecisionTree | 3 gejala | 0.412 | 0.552 | 0.403 | 0.401 |
| RandomForest | lengkap | 0.909 | 0.880 | 0.900 | 0.878 |
| RandomForest | 5 gejala | 0.824 | 0.822 | 0.826 | 0.796 |
| RandomForest | 4 gejala | 0.733 | 0.752 | 0.743 | 0.706 |
| RandomForest | 3 gejala | 0.682 | 0.747 | 0.698 | 0.666 |
| EvidenceNB(alpha=0.1) | lengkap | 0.985 | 0.988 | 0.988 | 0.986 |
| EvidenceNB(alpha=0.1) | 5 gejala | 0.956 | 0.968 | 0.962 | 0.961 |
| EvidenceNB(alpha=0.1) | 4 gejala | 0.923 | 0.944 | 0.929 | 0.929 |
| EvidenceNB(alpha=0.1) | 3 gejala | 0.867 | 0.903 | 0.875 | 0.878 |
| EvidenceNB(alpha=0.5) | lengkap | 0.924 | 0.938 | 0.925 | 0.918 |
| EvidenceNB(alpha=0.5) | 5 gejala | 0.920 | 0.947 | 0.922 | 0.910 |
| EvidenceNB(alpha=0.5) | 4 gejala | 0.903 | 0.933 | 0.907 | 0.905 |
| EvidenceNB(alpha=0.5) | 3 gejala | 0.868 | 0.905 | 0.875 | 0.878 |
| EvidenceNB(alpha=1.0) | lengkap | 0.879 | 0.921 | 0.875 | 0.868 |
| EvidenceNB(alpha=1.0) | 5 gejala | 0.920 | 0.947 | 0.922 | 0.910 |
| EvidenceNB(alpha=1.0) | 4 gejala | 0.891 | 0.927 | 0.894 | 0.883 |
| EvidenceNB(alpha=1.0) | 3 gejala | 0.864 | 0.901 | 0.870 | 0.872 |

Catatan: DecisionTree/RandomForest menganggap gejala tak diketahui sebagai 0. Itu kelemahan nyata untuk percakapan bertahap, bukan sekadar pengaturan.

## Evaluasi eksternal (Testing.csv)

- Pola unik eksternal: 60; pola identik dengan Training.csv: 0.
- Testing.csv tidak digunakan untuk cross-validation, pemilihan model, atau tuning parameter.
- Model diuji setelah dipilih dan dilatih pada seluruh Training.csv; hasil ini merupakan evaluasi eksternal terpisah.

| Skenario | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| lengkap | 1.000 | 1.000 | 1.000 | 1.000 |
| 5 gejala | 0.953 | 0.961 | 0.953 | 0.952 |
| 4 gejala | 0.942 | 0.956 | 0.942 | 0.941 |
| 3 gejala | 0.865 | 0.888 | 0.865 | 0.861 |

Gambar: confusion_matrix_testing_eksternal.png.

## Simulasi percakapan pada holdout (mulai dari 2 gejala)

| Kondisi | kasus | rata_pertanyaan | cakupan_hasil | top1_semua | top3_semua | top1_saat_ditampilkan | salah_saat_ditampilkan |
|---|---|---|---|---|---|---|---|
| jawaban akurat | 198 | 8.379 | 0.914 | 0.960 | 0.995 | 0.989 | 2 |
| 20% 'tidak yakin' | 198 | 9.672 | 0.934 | 0.939 | 0.985 | 0.968 | 6 |

Jawaban simulasi diambil persis dari pola dataset, jadi ini batas atas yang optimistis.

## Penyakit di luar cakupan (21 label yang dikeluarkan)

| kasus | hasil_tetap_ditampilkan | ditahan |
|---|---|---|
| 264 | 0.519 | 0.481 |

Bagian `hasil_tetap_ditampilkan` adalah risiko nyata: sistem menampilkan salah satu dari 20 penyakit padahal polanya berasal dari penyakit lain.

## Analisis kesalahan (holdout, 3 gejala)

| Jumlah | Sebenarnya | Diprediksi |
|---|---|---|
| 19 | Malaria | Demam dengue / demam berdarah |
| 8 | Migrain | Hipertensi |
| 7 | Asma | Tuberkulosis (TBC) |
| 7 | Asma | Pneumonia (radang paru) |
| 6 | Pneumonia (radang paru) | Tuberkulosis (TBC) |
| 4 | Demam tifoid (tipes) | Demam dengue / demam berdarah |
| 3 | Hepatitis A | Demam dengue / demam berdarah |
| 3 | Demam tifoid (tipes) | Malaria |
| 3 | Tuberkulosis (TBC) | Pneumonia (radang paru) |
| 3 | Tukak lambung / usus dua belas jari | GERD (refluks asam lambung) |
| 3 | GERD (refluks asam lambung) | Selesma (batuk pilek biasa) |
| 2 | Demam tifoid (tipes) | Hepatitis A |

## Per penyakit (holdout, 3 gejala)

| Penyakit | Precision | Recall | F1 |
|---|---|---|---|
| Asma | 1.000 | 0.533 | 0.696 |
| Selesma (batuk pilek biasa) | 0.927 | 0.950 | 0.938 |
| Pneumonia (radang paru) | 0.756 | 0.850 | 0.800 |
| Tuberkulosis (TBC) | 0.679 | 0.900 | 0.774 |
| GERD (refluks asam lambung) | 0.921 | 0.875 | 0.897 |
| Gastroenteritis | 1.000 | 0.867 | 0.929 |
| Tukak lambung / usus dua belas jari | 1.000 | 0.800 | 0.889 |
| Demam dengue / demam berdarah | 0.561 | 0.925 | 0.698 |
| Malaria | 0.800 | 0.500 | 0.615 |
| Demam tifoid (tipes) | 0.870 | 0.667 | 0.755 |
| Cacar air | 0.931 | 0.900 | 0.915 |
| Hepatitis A | 0.881 | 0.925 | 0.902 |
| Jerawat (acne) | 1.000 | 1.000 | 1.000 |
| Psoriasis | 1.000 | 1.000 | 1.000 |
| Impetigo | 1.000 | 1.000 | 1.000 |
| Infeksi jamur kulit | 1.000 | 1.000 | 1.000 |
| Diabetes | 1.000 | 1.000 | 1.000 |
| Hipertensi | 0.789 | 1.000 | 0.882 |
| Hipotiroidisme | 1.000 | 1.000 | 1.000 |
| Migrain | 0.941 | 0.800 | 0.865 |

Gambar: `confusion_matrix_lengkap.png`, `confusion_matrix_3_gejala.png`.

## Probabilitas

Skor model tidak dikalibrasi terhadap data klinis (data seperti itu tidak tersedia), sehingga aplikasi tidak menampilkan persentase. Skor hanya dipakai internal untuk urutan dan penahanan hasil.
