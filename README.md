# Regresi-Linier

Tugas Data Mining — perbandingan **Regresi Linier** dan **k-Nearest Neighbors (kNN)** pada *Real Estate Valuation Dataset* (UCI, Yeh & Hsu, 2018, New Taipei City, Taiwan).

## Isi repositori

| File | Keterangan |
|---|---|
| `Real estate valuation data set.xlsx` | Dataset (414 baris, 7 fitur + target) |
| `tugas_datamining.py` | Program Python (jalankan sekali untuk seluruh analisis) |
| `hasil_metrik.csv` | Tabel metrik RMSE, MAE, MAPE, R2 semua model |
| `grafik/*.png` | Visualisasi hasil analisis |
| `hasil_analisis.docx` | Laporan soal 1–3 (**tidak di-commit**) |

## Cara menjalankan

```bash
pip install pandas numpy scikit-learn openpyxl matplotlib python-docx
python tugas_datamining.py
```

Output: `hasil_metrik.csv`, `hasil_analisis.docx`, dan folder `grafik/`.

## Ringkasan hasil (data uji 20%, `random_state=42`)

| Model | RMSE | MAE | MAPE (%) | R² |
|---|---|---|---|---|
| Regresi Linier | 7.3145 | 5.3052 | 17.18 | 0.6811 |
| kNN (k=2) | 6.7730 | 4.8120 | 14.11 | 0.7266 |
| kNN (k=3) | 6.9521 | 4.7036 | 13.59 | 0.7119 |
| **kNN (k=5)** | **6.4032** | **4.5280** | **13.44** | **0.7556** |
| kNN (k=7) | 6.6860 | 4.7103 | 14.39 | 0.7335 |
| kNN (k=9) | 6.4752 | 4.6940 | 14.56 | 0.7501 |

**Kesimpulan:** kNN (k=5) terbaik — memenangkan seluruh 4 metrik (RMSE -12,5%, MAPE -21,8%, R² +10,9% dibanding regresi linier), karena hubungan harga properti dengan jarak MRT bersifat non-linear sehingga model lokal kNN lebih tepat.
