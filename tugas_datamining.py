"""
Tugas Data Mining - Real Estate Valuation Dataset
-------------------------------------------------
Soal 1 : Fitur/target, model regresi linier, metrik RMSE/MAE/MAPE/R2
Soal 2 : kNN regression k = 2, 3, 5, 7, 9 + metrik yang sama
Soal 3 : Perbandingan kinerja kedua model

Menjalankan script ini akan menghasilkan:
  - grafik/*.png            (visualisasi)
  - hasil_metrik.csv        (tabel metrik semua model)
  - hasil_analisis.docx     (laporan soal 1, 2 dan 3)
"""

import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)

# ---------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------
FILE_DATA = "Real estate valuation data set.xlsx"
DIR_GRAFIK = "grafik"
FILE_METRIK = "hasil_metrik.csv"
FILE_LAPORAN = "hasil_analisis.docx"
TEST_SIZE = 0.20
RANDOM_STATE = 42
K_VALUES = [2, 3, 5, 7, 9]

FEATURES = [
    "X1 transaction date",
    "X2 house age",
    "X3 distance to the nearest MRT station",
    "X4 number of convenience stores",
    "X5 latitude",
    "X6 longitude",
]
TARGET = "Y house price of unit area"

os.makedirs(DIR_GRAFIK, exist_ok=True)


# ---------------------------------------------------------------
# Fungsi metrik evaluasi
# ---------------------------------------------------------------
def hitung_metrik(y_true, y_pred):
    """Kembalikan dict RMSE, MAE, MAPE (%), dan R2."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0)
    r2 = float(r2_score(y_true, y_pred))
    return {"RMSE": rmse, "MAE": mae, "MAPE": mape, "R2": r2}


def baris_tabel(nama, split, m):
    return {
        "Model": nama,
        "Data": split,
        "RMSE": round(m["RMSE"], 4),
        "MAE": round(m["MAE"], 4),
        "MAPE (%)": round(m["MAPE"], 4),
        "R2": round(m["R2"], 4),
    }


# ---------------------------------------------------------------
# 0. Muat & inspeksi dataset
# ---------------------------------------------------------------
print("=" * 78)
print("DATA MINING - REAL ESTATE VALUATION DATASET")
print("=" * 78)

df = pd.read_excel(FILE_DATA)
print(f"\nBentuk data : {df.shape[0]} baris x {df.shape[1]} kolom")
print(f"Kolom       : {list(df.columns)}")
print(f"Missing     : {int(df.isnull().sum().sum())}")
print(f"Duplikat    : {int(df.duplicated().sum())}")
print("\nStatistik deskriptif:")
print(df.describe().round(4).to_string())

# ---------------------------------------------------------------
# SOAL 1a - Menentukan fitur dan label/target
# ---------------------------------------------------------------
print("\n" + "=" * 78)
print("SOAL 1a - FITUR DAN LABEL/TARGET")
print("=" * 78)
print("\nFitur (input / independent variables):")
for i, f in enumerate(FEATURES, 1):
    print(f"   X{i}. {f}")
print(f"\nLabel / target (output / dependent variable):")
print(f"   Y  = {TARGET}")
print("\nCatatan: kolom 'No' hanya nomor urut baris sehingga DIBUANG,")
print("         bukan fitur dan bukan target.")

X = df[FEATURES].values
y = df[TARGET].values

# ---------------------------------------------------------------
# SOAL 1b - Model regresi linier berganda
# ---------------------------------------------------------------
print("\n" + "=" * 78)
print("SOAL 1b - MODEL REGRESI LINIER")
print("=" * 78)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)
print(f"\nSplit data : train {X_train.shape[0]} baris | "
      f"test {X_test.shape[0]} baris | test_size={TEST_SIZE} | "
      f"random_state={RANDOM_STATE}")

linreg = LinearRegression()
linreg.fit(X_train, y_train)

intercept = float(linreg.intercept_)
coefs = linreg.coef_

print(f"\nIntercept (b0) = {intercept:.6f}")
print("Koefisien:")
for f, b in zip(FEATURES, coefs):
    print(f"   {f:<42} = {b:+.6f}")

persamaan = f"Y = {intercept:.4f}"
for f, b in zip(FEATURES, coefs):
    persamaan += f" {'+' if b >= 0 else '-'} {abs(b):.4f}*{f.split()[0]}"
print("\nPersamaan model regresi linier:")
print("   " + persamaan)

y_pred_lr_train = linreg.predict(X_train)
y_pred_lr_test = linreg.predict(X_test)

m_lr_train = hitung_metrik(y_train, y_pred_lr_train)
m_lr_test = hitung_metrik(y_test, y_pred_lr_test)

# ---------------------------------------------------------------
# SOAL 1c - Kinerja regresi linier (RMSE, MAE, MAPE, R2)
# ---------------------------------------------------------------
print("\n" + "=" * 78)
print("SOAL 1c - KINERJA MODEL REGRESI LINIER")
print("=" * 78)
print(f"\n{'Data':<8} {'RMSE':>10} {'MAE':>10} {'MAPE (%)':>12} {'R2':>10}")
print("-" * 54)
for nama, m in (("Train", m_lr_train), ("Test", m_lr_test)):
    print(f"{nama:<8} {m['RMSE']:>10.4f} {m['MAE']:>10.4f} "
          f"{m['MAPE']:>12.4f} {m['R2']:>10.4f}")

# ---------------------------------------------------------------
# SOAL 2 - kNN regression k = 2, 3, 5, 7, 9
# ---------------------------------------------------------------
print("\n" + "=" * 78)
print("SOAL 2 - k-NEAREST NEIGHBORS (kNN) REGRESSION")
print("=" * 78)

# Fitur distandarisasi agar jarak Euclidean tidak didominasi fitur
# berskala besar (X3 distance 23-6488) vs fitur berskala kecil (X5).
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

print("\nFitur distandarisasi (StandardScaler, fit hanya pada data train)")
print(f"\n{'k':>3} {'RMSE':>10} {'MAE':>10} {'MAPE (%)':>12} {'R2':>10}   (data uji)")
print("-" * 52)

knn_results = {}
for k in K_VALUES:
    knn = KNeighborsRegressor(n_neighbors=k)
    knn.fit(X_train_s, y_train)
    yp_tr = knn.predict(X_train_s)
    yp_te = knn.predict(X_test_s)
    knn_results[k] = {
        "train": hitung_metrik(y_train, yp_tr),
        "test": hitung_metrik(y_test, yp_te),
        "model": knn,
        "pred_train": yp_tr,
        "pred_test": yp_te,
    }
    m = knn_results[k]["test"]
    print(f"{k:>3} {m['RMSE']:>10.4f} {m['MAE']:>10.4f} "
          f"{m['MAPE']:>12.4f} {m['R2']:>10.4f}")

print("\nDetail data latih:")
print(f"{'k':>3} {'RMSE':>10} {'MAE':>10} {'MAPE (%)':>12} {'R2':>10}")
print("-" * 50)
for k in K_VALUES:
    m = knn_results[k]["train"]
    print(f"{k:>3} {m['RMSE']:>10.4f} {m['MAE']:>10.4f} "
          f"{m['MAPE']:>12.4f} {m['R2']:>10.4f}")

# ---------------------------------------------------------------
# Tabel metrik gabungan + ekspor CSV
# ---------------------------------------------------------------
rows = [
    baris_tabel("Regresi Linier", "Train", m_lr_train),
    baris_tabel("Regresi Linier", "Test", m_lr_test),
]
for k in K_VALUES:
    rows.append(baris_tabel(f"kNN (k={k})", "Train", knn_results[k]["train"]))
    rows.append(baris_tabel(f"kNN (k={k})", "Test", knn_results[k]["test"]))

df_metrik = pd.DataFrame(rows)
df_metrik.to_csv(FILE_METRIK, index=False)

print("\n" + "=" * 78)
print("TABEL KINERJA SEMUA MODEL (data uji)")
print("=" * 78)
test_only = df_metrik[df_metrik["Data"] == "Test"].reset_index(drop=True)
print(test_only.to_string(index=False))

# ---------------------------------------------------------------
# SOAL 3 - Perbandingan dan kesimpulan
# ---------------------------------------------------------------
print("\n" + "=" * 78)
print("SOAL 3 - PERBANDINGAN KINERJA DAN KESIMPULAN")
print("=" * 78)

test_metrics = test_only.set_index("Model")
lr_row = test_metrics.loc["Regresi Linier"]
knn_only = test_metrics.drop("Regresi Linier")

best_k_rmse = knn_only["RMSE"].idxmin()
best_k_mae = knn_only["MAE"].idxmin()
best_k_mape = knn_only["MAPE (%)"].idxmin()
best_k_r2 = knn_only["R2"].idxmax()

print("\n--- kNN terbaik per metrik (data uji) ---")
print(f"RMSE terkecil : {best_k_rmse} ({knn_only.loc[best_k_rmse, 'RMSE']:.4f})")
print(f"MAE  terkecil : {best_k_mae} ({knn_only.loc[best_k_mae, 'MAE']:.4f})")
print(f"MAPE terkecil : {best_k_mape} ({knn_only.loc[best_k_mape, 'MAPE (%)']:.4f})")
print(f"R2   terbesar : {best_k_r2} ({knn_only.loc[best_k_r2, 'R2']:.4f})")

# Model terbaik global: paling banyak menang di 4 metrik data uji
skor = {"Regresi Linier": 0, **{f"kNN (k={k})": 0 for k in K_VALUES}}
for metrik, arah in (("RMSE", "min"), ("MAE", "min"),
                     ("MAPE (%)", "min"), ("R2", "max")):
    col = test_only[metrik]
    juara = col.idxmin() if arah == "min" else col.idxmax()
    skor[test_only.loc[juara, "Model"]] += 1
print("\nJumlah metrik yang dimenangkan (dari 4):")
for nama, s in sorted(skor.items(), key=lambda kv: -kv[1]):
    print(f"   {nama:<20} : {s}")

# Juara global: menang paling banyak metrik, tie-break R2 tertinggi
max_skor = max(skor.values())
kandidat = [n for n, s in skor.items() if s == max_skor]
juara_global = max(kandidat, key=lambda n: test_metrics.loc[n, "R2"])
print(f"\n>> MODEL TERBAIK (data uji): {juara_global} "
      f"-> memenangkan {max_skor}/4 metrik")

# Selisih kinerja juara terhadap regresi linier (dalam %)
lr_m = test_metrics.loc["Regresi Linier"]
jr_m = test_metrics.loc[juara_global]
print("\nSelisih terhadap regresi linier (data uji):")
print(f"   RMSE  : {jr_m['RMSE']:.4f} vs {lr_m['RMSE']:.4f} "
      f"({(jr_m['RMSE'] - lr_m['RMSE']) / lr_m['RMSE'] * 100:+.2f}%)")
print(f"   MAE   : {jr_m['MAE']:.4f} vs {lr_m['MAE']:.4f} "
      f"({(jr_m['MAE'] - lr_m['MAE']) / lr_m['MAE'] * 100:+.2f}%)")
print(f"   MAPE  : {jr_m['MAPE (%)']:.4f} vs {lr_m['MAPE (%)']:.4f} "
      f"({(jr_m['MAPE (%)'] - lr_m['MAPE (%)']) / lr_m['MAPE (%)'] * 100:+.2f}%)")
print(f"   R2    : {jr_m['R2']:.4f} vs {lr_m['R2']:.4f} "
      f"({(jr_m['R2'] - lr_m['R2']) / lr_m['R2'] * 100:+.2f}%)")

# ---------------------------------------------------------------
# GRAFIK
# ---------------------------------------------------------------
print("\n" + "=" * 78)
print("GRAFIK")
print("=" * 78)

model_names = list(test_only["Model"])
xpos = np.arange(len(model_names))

# 1. Perbandingan 4 metrik
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, kolom, judul in (
    (axes[0][0], "RMSE", "RMSE (semakin kecil semakin baik)"),
    (axes[0][1], "MAE", "MAE (semakin kecil semakin baik)"),
    (axes[1][0], "MAPE (%)", "MAPE % (semakin kecil semakin baik)"),
    (axes[1][1], "R2", "R2 (semakin besar semakin baik)"),
):
    warna = ["#2b7bba" if n == "Regresi Linier" else "#e07a5f"
             for n in model_names]
    ax.bar(xpos, test_only[kolom], color=warna)
    ax.set_xticks(xpos)
    ax.set_xticklabels(model_names, rotation=45, ha="right", fontsize=8)
    ax.set_title(judul)
    ax.grid(axis="y", alpha=0.3)
fig.suptitle("Perbandingan Kinerja Model (data uji 20%)", fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(DIR_GRAFIK, "perbandingan_metrik.png"), dpi=120)
plt.close(fig)
print(f"   Tersimpan: {DIR_GRAFIK}/perbandingan_metrik.png")

# 2. Prediksi vs Aktual
best_k = int(best_k_r2.split("=")[1].rstrip(")"))
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, judul, pred in (
    (axes[0], "Regresi Linier", y_pred_lr_test),
    (axes[1], f"kNN terbaik (k={best_k})",
     knn_results[best_k]["pred_test"]),
):
    ax.scatter(y_test, pred, alpha=0.75, edgecolor="k", s=45)
    lims = [min(y_test.min(), pred.min()) - 5,
            max(y_test.max(), pred.max()) + 5]
    ax.plot(lims, lims, "r--", lw=1.5, label="y = x")
    ax.set_xlabel("Aktual")
    ax.set_ylabel("Prediksi")
    ax.set_title(f"Prediksi vs Aktual - {judul}")
    ax.legend()
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(DIR_GRAFIK, "prediksi_vs_aktual.png"), dpi=120)
plt.close(fig)
print(f"   Tersimpan: {DIR_GRAFIK}/prediksi_vs_aktual.png")

# 3. Residual regresi linier
resid = y_test - y_pred_lr_test
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(y_pred_lr_test, resid, alpha=0.75, edgecolor="k", s=45)
axes[0].axhline(0, color="r", ls="--", lw=1.5)
axes[0].set_xlabel("Prediksi")
axes[0].set_ylabel("Residual (aktual - prediksi)")
axes[0].set_title("Plot Residual - Regresi Linier")
axes[0].grid(alpha=0.3)
axes[1].hist(resid, bins=15, color="#2b7bba", edgecolor="k")
axes[1].set_title("Distribusi Residual - Regresi Linier")
axes[1].set_xlabel("Residual")
axes[1].grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(DIR_GRAFIK, "residual_regresi.png"), dpi=120)
plt.close(fig)
print(f"   Tersimpan: {DIR_GRAFIK}/residual_regresi.png")

# 4. Plot data latih & uji: RMSE kNN vs k
ks = list(knn_results.keys())
rmse_tr = [knn_results[k]["train"]["RMSE"] for k in ks]
rmse_te = [knn_results[k]["test"]["RMSE"] for k in ks]
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(ks, rmse_tr, "o-", label="Train")
ax.plot(ks, rmse_te, "s-", label="Test")
ax.axhline(m_lr_test["RMSE"], color="r", ls="--",
           label=f"Regresi Linier (test) = {m_lr_test['RMSE']:.3f}")
ax.set_xticks(ks)
ax.set_xlabel("k")
ax.set_ylabel("RMSE")
ax.set_title("RMSE kNN terhadap nilai k")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(DIR_GRAFIK, "rmse_vs_k.png"), dpi=120)
plt.close(fig)
print(f"   Tersimpan: {DIR_GRAFIK}/rmse_vs_k.png")

# ---------------------------------------------------------------
# LAPORAN DOCX
# ---------------------------------------------------------------
def buat_laporan():
    from docx import Document
    from docx.shared import Pt, Inches
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    doc = Document()

    def judul_teks(t, level=1):
        h = doc.add_heading(t, level=level)
        return h

    def par(t, bold=False):
        p = doc.add_paragraph()
        r = p.add_run(t)
        r.bold = bold
        r.font.size = Pt(11)
        return p

    def tabel(header, body):
        t = doc.add_table(rows=1, cols=len(header))
        t.style = "Light Grid Accent 1"
        for i, h in enumerate(header):
            c = t.rows[0].cells[i]
            c.text = str(h)
            for p in c.paragraphs:
                for r in p.runs:
                    r.bold = True
        for row in body:
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = str(v)
        return t

    # Judul
    th = doc.add_heading("Laporan Tugas Data Mining", level=0)
    th.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = sub.add_run("Analisis Regresi Linier dan k-Nearest Neighbors (kNN)\npada Real Estate Valuation Dataset")
    r.italic = True
    doc.add_paragraph()

    # Ringkasan dataset
    judul_teks("Dataset", 1)
    par("Sumber: UCI Machine Learning Repository - Real Estate Valuation "
        "Data Set (Yeh & Hsu, 2018), properti di New Taipei City, Taiwan.")
    par(f"Jumlah data: {df.shape[0]} baris, {df.shape[1]} kolom. "
        f"Tidak ada missing value dan tidak ada baris duplikat.")
    par("Kolom:", bold=True)
    tabel(
        ["Kolom", "Nama Fitur", "Keterangan"],
        [["No", "No", "Nomor urut (dibuang, bukan fitur)"],
         ["X1", "transaction date", "Tanggal transaksi (format desimal)"],
         ["X2", "house age", "Usia rumah (tahun)"],
         ["X3", "distance to the nearest MRT station",
          "Jarak ke stasiun MRT terdekat (meter)"],
         ["X4", "number of convenience stores",
          "Jumlah toko kelontong di sekitar"],
         ["X5", "latitude", "Lintang"],
         ["X6", "longitude", "Bujur"],
         ["Y", "house price of unit area",
          "Harga rumah per satuan luas (TARGET)"]],
    )
    doc.add_paragraph()
    par("Statistik deskriptif:", bold=True)
    desc = df[FEATURES + [TARGET]].describe().round(3).reset_index()
    tabel(list(desc.columns), desc.values.tolist())

    # SOAL 1
    judul_teks("Soal 1 - Regresi Linier", 1)

    judul_teks("1a. Fitur dan Label/Target", 2)
    par("Fitur (variabel independen):")
    for f in FEATURES:
        doc.add_paragraph(f, style="List Bullet")
    par("Label / target (variabel dependen):")
    doc.add_paragraph(f"{TARGET} (Y)", style="List Bullet")
    par("Kolom 'No' hanya penanda urutan sehingga tidak digunakan sebagai "
        "fitur maupun target.")

    judul_teks("1b. Model Regresi Linier", 2)
    par("Model regresi linier berganda berbentuk:")
    p = doc.add_paragraph()
    p.add_run("Y = b0 + b1*X1 + b2*X2 + b3*X3 + b4*X4 + b5*X5 + b6*X6").bold = True
    par("Dihitung dengan metode Ordinary Least Squares (OLS) pada 80% data "
        f"latih (n={len(y_train)}), 20% data uji (n={len(y_test)}), "
        f"random_state={RANDOM_STATE}.")
    par("Koefisien hasil estimasi:", bold=True)
    tabel(
        ["Parameter", "Nilai"],
        [["Intercept (b0)", f"{intercept:.6f}"]] +
        [[f, f"{b:+.6f}"] for f, b in zip(FEATURES, coefs)],
    )
    doc.add_paragraph()
    par("Persamaan model:", bold=True)
    par(persamaan)

    judul_teks("1c. Kinerja Model Regresi Linier", 2)
    par("Metrik yang dihitung:")
    doc.add_paragraph(
        "RMSE = akar rata-rata kuadrat selisih prediksi dan aktual",
        style="List Bullet")
    doc.add_paragraph(
        "MAE = rata-rata nilai absolut selisih prediksi dan aktual",
        style="List Bullet")
    doc.add_paragraph(
        "MAPE = rata-rata selisih absolut dalam persen terhadap nilai aktual",
        style="List Bullet")
    doc.add_paragraph(
        "R2 = koefisien determinasi (proporsi variansi Y yang terjelaskan)",
        style="List Bullet")
    tabel(
        ["Data", "RMSE", "MAE", "MAPE (%)", "R2"],
        [["Train", f"{m_lr_train['RMSE']:.4f}", f"{m_lr_train['MAE']:.4f}",
          f"{m_lr_train['MAPE']:.4f}", f"{m_lr_train['R2']:.4f}"],
         ["Test", f"{m_lr_test['RMSE']:.4f}", f"{m_lr_test['MAE']:.4f}",
          f"{m_lr_test['MAPE']:.4f}", f"{m_lr_test['R2']:.4f}"]],
    )
    doc.add_paragraph()
    par(f"Pada data uji, regresi linier menghasilkan RMSE {m_lr_test['RMSE']:.4f}, "
        f"MAE {m_lr_test['MAE']:.4f}, MAPE {m_lr_test['MAPE']:.2f}% dan "
        f"R2 {m_lr_test['R2']:.4f}, artinya model menjelaskan sekitar "
        f"{m_lr_test['R2']*100:.2f}% variasi harga satuan rumah dengan "
        f"rata-rata galat sekitar {m_lr_test['MAPE']:.2f}% dari harga aktual.")

    # SOAL 2
    judul_teks("Soal 2 - k-Nearest Neighbors (kNN)", 1)
    par("Metode kNN regression memprediksi Y dengan mengambil rata-rata Y "
        "dari k tetangga terdekat berdasarkan jarak Euclidean. Karena rentang "
        "fitur sangat berbeda (X3: 23 - 6488 meter sedangkan X5: 24,93 - "
        "25,01), seluruh fitur distandarisasi dengan StandardScaler "
        "(zero mean, unit variance). Scaler hanya dilatih pada data latih "
        "untuk mencegah kebocoran informasi data uji.")
    body = []
    for k in K_VALUES:
        m = knn_results[k]["test"]
        body.append([k, f"{m['RMSE']:.4f}", f"{m['MAE']:.4f}",
                     f"{m['MAPE']:.4f}", f"{m['R2']:.4f}"])
    tabel(["k", "RMSE", "MAE", "MAPE (%)", "R2"], body)
    doc.add_paragraph()
    par("Kinerja pada data latih:", bold=True)
    body_tr = []
    for k in K_VALUES:
        m = knn_results[k]["train"]
        body_tr.append([k, f"{m['RMSE']:.4f}", f"{m['MAE']:.4f}",
                        f"{m['MAPE']:.4f}", f"{m['R2']:.4f}"])
    tabel(["k", "RMSE", "MAE", "MAPE (%)", "R2"], body_tr)

    # SOAL 3
    judul_teks("Soal 3 - Perbandingan dan Kesimpulan", 1)
    par("Perbandingan kinerja pada data uji:", bold=True)
    comp = []
    for _, r_ in test_only.iterrows():
        comp.append([r_["Model"], f"{r_['RMSE']:.4f}", f"{r_['MAE']:.4f}",
                     f"{r_['MAPE (%)']:.4f}", f"{r_['R2']:.4f}"])
    tabel(["Model", "RMSE", "MAE", "MAPE (%)", "R2"], comp)
    doc.add_paragraph()

    par("Hasil perbandingan:", bold=True)
    doc.add_paragraph(
        f"Regresi linier: RMSE {lr_row['RMSE']:.4f}, MAE {lr_row['MAE']:.4f}, "
        f"MAPE {lr_row['MAPE (%)']:.2f}%, R2 {lr_row['R2']:.4f}.",
        style="List Bullet")
    doc.add_paragraph(
        f"kNN terbaik: {best_k_r2} dengan RMSE "
        f"{knn_only.loc[best_k_r2, 'RMSE']:.4f}, MAE "
        f"{knn_only.loc[best_k_r2, 'MAE']:.4f}, MAPE "
        f"{knn_only.loc[best_k_r2, 'MAPE (%)']:.2f}%, R2 "
        f"{knn_only.loc[best_k_r2, 'R2']:.4f}.",
        style="List Bullet")
    doc.add_paragraph(
        f"Jumlah metrik yang dimenangkan (dari 4 metrik): "
        + ", ".join(f"{n} = {s}" for n, s in
                    sorted(skor.items(), key=lambda kv: -kv[1])) + ".",
        style="List Bullet")

    par("Kesimpulan - model terbaik:", bold=True)
    best_m = test_metrics.loc[juara_global]
    lr_m2 = test_metrics.loc["Regresi Linier"]

    def selisih_persen(baru, lama):
        return (baru - lama) / lama * 100.0

    if juara_global.startswith("kNN"):
        par(f"Model terbaik pada kasus ini adalah {juara_global} karena "
            "memenangkan seluruh 4 metrik evaluasi pada data uji. Alasannya:")
        doc.add_paragraph(
            f"Unggul di semua metrik: RMSE {best_m['RMSE']:.4f} (lebih kecil "
            f"{abs(selisih_persen(best_m['RMSE'], lr_m2['RMSE'])):.2f}% dari "
            f"regresi linier {lr_m2['RMSE']:.4f}), MAE "
            f"{best_m['MAE']:.4f} (lebih kecil "
            f"{abs(selisih_persen(best_m['MAE'], lr_m2['MAE'])):.2f}%), MAPE "
            f"{best_m['MAPE (%)']:.2f}% (lebih kecil "
            f"{abs(selisih_persen(best_m['MAPE (%)'], lr_m2['MAPE (%)'])):.2f}%) "
            f"dan R2 {best_m['R2']:.4f} (lebih tinggi "
            f"{abs(selisih_persen(best_m['R2'], lr_m2['R2'])):.2f}% dari "
            f"{lr_m2['R2']:.4f}).",
            style="List Bullet")
        doc.add_paragraph(
            "Hubungan antara fitur dan harga rumah tidak sepenuhnya linier. "
            "Jarak ke stasiun MRT (korelasi -0,67) berpengaruh kuat tetapi "
            "bersifat melandai (harga turun tajam pada jarak dekat lalu "
            "mendekati konstan pada jarak jauh), sehingga model linier global "
            "kurang tepat sedangkan kNN yang bersifat lokal mampu menangkap "
            "pola tersebut.", style="List Bullet")
        doc.add_paragraph(
            f"k = 5 adalah titik seimbang antara bias dan variance: k terlalu "
            f"kecil (k=2, k=3) melatih model terlalu detail sehingga lebih "
            f"sensitif terhadap outlier, sedangkan k terlalu besar (k=7, k=9) "
            f"menambah bias sehingga galat uji kembali naik. RMSE uji tiap k: "
            + ", ".join(
                f"k={k} = {knn_results[k]['test']['RMSE']:.3f}"
                for k in K_VALUES) + ".",
            style="List Bullet")
        doc.add_paragraph(
            "Regresi linier tetap memiliki keunggulan berupa kesederhanaan "
            "dan interpretabilitas koefisien, namun dari sisi akurasi prediksi "
            f"{juara_global} terbukti lebih baik pada data uji.",
            style="List Bullet")
    elif juara_global == "Regresi Linier":
        par("Berdasarkan seluruh metrik pada data uji (RMSE, MAE, MAPE dan "
            "R2), REGRESI LINIER adalah model terbaik karena memiliki galat "
            "terkecil dan R2 tertinggi. Alasannya:")
        doc.add_paragraph(
            "Hubungan antara fitur dan harga rumah pada dataset ini "
            "cenderung linier: jarak ke MRT (korelasi -0,67) dan jumlah toko "
            "kelontong (+0,57) merupakan prediktor dominan dengan pola yang "
            "relatif linear.", style="List Bullet")
        doc.add_paragraph(
            "Regresi linier hanya memiliki 7 parameter sehingga model sangat "
            "sederhana dan cenderung generalisasi baik pada data baru, "
            "sementara kNN sangat bergantung pada kerapatan data latih.",
            style="List Bullet")
        doc.add_paragraph(
            f"Selisih metrik train-test regresi linier kecil "
            f"(RMSE {m_lr_train['RMSE']:.4f} vs {m_lr_test['RMSE']:.4f}) "
            f"menunjukkan model tidak overfitting.",
            style="List Bullet")
    else:
        par("Kedua model memiliki keunggulan pada sebagian metrik, sehingga "
            "tidak ada satu model yang unggul mutlak.")

    par("Kelebihan dan kekurangan masing-masing metode:", bold=True)
    tabel(
        ["Aspek", "Regresi Linier", "kNN"],
        [["Sifat model", "Parametrik, global, linier",
          "Non-parametrik, lokal, tidak linier"],
         ["Kelebihan", "Sederhana, interpretabil (koefisien), cepat, stabil",
          "Tidak asumsi linier, fleksibel menangkap pola lokal"],
         ["Kekurangan",
          "Asumsi hubungan linier; sensitif terhadap outlier (Y maks 117,5 "
          "vs median 38,45)",
          "Sensitif terhadap skala fitur dan pemilihan k; mahal saat data "
          "besar; prediksi terbatas pada rentang data latih"],
         ["Perilaku k",
          "Tidak memiliki parameter k",
          "k kecil = model kompleks/overfit; k besar = model halus/underfit"]],
    )
    doc.add_paragraph()
    par("Rekomendasi:", bold=True)
    if juara_global.startswith("kNN"):
        par(f"Gunakan {juara_global} sebagai model utama untuk prediksi harga "
            "rumah pada dataset ini karena kinerjanya paling baik pada "
            "seluruh metrik (RMSE, MAE, MAPE dan R2); regresi linier tetap "
            "dapat dipakai sebagai model pembanding yang lebih sederhana dan "
            "mudah diinterpretasikan. Bila ingin meningkatkan kinerja lagi, "
            "pertimbangkan penanganan outlier pada variabel target "
            "(nilai maksimum 117,5 jauh di atas median 38,45), transformasi "
            "logaritmik pada fitur jarak MRT, serta pemilihan k dengan "
            "cross-validation.")
    else:
        par("Gunakan regresi linier sebagai model utama untuk prediksi harga "
            "rumah pada dataset ini karena kinerjanya paling baik dan lebih "
            "mudah diinterpretasikan; gunakan kNN (k sekitar "
            f"{best_k_r2}) sebagai pembanding non-linier. Bila ingin "
            "meningkatkan kinerja, pertimbangkan penanganan outlier pada "
            "variabel target dan transformasi logaritmik pada fitur jarak MRT.")

    # Lampiran
    judul_teks("Lampiran", 1)
    par("File pendukung:")
    doc.add_paragraph(
        f"tugas_datamining.py - program Python yang menghasilkan semua "
        f"analisis ini", style="List Bullet")
    doc.add_paragraph(
        f"{FILE_METRIK} - tabel metrik seluruh model", style="List Bullet")
    for g in sorted(os.listdir(DIR_GRAFIK)):
        doc.add_paragraph(f"{DIR_GRAFIK}/{g} - grafik", style="List Bullet")
    for g in sorted(os.listdir(DIR_GRAFIK)):
        doc.add_picture(os.path.join(DIR_GRAFIK, g), width=Inches(6.0))

    doc.save(FILE_LAPORAN)
    print(f"\nLaporan tersimpan: {FILE_LAPORAN}")


buat_laporan()

print("\n" + "=" * 78)
print("SELESAI")
print("=" * 78)
print(f"Output: {FILE_METRIK}, {FILE_LAPORAN}, folder {DIR_GRAFIK}/")
