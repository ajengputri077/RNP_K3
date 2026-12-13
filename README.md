# RNP_K3

**Analisis dan Prediksi Konsentrasi $\text{PM}_{2.5}$ di Beijing Menggunakan Pendekatan Parametrik, Regularisasi, dan Regresi Nonparametrik (OLS, Ridge, LASSO, GAM, GAM Berpenalti, GAM Interaksi, dan GAM AR(1))**  
*Tugas Besar Regresi Nonparametrik (RNP) — Kelompok 3*

---

## Daftar Isi

1. [Gambaran Umum Penelitian](#1-gambaran-umum-penelitian)
2. [Isi Repositori](#2-isi-repositori)
3. [Dataset, Kamus Variabel, & Pembagian Data Kronologis](#3-dataset-kamus-variabel--pembagian-data-kronologis)
4. [Alur Kerja Analisis (Pipeline)](#4-alur-kerja-analisis-pipeline)
5. [Penjelasan Tahapan & Landasan Perhitungan Matematis](#5-penjelasan-tahapan--landasan-perhitungan-matematis)
   - [5.1 Transformasi Respons & Metrik Evaluasi Skala Asli](#51-transformasi-respons--metrik-evaluasi-skala-asli)
   - [5.2 Penyaringan Prediktor Dua Lapis (VIF & Concurvity)](#52-penyaringan-prediktor-dua-lapis-vif--concurvity)
   - [5.3 Regresi Linear (OLS), Ridge ($L_2$), dan LASSO ($L_1$)](#53-regresi-linear-ols-ridge-l_2-dan-lasso-l_1)
   - [5.4 Generalized Additive Models (GAM), Interaksi Tensor, & Penalti Seleksi](#54-generalized-additive-models-gam-interaksi-tensor--penalti-seleksi)
   - [5.5 Pengembangan GAM AR(1) dengan `mgcv::bam()`](#55-pengembangan-gam-ar1-dengan-mgcvbam)
6. [Hasil Penelitian Lengkap](#6-hasil-penelitian-lengkap)
   - [6.1 Statistik Deskriptif & Matriks Korelasi Data Latih Awal](#61-statistik-deskriptif--matriks-korelasi-data-latih-awal)
   - [6.2 Hasil Penyaringan Prediktor (VIF & Concurvity)](#62-hasil-penyaringan-prediktor-vif--concurvity)
   - [6.3 Tuning $\lambda$ & Seleksi Fitur (Ridge, LASSO, & GAM Berpenalti)](#63-tuning-lambda--seleksi-fitur-ridge-lasso--gam-berpenalti)
   - [6.4 Ringkasan Kurva *Smooth* Model GAM](#64-ringkasan-kurva-smooth-model-gam)
   - [6.5 Perbandingan Evaluasi Validasi 2013 & Uji Akhir 2014](#65-perbandingan-evaluasi-validasi-2013--uji-akhir-2014)
   - [6.6 Keberhasilan Pengembangan GAM AR(1) pada Koreksi Autokorelasi](#66-keberhasilan-pengembangan-gam-ar1-pada-koreksi-autokorelasi)
7. [Keunggulan & Nilai Tambah Penelitian](#7-keunggulan--nilai-tambah-penelitian)
8. [Teknologi, Cara Menggunakan, & Referensi](#8-teknologi-cara-menggunakan--referensi)

---

## 1. Gambaran Umum Penelitian

Repositori **RNP_K3** memuat kode sumber lengkap dan laporan interaktif hasil analisis **prediksi titik konsentrasi polutan udara $\text{PM}_{2.5}$ ($\mu\text{g/m}^3$) di Beijing** berdasarkan faktor meteorologi dan pola siklus waktu pengamatan menggunakan **Beijing PM2.5 Data (UCI Machine Learning Repository, 2010–2014)**.

Penelitian ini dirancang secara sistematis untuk menjawab kebutuhan pemantauan kualitas udara berbasis kondisi cuaca dan waktu melalui perbandingan menyeluruh berbagai spektrum metode regresi modern:

- **5 Model Utama (pada 6 prediktor inti hasil penyaringan VIF & Concurvity):**
  1. **OLS** (*Ordinary Least Squares*, 6 prediktor)
  2. **GAM** (*Generalized Additive Model* dengan basis *thin plate regression spline* & *cyclic cubic regression spline*, estimasi **REML**)
  3. **Ridge Regression** (penalti $L_2$, *expanding-window* 10-fold CV berbasis waktu)
  4. **LASSO Regression** (penalti $L_1$, *expanding-window* 10-fold CV berbasis waktu dengan seleksi fitur otomatis)
  5. **GAM Berpenalti** (`select = TRUE` — *double-penalty* untuk kehalusan sekaligus seleksi *smooth* aktif)
- **2 Model Pembanding Strategis:**
  6. **OLS Lengkap (`OLS_9`)** — patokan seluruh 9 prediktor meteorologi dan waktu
  7. **GAM Interaksi (`GAM_Interaksi`)** — menambahkan interaksi *tensor-product* murni `ti(PRES, Iws)` untuk menangkap sinergi nonlinier tekanan udara dan kecepatan angin
- **1 Pengembangan Lanjutan:**
  8. **GAM Berpenalti AR(1) (`GAM_Penalti_AR1`)** — memodelkan struktur autokorelasi galat orde-1 $e_t = \rho e_{t-1} + u_t$ menggunakan `mgcv::bam()` dengan estimasi cepat `fREML` dan reset rangkaian otomatis (`AR.start`).

---

## 2. Isi Repositori

```text
RNP_K3/
├── README.md                            # Dokumentasi lengkap alur, rumus matematis, dan hasil penelitian
├── KODINGAN_TUBES_RNP_FINAL_FIX.Rmd     # Sumber R Markdown analisis lengkap (13 bagian, 764 baris)
└── KODINGAN_TUBES_RNP_FINAL_FIX.html    # Laporan HTML interaktif siap baca hasil knit Rmd (lengkap dengan grafik & tabel)
```

### Deskripsi File Utama

| File | Format | Deskripsi |
| :--- | :---: | :--- |
| [README.md](./README.md) | Markdown | Dokumentasi terperinci mengenai struktur proyek, alur kerja, landasan matematis, serta seluruh tabel hasil penelitian |
| [KODINGAN_TUBES_RNP_FINAL_FIX.Rmd](./KODINGAN_TUBES_RNP_FINAL_FIX.Rmd) | R Markdown | Kode R yang sepenuhnya *reproducible* (`set.seed(2026)`) mencakup pembersihan data, eksplorasi, penyaringan prediktor, pemodelan 8 varian model, evaluasi skala asli, hingga diagnostik residual & AR(1) |
| [KODINGAN_TUBES_RNP_FINAL_FIX.html](./KODINGAN_TUBES_RNP_FINAL_FIX.html) | HTML Interaktif | Laporan lengkap hasil *knit* dengan tema `readable`, daftar isi mengambang (*floating TOC*), fitur *code folding*, tabel `knitr::kable`, kurva *smoothing*, plot kontur `vis.gam`, jalur koefisien `glmnet`, dan diagnostik residual 4-panel |

### Rincian 13 Bagian dalam `KODINGAN_TUBES_RNP_FINAL_FIX.Rmd`

| Bagian | Judul Bagian | Fokus Aktivitas & Output |
| :---: | :--- | :--- |
| **1** | Data dan Tujuan Penelitian | Memuat `PRSA_data_2010.1.1-2014.12.31.csv`, kamus 13 variabel, pembersihan `na.omit`, pengurutan kronologis & indeks waktu `POSIXct` |
| **2** | Pembagian dan Transformasi Data | Split kronologis (2010–2012 / 2013 / 2014), transformasi $Y = \ln(\text{PM}_{2.5} + 1)$, serta histogram perbandingan distribusi |
| **3** | Eksplorasi | Statistik deskriptif, matriks korelasi, kurva *smoothing* GAM 8 prediktor numerik, boxplot arah angin (`cbwd`), dan pola rata-rata bulanan & jam-an |
| **4** | OLS dan Penyaringan Prediktor | Eliminasi bertahap berbasis `GVIF^(1/Df) > 5` dan *Observed Concurvity* `> 0,8`, serta estimasi `model_ols` (6 prediktor) & `model_ols9` (9 prediktor) |
| **5** | GAM & GAM Interaksi | Estimasi `GAM` (`tp` + `cc`, REML), plot efek *smooth*, `gam.check`, tabel concurvity, serta `GAM_Interaksi` (`ti(PRES, Iws)`) + plot kontur `vis.gam` |
| **6** | Ridge dan LASSO | *Expanding-window* 10-fold CV berbasis waktu (151 grid $\lambda \in [10^{-8}, 10^2]$), kurva CV MSE, validasi $\lambda_{\min}$ vs $\lambda_{1\text{se}}$ pada 2013, jalur koefisien & seleksi fitur LASSO |
| **7** | GAM Berpenalti | Estimasi `gam(..., select = TRUE, method = "REML")`, verifikasi konvergensi, identifikasi *smooth* aktif ($\text{EDF} > 0,5$), dan komparasi seleksi fitur LASSO vs GAM Berpenalti |
| **8** | Validasi Tahun 2013 | Evaluasi RMSE & MAE skala asli ($\mu\text{g/m}^3$) untuk seluruh 7 model pada data validasi 2013 |
| **9** | Evaluasi Uji Tahun 2014 | Perbandingan akhir RMSE, MAE skala asli, jumlah variabel aktif, dan EDF (termasuk EDF Ridge eksak via SVD) pada data uji 2014 |
| **10** | Pemeriksaan Asumsi & Diagnostik | Plot 4-panel diagnostik (Residual vs Fitted, Q-Q, Scale-Location, ACF hingga lag 168 jam), plot residual terhadap prediktor, skewness/kurtosis, dan analisis varians antarmusim & antarjam |
| **11** | Percobaan Tambahan: AR(1) | Estimasi dua tahap $\hat{\rho}$ berjarak 1 jam dengan reset `AR.start`, pemodelan `mgcv::bam(..., method = "fREML", rho = ...)`, diagnostik residual terkoreksi `std.rsd`, dan komparasi ACF & akurasi |
| **12** | Kesimpulan | Ringkasan otomatis model terbaik keseluruhan, model terbaik di antara 5 model utama, serta efektivitas koreksi AR(1) pada ACF lag-1 |
| **13** | Referensi & Reproduksibilitas | Daftar pustaka ilmiah, dokumentasi paket, dan `sessionInfo()` lengkap (`R 4.3.2`) |

---

## 3. Dataset, Kamus Variabel, & Pembagian Data Kronologis

Dataset asli (`PRSA_data_2010.1.1-2014.12.31.csv`) memuat **43.824 observasi per jam** (13 kolom). Setelah pembersihan baris tanpa nilai respons (`na.omit`, tanpa mengisi respons dengan nilai buatan) dan pengurutan kronologis ketat bebas duplikasi waktu, diperoleh **41.757 observasi bersih**:
- **2010:** 8.091 observasi
- **2011:** 8.032 observasi
- **2012:** 8.295 observasi
- **2013:** 8.678 observasi
- **2014:** 8.661 observasi

### Kamus 13 Variabel

| Variabel | Keterangan | Satuan | Peran |
| :--- | :--- | :---: | :---: |
| `pm2.5` | Konsentrasi partikulat halus $\text{PM}_{2.5}$ | $\mu\text{g/m}^3$ | **Respons** |
| `DEWP` | Suhu titik embun (*Dew Point*) | °C | Prediktor |
| `TEMP` | Suhu udara | °C | Prediktor |
| `PRES` | Tekanan udara permukaan | hPa | Prediktor |
| `cbwd` | Arah angin gabungan (`cv`, `NE`, `NW`, `SE`) | Kategori (4 level) | Prediktor |
| `Iws` | Kecepatan angin kumulatif | m/s kumulatif | Prediktor |
| `Is` | Jam salju kumulatif | Jam | Prediktor |
| `Ir` | Jam hujan kumulatif | Jam | Prediktor |
| `month` | Bulan pengamatan | 1–12 | Prediktor (Siklik) |
| `hour` | Jam pengamatan | 0–23 | Prediktor (Siklik) |
| `year` | Tahun pengamatan | Tahun | Indeks Waktu |
| `day` | Hari dalam bulan | 1–31 | Indeks Waktu |
| `No` | Nomor urut baris | – | ID |

### Pembagian Data Kronologis (*Time-Aware Split*)

Seluruh pembagian mempertahankan urutan kronologis secara ketat (`max(latih_awal$waktu) < min(validasi$waktu)` dan `max(latih$waktu) < min(uji$waktu)`):

| Himpunan Data | Periode | Jumlah Observasi | Proporsi (%) | Fungsi dalam Pipeline |
| :--- | :---: | :---: | :---: | :--- |
| **Latih Awal** | 2010–2012 | 24.418 | 58,48% | Eksplorasi, penyaringan VIF & concurvity, dan *expanding-window* 10-fold CV |
| **Validasi** | 2013 | 8.678 | 20,78% | Validasi internal seluruh model & penentuan $\lambda$ akhir Ridge dan LASSO |
| **Pengembangan (Latih Akhir)** | 2010–2013 | 33.096 | 79,26% | Estimasi parameter final seluruh model |
| **Uji Akhir** | 2014 | 8.661 | 20,74% | Evaluasi performa prediksi pada skala asli ($\mu\text{g/m}^3$) |

---

## 4. Alur Kerja Analisis (Pipeline)

```mermaid
flowchart TD
    A["1. Import & Pembersihan Data<br/>Beijing PM2.5 (43.824 -> 41.757 obs bersih terurut kronologis)"] --> B["2. Time-Aware Split & Transformasi<br/>Latih Awal (2010-2012), Validasi (2013), Uji (2014) | Y = ln(PM2.5 + 1)"]
    B --> C["3. Eksplorasi Data<br/>Statistik Deskriptif, Korelasi, Kurva Smooth GAM, Pola Bulanan & Jam-an"]
    C --> D["4. Penyaringan Prediktor Dua Lapis<br/>Eliminasi VIF > 5 (TEMP) & Concurvity > 0,8 (DEWP, cbwd) -> 6 Prediktor Inti"]
    D --> E1["5A. Model Parametrik & Regularisasi<br/>OLS (6), OLS_9 (9), Ridge (L2), LASSO (L1) via 10-Fold CV Waktu"]
    D --> E2["5B. Model Nonparametrik (GAM)<br/>GAM Standar, GAM Berpenalti (select=TRUE), GAM Interaksi ti(PRES,Iws)"]
    E1 --> F["6. Validasi 2013 & Evaluasi Uji 2014<br/>Perbandingan RMSE, MAE Skala Asli, Jumlah Variabel, & EDF"]
    E2 --> F
    F --> G["7. Diagnostik Residual & Pengembangan GAM AR(1)<br/>ACF 168 Jam & Koreksi AR(1) via bam(fREML) -> ACF Lag-1 Turun 89,6%"]
```

---

## 5. Penjelasan Tahapan & Landasan Perhitungan Matematis

### 5.1 Transformasi Respons & Metrik Evaluasi Skala Asli

Respons $\text{PM}_{2.5}$ ditransformasikan dengan `log1p` untuk menstabilkan rentang nilai ekstrem, lalu dikembalikan ke skala asli ($\mu\text{g/m}^3$) non-negatif menggunakan `pmax(expm1(x), 0)` sebelum menghitung galat prediksi:

$$Y_i = \ln(\text{PM}_{2.5,i} + 1), \qquad \widehat{\text{PM}}_{2.5,i} = \max\left(\exp(\hat{Y}_i) - 1,\; 0\right)$$

Perbandingan akurasi seluruh model dilakukan pada observasi uji yang sama menggunakan **Root Mean Squared Error (RMSE)** dan **Mean Absolute Error (MAE)**:

$$\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} \left(\text{PM}_{2.5,i} - \widehat{\text{PM}}_{2.5,i}\right)^2}, \qquad \text{MAE} = \frac{1}{n} \sum_{i=1}^{n} \left|\text{PM}_{2.5,i} - \widehat{\text{PM}}_{2.5,i}\right|$$

---

### 5.2 Penyaringan Prediktor Dua Lapis (VIF & Concurvity)

Untuk memastikan stabilitas estimasi baik pada model linear maupun model nonparametrik, penyaringan dilakukan bertahap satu per satu pada data latih awal (2010–2012):

1. **Lapis 1 — Multikolinearitas Linear (`car::vif`):**  
   Menggunakan ukuran setara *Generalized Variance Inflation Factor* agar variabel numerik dan faktor kategorik (`cbwd`, $\text{Df} = 3$) dapat dibandingkan pada skala seragam dengan ambang $\text{VIF}_{\text{setara}} > 5$:
   $$\text{VIF}_{\text{setara},j} = \text{GVIF}_j^{1/\text{Df}_j}$$
2. **Lapis 2 — Concurvity Nonlinier (`mgcv::concurvity`):**  
   Mengukur sejauh mana suatu fungsi *smooth* $f_j(x_j)$ dapat diaproksimasi secara nonlinier oleh kombinasi fungsi *smooth* prediktor lainnya dengan ambang *Observed Concurvity* $> 0,8$.

---

### 5.3 Regresi Linear (OLS), Ridge ($L_2$), dan LASSO ($L_1$)

Pemodelan linear terregularisasi (`glmnet`, dengan standardisasi internal pada matriks desain) meminimalkan fungsi objektif:

$$\min_{\beta_0, \boldsymbol{\beta}} \left\{ \frac{1}{2n} \sum_{i=1}^{n} \left(Y_i - \beta_0 - \sum_{j=1}^{p} \beta_j x_{ij}\right)^2 + \lambda \left[ \frac{1 - \alpha}{2} \|\boldsymbol{\beta}\|_2^2 + \alpha \|\boldsymbol{\beta}\|_1 \right] \right\}$$

- **OLS ($\lambda = 0$):** Estimasi kuadrat terkecil biasa (`lm`), baik untuk 6 prediktor inti (`OLS`) maupun 9 prediktor lengkap (`OLS_9`).
- **Ridge Regression ($\alpha = 0$, Penalti $L_2$):** Menyusutkan besaran koefisien secara halus untuk menjaga stabilitas prediksi. **Effective Degrees of Freedom (EDF)** dihitung secara eksak melalui *Singular Value Decomposition* (SVD) matriks desain terpusat dan terstandardisasi $\mathbf{Z}$ dengan *singular values* $d_j$:
  $$\text{EDF}_{\text{Ridge}} = 1 + \sum_{j=1}^{p} \frac{d_j^2}{d_j^2 + n\lambda}$$
- **LASSO Regression ($\alpha = 1$, Penalti $L_1$):** Menyusutkan koefisien sekaligus menyeleksi prediktor secara otomatis hingga tepat nol ($\beta_j = 0$). EDF dihitung dari *rank* matriks desain kolom aktif ditambah intersep.
- **10-Fold Expanding-Window Time-Series CV:**  
  Tahun 2010 (`8.091` observasi) dijadikan fondasi latih awal, sedangkan periode 2011–2012 dibagi menjadi 10 blok kronologis berurutan (`1.632–1.633` observasi per blok). Pada setiap fold $m \in \{1,\dots,10\}$, model hanya dilatih menggunakan observasi sebelum blok validasi $m$ pada **151 grid $\lambda$ logaritmik** ($\lambda \in [10^{-8}, 10^2]$). Kandidat $\lambda_{\min}$ dan $\lambda_{1\text{se}}$ kemudian dibandingkan pada data validasi 2013 berdasarkan RMSE skala asli.

---

### 5.4 Generalized Additive Models (GAM), Interaksi Tensor, & Penalti Seleksi

**GAM Standar (`mgcv::gam`, keluarga Gaussian, fungsi *link* identitas):**  
Memodelkan efek nonlinier variabel meteorologi dan efek periodik waktu secara aditif:

$$Y_i = \beta_0 + f_{\text{tp}}(\text{PRES}_i) + f_{\text{tp},20}(\text{Iws}_i) + f_{\text{tp}}(\text{Is}_i) + f_{\text{tp}}(\text{Ir}_i) + f_{\text{cc},12}(\text{month}_i) + f_{\text{cc},24}(\text{hour}_i) + \varepsilon_i$$

- **Thin Plate Regression Spline (`bs = "tp"`):** Basis nonparametrik optimal untuk variabel cuaca (`PRES`, `Is`, `Ir`, serta `Iws` dengan dimensi basis diperkaya `k = 20`).
- **Cyclic Cubic Regression Spline (`bs = "cc"`):** Menjamin kesinambungan nilai dan turunan di batas siklus bulan (`knots = c(0.5, 12.5)`, `k = 12`) serta siklus jam (`knots = c(0, 24)`, `k = 24`).
- **Optimasi Kehalusan REML (*Restricted Maximum Likelihood*):** Menentukan parameter kehalusan $\lambda_m$ secara otomatis melalui optimasi *outer Newton*:
  $$\min \left\{ \sum_{i=1}^{n} \left(Y_i - \hat{Y}_i\right)^2 + \sum_{m} \lambda_m \int \left[f_m''(x)\right]^2 dx \right\}$$
- **GAM Interaksi (`GAM_Interaksi`):** Menambahkan suku interaksi *tensor-product* murni `ti(PRES, Iws, bs = c("tp", "tp"), k = c(5, 5))` di atas efek utama untuk menangkap variasi hubungan kecepatan angin terhadap $\text{PM}_{2.5}$ pada berbagai tingkat tekanan udara.
- **GAM Berpenalti (`GAM_Penalti`, `select = TRUE`):** Menambahkan penalti kedua pada ruang nol (*null space penalty*) setiap fungsi *smooth* sehingga seleksi variabel nonparametrik berlangsung otomatis bersama estimasi kehalusan; suatu fungsi *smooth* diklasifikasikan aktif bila $\text{EDF} > 0,5$.

---

### 5.5 Pengembangan GAM AR(1) dengan `mgcv::bam()`

Untuk memodelkan ketergantungan serial pada pengamatan kualitas udara per jam, `GAM_Penalti_AR1` menerapkan struktur galat *Autoregressive* orde-1:

$$e_t = \rho\, e_{t-1} + u_t, \qquad |\rho| < 1$$

dengan prosedur dua tahap yang presisi:
1. Mengidentifikasi awal setiap rangkaian waktu kontinu secara otomatis (`AR.start = TRUE` setiap kali selisih antar-observasi $\Delta t \neq 3600$ detik).
2. Mengestimasi $\hat{\rho}$ dari korelasi residual `GAM_Penalti` yang berjarak tepat 1 jam hanya pada data latih masing-masing.
3. Mengestimasi model menggunakan `mgcv::bam(..., method = "fREML", select = TRUE, rho = rho_hat, AR.start = AR_awal)` dan mengevaluasi residual terkoreksi `std.rsd` pada horizon ACF lag 1, 24, dan 168 jam.

---

## 6. Hasil Penelitian Lengkap

### 6.1 Statistik Deskriptif & Matriks Korelasi Data Latih Awal

#### Ringkasan Deskriptif Data Latih Awal (2010–2012, $n = 24.418$)

| Variabel | Min | Q1 | Median | Mean | Q3 | Max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `pm2.5` ($\mu\text{g/m}^3$) | 0,00 | 28,00 | 73,00 | 97,82 | 139,00 | 994,00 |
| `Y` = $\ln(\text{PM}_{2.5}+1)$ | 0,000 | 3,367 | 4,304 | 4,164 | 4,942 | 6,903 |
| `DEWP` (°C) | -28,00 | -11,00 | 2,00 | 1,78 | 15,00 | 28,00 |
| `TEMP` (°C) | -19,00 | 1,00 | 13,00 | 11,94 | 23,00 | 41,00 |
| `PRES` (hPa) | 992 | 1.008 | 1.016 | 1.017 | 1.025 | 1.045 |
| `Iws` (m/s kumulatif) | 0,45 | 1,79 | 6,26 | 26,43 | 25,04 | 565,49 |
| `Is` (jam salju) | 0,00 | 0,00 | 0,00 | 0,07 | 0,00 | 27,00 |
| `Ir` (jam hujan) | 0,00 | 0,00 | 0,00 | 0,23 | 0,00 | 36,00 |
| `month` | 1 | 4 | 7 | 6,52 | 10 | 12 |
| `hour` | 0 | 5 | 12 | 11,50 | 18 | 23 |

Distribusi arah angin (`cbwd`): `NW` = 8.368, `SE` = 8.362, `cv` = 4.972, `NE` = 2.716.

#### Matriks Korelasi Pearson (Data Latih Awal)

| Variabel | `Y` | `DEWP` | `TEMP` | `PRES` | `Iws` | `Is` | `Ir` | `month` | `hour` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Y`** | 1,000 | **0,359** | 0,091 | -0,228 | **-0,365** | 0,030 | -0,063 | 0,046 | -0,015 |
| **`DEWP`** | 0,359 | 1,000 | **0,842** | **-0,778** | -0,299 | -0,039 | 0,124 | 0,274 | -0,015 |
| **`TEMP`** | 0,091 | **0,842** | 1,000 | **-0,826** | -0,162 | -0,102 | 0,048 | 0,170 | 0,142 |
| **`PRES`** | -0,228 | -0,778 | -0,826 | 1,000 | 0,191 | 0,081 | -0,078 | -0,084 | -0,042 |
| **`Iws`** | -0,365 | -0,299 | -0,162 | 0,191 | 1,000 | 0,026 | -0,008 | -0,028 | 0,057 |
| **`Is`** | 0,030 | -0,039 | -0,102 | 0,081 | 0,026 | 1,000 | -0,011 | -0,057 | -0,004 |
| **`Ir`** | -0,063 | 0,124 | 0,048 | -0,078 | -0,008 | -0,011 | 1,000 | 0,049 | -0,012 |
| **`month`** | 0,046 | 0,274 | 0,170 | -0,084 | -0,028 | -0,057 | 0,049 | 1,000 | 0,000 |
| **`hour`** | -0,015 | -0,015 | 0,142 | -0,042 | 0,057 | -0,004 | -0,012 | 0,000 | 1,000 |

---

### 6.2 Hasil Penyaringan Prediktor (VIF & Concurvity)

| Tahap | Kriteria | Prediktor Dikeluarkan | Nilai Terukur | Hasil |
| :--- | :---: | :---: | :---: | :--- |
| **Tahap 1 — VIF** | $\text{VIF}_{\text{setara}} > 5$ | `TEMP` | `5,3108` | Seluruh 8 prediktor tersisa memiliki VIF $\le 3,3454$ |
| **Tahap 2 — Concurvity** | *Observed Concurvity* $> 0,8$ | `DEWP`, `cbwd` | `0,8784` & `0,8463` | **6 prediktor inti sangat stabil:** `PRES`, `Iws`, `Is`, `Ir`, `month`, `hour` (VIF akhir OLS hanya `1,0064 – 1,0550`; *observed concurvity* $\le 0,6555$) |

---

### 6.3 Tuning $\lambda$ & Seleksi Fitur (Ridge, LASSO, & GAM Berpenalti)

#### Perbandingan $\lambda_{\min}$ vs $\lambda_{1\text{se}}$ pada Data Validasi 2013

| Metode | Pilihan | Nilai $\lambda$ | RMSE Validasi 2013 | MAE Validasi 2013 | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ridge** | **`lambda.min`** | **0,18478498** | **102,9530** | **65,6869** | **Terpilih ($\lambda_{\text{final}}$)** |
| **Ridge** | `lambda.1se` | 2,15443469 | 104,1484 | 66,4976 | Pembanding |
| **LASSO** | **`lambda.min`** | **0,04641589** | **102,4994** | **65,3051** | **Terpilih ($\lambda_{\text{final}}$)** |
| **LASSO** | `lambda.1se` | 0,21544347 | 103,3526 | 66,1167 | Pembanding |

Nilai $\lambda_{\min}$ keduanya terletak nyaman di dalam interior grid (`berada di batas grid: FALSE`), mengonfirmasi cakupan rentang pencarian grid yang sangat tepat.

#### Komparasi Koefisien & Seleksi Fitur (Model Akhir 2010–2013)

| Variabel | Koefisien Ridge | Koefisien LASSO | Status LASSO | EDF GAM Berpenalti | Status GAM Berpenalti ($\text{EDF} > 0,5$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `(Intercept)` | 15,920520 | 12,651735 | – | 4,170428 (est.) | – |
| `PRES` | -0,011401 | -0,008196 | **Aktif** | 6,8528 | **Aktif** |
| `Iws` | -0,005687 | -0,005928 | **Aktif** | 13,9276 | **Aktif** |
| `Is` | 0,051685 | 0,001139 | **Aktif** | 5,1499 | **Aktif** |
| `Ir` | -0,036345 | -0,010860 | **Aktif** | 5,0092 | **Aktif** |
| `month` | -0,002084 | 0,000000 | Tersaring (linier) | 9,6084 | **Aktif** (siklik) |
| `hour` | -0,000140 | 0,000000 | Tersaring (linier) | 9,2168 | **Aktif** (siklik) |

Komparasi ini memperlihatkan kekuatan khas kedua paradigma: **LASSO** menyederhanakan model linear menjadi 4 prediktor cuaca murni paling dominan, sementara **GAM Berpenalti** menangkap sinyal siklik nonlinier `month` ($\text{EDF} = 9,61$) dan `hour` ($\text{EDF} = 9,22$) yang sangat signifikan secara statistik ($p < 2\times 10^{-16}$).

---

### 6.4 Ringkasan Kurva *Smooth* Model GAM

| Suku *Smooth* | GAM Standar (EDF) | GAM Berpenalti (EDF) | GAM Interaksi (EDF) | $p$-value |
| :--- | :---: | :---: | :---: | :---: |
| `s(PRES)` (*thin plate*) | 8,332 | 6,853 | 8,289 | $< 2 \times 10^{-16}$ |
| `s(Iws)` (*thin plate*, `k=20`) | 13,965 | 13,928 | 13,512 | $< 2 \times 10^{-16}$ |
| `s(Is)` (*thin plate*) | 5,683 | 5,150 | 5,912 | $< 2 \times 10^{-16}$ |
| `s(Ir)` (*thin plate*) | 5,552 | 5,009 | 5,643 | $< 2 \times 10^{-16}$ |
| `s(month)` (*cyclic*, `k=12`) | 9,603 | 9,608 | 9,616 | $< 2 \times 10^{-16}$ |
| `s(hour)` (*cyclic*, `k=24`) | 9,208 | 9,217 | 9,135 | $< 2 \times 10^{-16}$ |
| `ti(PRES, Iws)` (*tensor*, `k=5,5`) | – | – | **10,703** | $< 2 \times 10^{-16}$ |
| **Adjusted $R^2$ / Deviance Explained** | **0,278 / 27,9%** | **0,277 / 27,9%** | **0,294 / 29,6%** | Konvergen penuh |

---

### 6.5 Perbandingan Evaluasi Validasi 2013 & Uji Akhir 2014

Diurutkan berdasarkan **RMSE Uji 2014 terendah** pada skala asli ($\mu\text{g/m}^3$):

| Peringkat | Model | Kategori | RMSE Validasi 2013 | MAE Validasi 2013 | **RMSE Uji 2014** ↓ | **MAE Uji 2014** ↓ | Jml Variabel | EDF |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **`OLS_9`** | Pembanding Lengkap | **88,5832** | **55,5496** | **87,4142** | **54,4156** | 9 | 12,0000 |
| 2 | **`GAM_Interaksi`** | Pembanding Interaksi | 92,6229 | 60,4527 | **88,9857** | **58,5684** | 6 | 63,8093 |
| 3 | **`GAM`** | **Model Utama Terbaik** | 93,9270 | 61,0904 | **90,4163** | **59,5736** | 6 | 53,3441 |
| 4 | **`GAM_Penalti`** | Model Utama | 93,9340 | 61,1065 | **90,4434** | **59,5979** | 6 | 50,7646 |
| 5 | **`LASSO`** | Model Utama (Linear) | 102,4994 | 65,3051 | 97,0287 | 63,4495 | 4 | 5,0000 |
| 6 | **`OLS`** | Model Utama (Linear) | 102,6978 | 65,6796 | 97,1083 | 63,4719 | 6 | 7,0000 |
| 7 | **`Ridge`** | Model Utama (Linear) | 102,9530 | 65,6869 | 97,3567 | 63,5144 | 6 | 6,0501 |

**Kesimpulan Utama Evaluasi Prediksi:**
- **GAM Unggul Tegas di Antara 5 Model Utama:** Pada himpunan 6 prediktor yang identik, **GAM** mencatat RMSE uji **`90,4163`** dan MAE **`59,5736`** — memangkas RMSE sebesar **6,69 $\mu\text{g/m}^3$** dari OLS 6 prediktor (`97,1083`) serta menaikkan *Adjusted $R^2$* hampir dua kali lipat (`0,1548` → `0,278`).
- **GAM Berpenalti Sangat Efisien:** Mencapai performa hampir identik dengan GAM standar (`RMSE = 90,4434`) dengan kompleksitas efektif lebih ringkas (`EDF = 50,7646` vs `53,3441`).
- **Interaksi Tekanan–Angin Mempertajam Prediksi:** `GAM_Interaksi` mendorong peningkatan *Deviance explained* ke **`29,6%`** dan memperbaiki akurasi hingga RMSE **`88,9857`** serta MAE **`58,5684`**.
- **Patokan Lengkap & Linear Teramping:** `OLS_9` mencapai RMSE keseluruhan terbaik (**`87,4142`**, MAE **`54,4156`**, $R^2_{\text{adj}} = 0,4307$), menegaskan tingginya daya prediktif informasi suhu, titik embun, dan arah angin; sedangkan **LASSO** menjadi model linear 6-prediktor terakurat (`RMSE = 97,0287`) hanya dengan 4 prediktor aktif (`EDF = 5,0000`).

---

### 6.6 Keberhasilan Pengembangan GAM AR(1) pada Koreksi Autokorelasi

Estimasi dua tahap menghasilkan parameter autokorelasi $\hat{\rho} = 0,930297$ (144 rangkaian kontinu pada 2010–2012) dan $\hat{\rho} = 0,931795$ (179 rangkaian kontinu pada 2010–2013). Pemodelan `GAM_Penalti_AR1` melalui `mgcv::bam(..., method = "fREML", select = TRUE)` mencapai konvergensi penuh (`TRUE`), menyederhanakan kompleksitas efektif menjadi `EDF = 38,5864` (dari `50,7646`), serta menekan korelasi serial residual secara luar biasa:

| Residual Model | ACF Lag 1 Jam | ACF Lag 24 Jam | ACF Lag 168 Jam (1 Minggu) | Capaian Koreksi |
| :--- | :---: | :---: | :---: | :--- |
| **GAM Berpenalti (Sebelum AR(1))** | 0,931838 | 0,305897 | -0,020151 | Baseline |
| **GAM Berpenalti AR(1) Terkoreksi (`std.rsd`)** | **0,097302** | **0,030499** | **0,005601** | **ACF Lag-1 turun 89,6% (masuk zona `< 0,1`)** |

---

## 7. Keunggulan & Nilai Tambah Penelitian

- **Validasi Kronologis Anti-Kebocoran Waktu:** Mempertahankan urutan temporal penuh melalui *time-aware split* (2010–2012 / 2013 / 2014) serta *expanding-window* 10-fold CV untuk tuning regularisasi.
- **Penyaringan Prediktor Dua Lapis:** Menggabungkan uji multikolinearitas linear (`GVIF^(1/Df)`) dan uji *concurvity* nonlinier (`mgcv::concurvity`) sehingga himpunan prediktor inti sangat bersih dan stabil.
- **Spektrum Komparasi Lengkap:** Mengevaluasi secara adil 8 varian model lintas paradigma (parametrik, penalti $L_1$/$L_2$, *spline* aditif, interaksi tensor, penalti ganda `select = TRUE`, hingga koreksi serial `bam` AR(1)) pada skala asli $\mu\text{g/m}^3$.
- **Reproduksibilitas Penuh & Laporan Siap Baca:** Mengunci `set.seed(2026)`, menyertakan `sessionInfo()`, dan menyediakan versi HTML interaktif ([KODINGAN_TUBES_RNP_FINAL_FIX.html](./KODINGAN_TUBES_RNP_FINAL_FIX.html)) yang dapat langsung dinavigasi di browser.

---

## 8. Teknologi, Cara Menggunakan, & Referensi

### Dependensi Paket R (`R 4.3.2`)

```r
install.packages(c("ggplot2", "mgcv", "glmnet", "car", "lmtest", "knitr", "rmarkdown"))
```

### Cara Menggunakan

1. **Membaca laporan lengkap secara langsung:** Unduh dan buka [KODINGAN_TUBES_RNP_FINAL_FIX.html](./KODINGAN_TUBES_RNP_FINAL_FIX.html) menggunakan browser (Chrome, Edge, Firefox, dll.).
2. **Menjalankan ulang kode di RStudio:**
   - Unduh dataset UCI *Beijing PM2.5 Data* (`PRSA_data_2010.1.1-2014.12.31.csv`) dan letakkan pada folder yang sama dengan [KODINGAN_TUBES_RNP_FINAL_FIX.Rmd](./KODINGAN_TUBES_RNP_FINAL_FIX.Rmd).
   - Buka file `.Rmd` di RStudio, pastikan seluruh paket terpasang, lalu klik **Knit → Knit to HTML**.

### Referensi Utama

- UCI Machine Learning Repository — *Beijing PM2.5 Data* (2010–2014).
- James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning* (2nd ed., Chapters 6–7).
- Wood, S. N. (2017). *Generalized Additive Models: An Introduction with R* (2nd ed.).
- Dokumentasi resmi paket R `mgcv`: [GAM Selection](https://stat.ethz.ch/R-manual/R-devel/library/mgcv/help/gam.selection.html) & [`bam()`](https://stat.ethz.ch/R-manual/R-devel/library/mgcv/html/bam.html).
