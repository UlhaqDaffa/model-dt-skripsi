# Decision Tree API - Sistem Pakar Rekomendasi Topik Penelitian

API untuk prediksi area riset berdasarkan nilai mata kuliah menggunakan Decision Tree (CART algorithm).

## Struktur Proyek

```
├── app/
│   ├── main.py           # FastAPI entry point, model loading, dan endpoints
│   ├── rateLimit.py      # Custom middleware untuk API rate limiting
│   └── validation.py     # Pydantic models untuk input/output validation
├── data/
│   └── training_data.csv # CSV file (comma separated) dengan data training
├── models/
│   ├── metrics/          # Folder untuk menyimpan evaluation metrics
│   └── saved/            # Folder untuk menyimpan model (.pkl)
├── notebooks/
│   └── eda.ipynb         # Jupyter notebook untuk EDA dan testing
├── src/
│   ├── config.py         # Konfigurasi (paths, hyperparameters, constants)
│   ├── dataLoader.py     # Logic untuk load CSV dan split data
│   ├── evaluate.py       # Logic untuk calculate accuracy, precision, recall
│   ├── preprocessing.py  # Label encoding untuk target variable
│   └── train.py          # Main training script
├── requirements.txt      # Dependencies
└── README.md             # Dokumentasi
```

## Instalasi

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Pastikan direktori yang diperlukan ada (akan dibuat otomatis):
- `data/` - untuk training data
- `models/saved/` - untuk model yang sudah dilatih
- `models/metrics/` - untuk evaluation metrics

3. Train model terlebih dahulu:
```bash
python src/train.py
```

Model akan disimpan di `models/saved/decision_tree_model.pkl` dan metrics di `models/metrics/`.

4. Jalankan API:
```bash
python app/main.py
```

Atau menggunakan uvicorn langsung:
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8001 --reload
```

API akan berjalan di `http://localhost:8001`

## Training Model

Untuk melatih model, jalankan:

```bash
python src/train.py
```

Script ini akan:
1. Load data dari `data/training_data.csv`
2. Split data menjadi train/test (80/20)
3. Preprocess data (label encoding)
4. Train Decision Tree model
5. Evaluate model dan save metrics
6. Save model dan label encoder

Metrics yang disimpan:
- `models/metrics/accuracy.txt` - Accuracy score
- `models/metrics/confusion_matrix.txt` - Confusion matrix
- `models/metrics/classification_report.txt` - Classification report

## Endpoints

### GET `/api/health`
Health check endpoint untuk memastikan API berjalan.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

### POST `/api/predict`
Prediksi area riset berdasarkan nilai mata kuliah (skala 1-5).

**Request Body:**
```json
{
  "algoritma": 4,
  "pemrograman": 5,
  "basis_data": 4,
  "kecerdasan_buatan": 3
}
```

**Response:**
```json
{
  "kode_area": "RPL",
  "confidence": 0.85
}
```

**Catatan:** Semua nilai harus dalam skala 1-5 (integer).

### POST `/api/train`
Retrain model dengan data terbaru. Endpoint ini bisa digunakan oleh admin.

**Response:**
```json
{
  "status": "success",
  "message": "Model berhasil dilatih ulang",
  "model_path": "models/saved/decision_tree_model.pkl",
  "metrics": {
    "accuracy": 0.85,
    "precision_macro": 0.82,
    "recall_macro": 0.80,
    "f1_macro": 0.81
  }
}
```

## Data Training

File `data/training_data.csv` berisi data historis untuk training model. Format:

```csv
nilai_algoritma_struktur_data,nilai_pemrograman,nilai_basis_data,nilai_kecerdasan_buatan,kode_area_riset
4,5,5,3,PENG
3,5,4,3,JAR
5,4,5,4,DATA
...
```

**Kolom:**
- `nilai_algoritma_struktur_data`: Nilai Data Structures & Algorithms (1-5)
- `nilai_pemrograman`: Nilai Programming (1-5)
- `nilai_basis_data`: Nilai Databases (1-5)
- `nilai_kecerdasan_buatan`: Nilai Artificial Intelligence (1-5)
- `kode_area_riset`: Kode area riset (AI, DATA, NLP, RPL, PENG, GRAF, HCI, JAR, IOT)

**Catatan:** Semua nilai harus dalam skala 1-5.

## Model

Model menggunakan scikit-learn `DecisionTreeClassifier` dengan:
- Algorithm: CART (Gini impurity)
- Max depth: 10
- Min samples split: 5
- Min samples leaf: 2
- Random state: 42

Model disimpan di `models/saved/decision_tree_model.pkl` dan akan otomatis di-load saat API start.

## Rate Limiting

API memiliki rate limiting default: **100 requests per minute per IP**.

Rate limiting dapat dikonfigurasi melalui environment variable:
```bash
export RATE_LIMIT_PER_MINUTE=200
```

Jika rate limit terlampaui, API akan mengembalikan status code `429 Too Many Requests`.

## Integrasi dengan Laravel

Set URL API di file `.env` Laravel:
```
DECISION_TREE_API_URL=http://localhost:8001
```

Laravel akan memanggil endpoint `/api/predict` dengan data nilai mata kuliah (skala 1-5).

**Contoh request dari Laravel:**
```json
POST http://localhost:8001/api/predict
Content-Type: application/json

{
  "algoritma": 4,
  "pemrograman": 5,
  "basis_data": 4,
  "kecerdasan_buatan": 3
}
```

## Development

Untuk development, jalankan dengan auto-reload:
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8001
```

Atau gunakan script Python:
```bash
python app/main.py
```

## EDA Notebook

Untuk exploratory data analysis, buka notebook:
```bash
jupyter notebook notebooks/eda.ipynb
```

Notebook ini berisi:
- Data quality checks
- Class distribution analysis
- Feature distributions
- Feature correlations
- Preliminary model testing

## Production

Untuk production, gunakan gunicorn atau proses manager seperti systemd/supervisor:
```bash
gunicorn app.main:app -w 4 -k uvicorn.workers.UvicornWorker -b 0.0.0.0:8001
```

**Rekomendasi Production:**
- Gunakan reverse proxy (nginx) di depan API
- Setup monitoring dan logging
- Konfigurasi CORS dengan origins yang spesifik
- Gunakan environment variables untuk konfigurasi sensitif
- Setup backup untuk model files

## Troubleshooting

**Model tidak ter-load:**
- Pastikan model sudah di-train: `python src/train.py`
- Cek apakah file `models/saved/decision_tree_model.pkl` ada
- Cek logs untuk error messages

**Rate limit error:**
- Tunggu 1 menit atau kurangi jumlah request
- Atau tingkatkan `RATE_LIMIT_PER_MINUTE` di environment

**Prediction error:**
- Pastikan semua nilai dalam range 1-5
- Pastikan semua field ada (algoritma, pemrograman, basis_data, kecerdasan_buatan)
