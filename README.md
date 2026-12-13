# Aplikasi Deteksi Fraud (PIC-3)

Jalankan dari root proyek (folder yang berisi `app/`, `data/`, `models/`).

    python -m pip install -r requirements-app.txt

Dashboard web:

    streamlit run app/dashboard.py

API (docs interaktif di http://localhost:8000/docs):

    cd app
    python -m uvicorn api:app --port 8000

CLI:

    python app/cli.py predict data/consistency_samples.csv
    python app/cli.py check
    python app/cli.py check --api-url http://localhost:8000
    python app/cli.py benchmark

Format input: CSV dengan kolom `Time`, `V1`..`V28`, `Amount` (kolom `Class` opsional).

## Struktur folder

    aplikasi_pic3/
    ├── app/        core.py, dashboard.py, api.py, cli.py
    ├── models/     feature_columns.json, threshold.json, scaler.joblib,
    │               fraud_model.onnx, best_model.joblib, onnx_info.json, metrics.json
    ├── data/       consistency_samples.csv
    └── docs/       figures/ (grafik); benchmark.csv dibuat oleh `cli.py benchmark`

Catatan: `docs/benchmark.csv` sudah disertakan; jalankan `python app/cli.py benchmark` untuk memperbaruinya di mesin sendiri.
(tab benchmark di dashboard akan kosong sebelum itu).
