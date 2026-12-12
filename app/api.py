import io
from typing import List
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import create_model
from core import FraudDetector

detector = FraudDetector()
Transaction = create_model("Transaction", **{c: (float, ...) for c in detector.features})

app = FastAPI(title="Fraud Detection API", version="1.0")


def to_result(row):
    return {
        "fraud_probability": float(row["fraud_probability"]),
        "is_fraud": bool(row["is_fraud"]),
        "label": row["label"],
        "threshold": detector.threshold,
    }


@app.get("/health")
def health():
    return {"status": "ok", "n_features": len(detector.features), "threshold": detector.threshold}


@app.post("/predict")
def predict(tx: Transaction):
    res = detector.predict(pd.DataFrame([tx.model_dump()]))
    return to_result(res.iloc[0])


@app.post("/predict/batch")
def predict_batch(txs: List[Transaction]):
    if not txs:
        raise HTTPException(400, "Daftar transaksi kosong")
    res = detector.predict(pd.DataFrame([t.model_dump() for t in txs]))
    return [to_result(r) for _, r in res.iterrows()]


@app.post("/predict/csv")
async def predict_csv(file: UploadFile = File(...)):
    try:
        df = pd.read_csv(io.BytesIO(await file.read()))
        res = detector.predict(df)
    except Exception as e:
        raise HTTPException(400, str(e))
    n_fraud = int(res["is_fraud"].sum())
    return {
        "n_transactions": len(res),
        "n_fraud": n_fraud,
        "fraud_rate": n_fraud / len(res),
        "threshold": detector.threshold,
        "results": [to_result(r) | {"row": int(i)} for i, r in res.iterrows()],
    }
