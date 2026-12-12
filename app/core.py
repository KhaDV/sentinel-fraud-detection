import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"


class FraudDetector:
    def __init__(self, model_dir=MODEL_DIR):
        model_dir = Path(model_dir)
        with open(model_dir / "feature_columns.json") as f:
            self.features = json.load(f)
        with open(model_dir / "threshold.json") as f:
            self.threshold = float(json.load(f)["threshold"])
        self.scaler = joblib.load(model_dir / "scaler.joblib")
        self.session = ort.InferenceSession(str(model_dir / "fraud_model.onnx"), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def validate(self, df):
        missing = [c for c in self.features if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        x = df[self.features]
        if not all(pd.api.types.is_numeric_dtype(t) for t in x.dtypes):
            x = x.apply(pd.to_numeric, errors="coerce")
        if x.isna().any().any():
            raise ValueError("Feature columns contain empty or non-numeric values")
        return x

    def scale(self, df):
        x = self.validate(df).to_numpy(dtype=np.float64)
        return ((x - self.scaler.center_) / self.scaler.scale_).astype(np.float32)

    def predict_proba(self, df):
        out = self.session.run(None, {self.input_name: self.scale(df)})
        probs = out[1]
        if isinstance(probs, list):  # ZipMap output: one {label: probability} dict per row
            return np.array([p[1] for p in probs], dtype=float)
        return probs[:, 1].astype(float)

    def predict(self, df, threshold=None):
        thr = self.threshold if threshold is None else float(threshold)
        p = self.predict_proba(df)
        flag = (p >= thr).astype(int)
        return df.assign(fraud_probability=p, is_fraud=flag, label=np.where(flag == 1, "FRAUD", "NORMAL"))
