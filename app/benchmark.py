"""Benchmark inference speed, throughput, size, and consistency: joblib vs ONNX."""

import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from core import FraudDetector, MODEL_DIR, ROOT  # noqa: E402


def find_joblib_model(model_dir: Path) -> Path:
    """Locate the trained classifier .joblib/.pkl file (excluding scaler)."""
    preferred = ["fraud_model.joblib", "model.joblib", "best_model.joblib", "xgb_model.joblib"]
    for name in preferred:
        p = model_dir / name
        if p.exists():
            return p

    candidates = [
        p for p in sorted(model_dir.glob("*.joblib")) + sorted(model_dir.glob("*.pkl"))
        if "scaler" not in p.stem.lower()
    ]
    if not candidates:
        existing = [p.name for p in sorted(model_dir.iterdir())]
        raise FileNotFoundError(
            f"Tidak ditemukan file model .joblib/.pkl di {model_dir}. "
            f"File yang ada: {existing}. Simpan model terlatih (mis. fraud_model.joblib) ke folder models/."
        )
    return candidates[0]


def make_batch(x: np.ndarray, size: int) -> np.ndarray:
    """Tile or slice feature matrix to exact batch size."""
    if len(x) >= size:
        return np.ascontiguousarray(x[:size], dtype=np.float32)
    reps = int(np.ceil(size / len(x)))
    return np.ascontiguousarray(np.tile(x, (reps, 1))[:size], dtype=np.float32)


def measure_ms(fn, x: np.ndarray, warmup: int, repeats: int) -> float:
    """Run warmup and return median inference latency in milliseconds."""
    for _ in range(warmup):
        fn(x)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(x)
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def main():
    parser = argparse.ArgumentParser(description="Benchmark joblib vs ONNX fraud detection model")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "consistency_samples.csv", help="Path to CSV input")
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "benchmark.csv", help="Output CSV path")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup iterations per batch")
    parser.add_argument("--repeats", type=int, default=50, help="Timed iterations per batch")
    args = parser.parse_args()

    if not args.data.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {args.data}")

    det = FraudDetector(MODEL_DIR)
    joblib_path = find_joblib_model(MODEL_DIR)
    onnx_path = MODEL_DIR / "fraud_model.onnx"
    jb_model = joblib.load(joblib_path)

    df = pd.read_csv(args.data)
    x_base = det.scale(df)

    def run_joblib(x: np.ndarray) -> np.ndarray:
        if hasattr(jb_model, "predict_proba"):
            return jb_model.predict_proba(x)[:, 1]
        return jb_model.predict(x)

    def run_onnx(x: np.ndarray) -> np.ndarray:
        return det.session.run(None, {det.input_name: x})[1][:, 1]

    # Verifikasi konsistensi prediksi antara joblib dan ONNX
    p_jb = np.asarray(run_joblib(x_base), dtype=np.float64)
    p_ox = np.asarray(run_onnx(x_base), dtype=np.float64)
    max_diff = float(np.max(np.abs(p_jb - p_ox)))

    x_1 = make_batch(x_base, 1)
    x_1k = make_batch(x_base, 1_000)
    x_10k = make_batch(x_base, 10_000)

    jb_1 = measure_ms(run_joblib, x_1, args.warmup, args.repeats)
    ox_1 = measure_ms(run_onnx, x_1, args.warmup, args.repeats)

    jb_1k = measure_ms(run_joblib, x_1k, args.warmup, args.repeats)
    ox_1k = measure_ms(run_onnx, x_1k, args.warmup, args.repeats)

    repeats_10k = max(10, args.repeats // 2)
    jb_10k = measure_ms(run_joblib, x_10k, max(3, args.warmup // 2), repeats_10k)
    ox_10k = measure_ms(run_onnx, x_10k, max(3, args.warmup // 2), repeats_10k)

    results = pd.DataFrame(
        {
            "1 row (ms)": [jb_1, ox_1],
            "1,000 rows (ms)": [jb_1k, ox_1k],
            "10,000 rows (ms)": [jb_10k, ox_10k],
            "Throughput (rows/s)": [10_000.0 / (jb_10k / 1000.0), 10_000.0 / (ox_10k / 1000.0)],
            "Model size (MB)": [joblib_path.stat().st_size / (1024 * 1024), onnx_path.stat().st_size / (1024 * 1024)],
        },
        index=["joblib", "ONNX"],
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output)

    print(f"Model joblib : {joblib_path.name}")
    print(f"Model ONNX   : {onnx_path.name}")
    print(f"Max prob diff: {max_diff:.2e}")
    print(f"Saved to     : {args.output}\n")
    print(results.to_string(float_format=lambda v: f"{v:,.3f}"))


if __name__ == "__main__":
    main()
