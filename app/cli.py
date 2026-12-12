import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
from core import FraudDetector, MODEL_DIR, ROOT

DOCS = ROOT / "docs"


def cmd_predict(a):
    det = FraudDetector()
    df = pd.read_csv(a.input)
    res = det.predict(df, a.threshold)
    out = Path(a.output) if a.output else Path(a.input).with_name(Path(a.input).stem + "_hasil.csv")
    res.to_csv(out, index=False)
    n = int(res["is_fraud"].sum())
    thr = det.threshold if a.threshold is None else a.threshold
    print(f"{len(res)} transaksi | {n} terdeteksi fraud ({n / len(res):.2%}) | threshold {thr:.3f}")
    cols = [c for c in ["Time", "Amount", "Class"] if c in res.columns] + ["fraud_probability", "label"]
    print(res.sort_values("fraud_probability", ascending=False).head(a.top)[cols].to_string())
    print(f"Hasil lengkap: {out}")


def api_probs(url, df, det):
    body = json.dumps(df[det.features].to_dict("records")).encode()
    req = urllib.request.Request(url.rstrip("/") + "/predict/batch", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return np.array([x["fraud_probability"] for x in json.load(r)])


def cmd_check(a):
    det = FraudDetector()
    df = pd.read_csv(a.input or ROOT / "data" / "consistency_samples.csv")
    ref = joblib.load(MODEL_DIR / "best_model.joblib")
    p_ref = ref.predict_proba(det.scale(df))[:, 1]
    xs = det.validate(df)
    print(f"scaling numpy vs sklearn | selisih maks {float(np.max(np.abs(det.scale(df) - det.scaler.transform(xs).astype(np.float32)))):.2e}")
    cols = {"joblib": p_ref, "onnx": det.predict_proba(df)}
    if a.api_url:
        cols["api"] = api_probs(a.api_url, df, det)
    tab = pd.DataFrame(cols)
    if "Class" in df.columns:
        tab.insert(0, "Class", df["Class"].values)
    ok = True
    for k, v in cols.items():
        if k == "joblib":
            continue
        diff = float(np.max(np.abs(v - p_ref)))
        same = bool(np.all((v >= det.threshold) == (p_ref >= det.threshold)))
        ok &= diff < 1e-5 and same
        print(f"{k:6s} vs joblib | selisih maks {diff:.2e} | label identik: {same}")
    pred = (tab["onnx"] >= det.threshold).astype(int)
    if "Class" in tab:
        print(f"Akurasi terhadap label asli: {(pred == tab['Class']).mean():.0%} ({int((pred == tab['Class']).sum())}/{len(tab)})")
    DOCS.mkdir(exist_ok=True)
    tab.round(6).to_csv(DOCS / "consistency_check.csv", index=False)
    print("HASIL:", "LULUS" if ok else "GAGAL", "| tersimpan di docs/consistency_check.csv")


def rss_mb(kind):
    mp, sp = MODEL_DIR / "best_model.joblib", MODEL_DIR / "scaler.joblib"
    op = MODEL_DIR / "fraud_model.onnx"
    code = {
        "joblib": f"import warnings;warnings.filterwarnings('ignore');import psutil,joblib,numpy as np;m=joblib.load(r'{mp}');s=joblib.load(r'{sp}');m.predict_proba(s.transform(np.zeros((1,30),dtype=np.float32)));print(psutil.Process().memory_info().rss/1048576)",
        "onnx": f"import warnings;warnings.filterwarnings('ignore');import psutil,joblib,numpy as np,onnxruntime as o;s=joblib.load(r'{sp}');e=o.InferenceSession(r'{op}',providers=['CPUExecutionProvider']);e.run(None,{{e.get_inputs()[0].name:s.transform(np.zeros((1,30),dtype=np.float32)).astype(np.float32)}});print(psutil.Process().memory_info().rss/1048576)",
    }[kind]
    return float(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip().splitlines()[-1])


def timeit(fn, n):
    for _ in range(20):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(ts)), float(np.percentile(ts, 95))


def cmd_benchmark(a):
    det = FraudDetector()
    ref = joblib.load(MODEL_DIR / "best_model.joblib")
    df = pd.read_csv(a.input or ROOT / "data" / "consistency_samples.csv")
    one = df.iloc[[0]]
    big = pd.concat([df] * (a.batch // len(df) + 1)).iloc[: a.batch].reset_index(drop=True)
    jl = lambda d: ref.predict_proba(det.scale(d))[:, 1]
    xs1 = det.scale(one)
    raw = {"joblib": lambda: ref.predict_proba(xs1), "onnx": lambda: det.session.run(None, {det.input_name: xs1})}
    rows = {}
    for name, fn, path, kind in [("joblib", jl, "best_model.joblib", "joblib"), ("onnx", det.predict_proba, "fraud_model.onnx", "onnx")]:
        mean, p95 = timeit(lambda: fn(one), a.n)
        model_only, _ = timeit(raw[name], a.n)
        t0 = time.perf_counter()
        fn(big)
        thr = len(big) / (time.perf_counter() - t0)
        rows[name] = {
            "ukuran_model_KB": (MODEL_DIR / path).stat().st_size / 1024,
            "latensi_model_saja_ms": model_only,
            "latensi_end_to_end_ms": mean,
            "latensi_end_to_end_p95_ms": p95,
            f"throughput_baris_per_detik_batch{a.batch}": thr,
            "RAM_proses_MB": rss_mb(kind),
        }
    out = pd.DataFrame(rows).T.round(3)
    DOCS.mkdir(exist_ok=True)
    out.to_csv(DOCS / "benchmark.csv")
    print(out.T.to_string())
    print("Tersimpan di docs/benchmark.csv")


def main():
    p = argparse.ArgumentParser(description="Fraud Detection CLI")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("predict", help="Prediksi dari file CSV")
    s.add_argument("input")
    s.add_argument("-o", "--output")
    s.add_argument("-t", "--threshold", type=float)
    s.add_argument("--top", type=int, default=10)
    s.set_defaults(fn=cmd_predict)
    s = sub.add_parser("check", help="Uji konsistensi joblib vs ONNX (vs API)")
    s.add_argument("-i", "--input")
    s.add_argument("--api-url")
    s.set_defaults(fn=cmd_check)
    s = sub.add_parser("benchmark", help="Benchmark joblib vs ONNX")
    s.add_argument("-i", "--input")
    s.add_argument("-n", type=int, default=1000)
    s.add_argument("--batch", type=int, default=10000)
    s.set_defaults(fn=cmd_benchmark)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
