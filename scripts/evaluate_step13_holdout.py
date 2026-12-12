"""Compare freshly trained Step 13 checkpoints on official FD001 test engines."""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aeris.data.cmapss import load_cmapss
from aeris.evaluation.metrics import mean_absolute_error, phm_score, root_mean_squared_error
from aeris.models.temporal import GRURegressor, LSTMRegressor, TransformerRegressor
from aeris.preprocessing.labels import add_rul_labels
from aeris.preprocessing.normalization import fit_sensor_scaler, transform_sensor_data
from aeris.preprocessing.windows import create_sequences
from aeris.step13 import file_hash


def prepare_holdout(raw_dir, processed_dir):
    dataset = load_cmapss(raw_dir, "FD001")
    metadata = json.loads((processed_dir / "metadata.json").read_text())
    features = metadata["feature_columns"]
    window = metadata["window_size"]
    train_ids = set(metadata["train_engines"])
    validation_ids = set(metadata["validation_engines"])
    if train_ids & validation_ids or train_ids | validation_ids != set(dataset.train.engine_id):
        raise ValueError("Expected disjoint train and validation engine assignments covering FD001.")

    train = dataset.train[dataset.train.engine_id.isin(train_ids)]
    scaler = fit_sensor_scaler(train, features)
    for split, ids in (("train", train_ids), ("validation", validation_ids)):
        rows = dataset.train[dataset.train.engine_id.isin(ids)]
        scaled = transform_sensor_data(add_rul_labels(rows), features, scaler)
        windows, labels, _ = create_sequences(scaled, features, "rul", window)
        np.testing.assert_allclose(windows, np.load(processed_dir / f"X_{split}.npy"), rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(labels, np.load(processed_dir / f"y_{split}.npy"))

    scaled_test = transform_sensor_data(dataset.test, features, scaler)
    windows, labels, engines, excluded = [], [], [], []
    for (engine, rows), label in zip(scaled_test.groupby("engine_id", sort=True), dataset.rul, strict=True):
        if len(rows) < window:
            excluded.append(int(engine))
            continue
        windows.append(rows.sort_values("cycle")[features].tail(window).to_numpy(dtype=np.float32))
        labels.append(label)
        engines.append(int(engine))
    return np.stack(windows), np.asarray(labels), engines, excluded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "build/step13-recheck")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed/cmapss_fd001")
    args = parser.parse_args()
    windows, labels, engines, excluded = prepare_holdout(args.raw_dir, args.processed_dir)
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the GPU resource comparison.")
    configs = {
        "Transformer": (TransformerRegressor(), "transformer/models/transformer_gpu.pt"),
        "LSTM": (LSTMRegressor(hidden_size=64, num_layers=1), "recurrent/models/lstm.pt"),
        "GRU": (GRURegressor(hidden_size=64, num_layers=1), "recurrent/models/gru.pt"),
    }
    records = {}
    predictions = {"engine": engines, "actual_rul": labels}
    for name, (model, relative_checkpoint) in configs.items():
        checkpoint = args.run_dir / relative_checkpoint
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        model.to(device).eval()
        inputs = torch.from_numpy(windows)
        latencies = []
        with torch.inference_mode():
            for batch in inputs[:3]:
                model(batch.unsqueeze(0).to(device)).cpu()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            values = []
            for batch in inputs:
                torch.cuda.synchronize()
                start = time.perf_counter()
                prediction = model(batch.unsqueeze(0).to(device)).cpu()
                torch.cuda.synchronize()
                latencies.append(1000 * (time.perf_counter() - start))
                values.append(float(prediction.item()))
        predictions[name] = values
        records[name] = {
            "mae": mean_absolute_error(labels, values),
            "rmse": root_mean_squared_error(labels, values),
            "phm": phm_score(labels, values),
            "parameters": sum(p.numel() for p in model.parameters()),
            "median_batch_one_ms": statistics.median(latencies),
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "checkpoint_sha256": file_hash(checkpoint),
        }
        model.cpu()
    result = {
        "device": torch.cuda.get_device_name(),
        "pytorch": torch.__version__,
        "engine_count": len(engines),
        "short_engines_excluded": excluded,
        "raw_sha256": {name: file_hash(args.raw_dir / name) for name in ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt")},
        "results": records,
    }
    pd.DataFrame(predictions).to_csv(args.run_dir / "holdout_predictions.csv", index=False)
    (args.run_dir / "holdout_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
