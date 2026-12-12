"""Select a compact FD001 Transformer on development engines and evaluate frozen models."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from evaluate_step13_holdout import ROOT, prepare_holdout
from aeris.evaluation.benchmark import load_ml_ready_dataset
from aeris.evaluation.metrics import mean_absolute_error, phm_score, root_mean_squared_error
from aeris.models.temporal import TransformerRegressor
from aeris.training.datasets import TemporalDataset
from aeris.training.trainer import Trainer, seed_everything, select_device


def fit(candidate, cap, seed, arrays, directory):
    x, y, xv, yv = arrays
    seed_everything(seed)
    device = select_device()
    config = dict(d_model=48, nhead=4, num_layers=2, dim_feedforward=96,
                  pooling_stride=candidate, output_scale=100.0)
    model = TransformerRegressor(**config).to(device)
    path = directory / f"stride{candidate}_cap{cap}_seed{seed}.pt"
    trainer = Trainer(model, torch.optim.AdamW(model.parameters(), lr=0.0005),
                      torch.nn.L1Loss(), device, path, patience=8)
    train = DataLoader(TemporalDataset(x, np.minimum(y, cap)), batch_size=128, shuffle=True,
                       generator=torch.Generator().manual_seed(seed))
    # Each validation engine contributes the same number of truncated trajectories.
    starts = np.r_[0, np.flatnonzero(yv[:-1] == 0) + 1]
    stops = np.r_[starts[1:], len(yv)]
    indices = np.concatenate([np.linspace(a, b-1, 21).round().astype(int)
                              for a, b in zip(starts, stops)])
    valid = DataLoader(TemporalDataset(xv[indices], yv[indices]), batch_size=256)
    history = trainer.fit(train, valid, epochs=60)
    result = dict(config=config, seed=seed, cap=cap, checkpoint=path.name,
                  validation_mae=history["best_validation_loss"], history=history)
    print(path.name, result["validation_mae"], flush=True)
    return result


def main():
    directory = ROOT / "reports/experiments/step14_transformer"
    directory.mkdir(parents=True, exist_ok=True)
    data = ROOT / "data/processed/cmapss_fd001"
    arrays = load_ml_ready_dataset(data)
    candidates = [fit(stride, cap, 42, arrays, directory) for stride, cap in
                  ((3, 125), (5, 150), (5, 200))]
    best = min(candidates, key=lambda run: run["validation_mae"])
    selected = [best] + [fit(best["config"]["pooling_stride"], best["cap"], seed, arrays, directory)
                         for seed in (43, 44)]
    manifest = dict(candidates=candidates, selected=selected)
    (directory / "training.json").write_text(json.dumps(manifest, indent=2))
    x, y, ids, excluded = prepare_holdout(ROOT / "data/raw", data)
    assert len(ids) == 100 and not excluded
    predictions = pd.DataFrame(dict(engine=ids, actual_rul=y))
    device = select_device()
    for run in selected:
        model = TransformerRegressor(**run["config"]).to(device)
        model.load_state_dict(torch.load(directory / run["checkpoint"], weights_only=True, map_location=device))
        model.eval()
        with torch.inference_mode():
            predictions[str(run["seed"])] = model(torch.from_numpy(x).to(device)).cpu().numpy()
    predictions["ensemble"] = predictions[["42", "43", "44"]].mean(axis=1)
    predictions.to_csv(directory / "predictions.csv", index=False)
    scores = {key: dict(mae=mean_absolute_error(y, predictions[key]),
                        rmse=root_mean_squared_error(y, predictions[key]),
                        phm=phm_score(y, predictions[key])) for key in ("42", "43", "44", "ensemble")}
    (directory / "metrics.json").write_text(json.dumps(scores, indent=2))
    print(scores)


if __name__ == "__main__":
    main()
