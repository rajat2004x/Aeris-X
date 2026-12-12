"""Dataset-specific Transformer selection and matched FD001-FD004 evaluation."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from evaluate_step13_holdout import ROOT
from aeris.data.cmapss import load_cmapss
from aeris.evaluation.metrics import mean_absolute_error, phm_score, root_mean_squared_error
from aeris.models.temporal import TransformerRegressor
from aeris.training.datasets import TemporalDataset
from aeris.training.trainer import Trainer, seed_everything, select_device

FEATURES = json.loads((ROOT / "notebooks/data/processed/cmapss_fd001/metadata.json").read_text())["feature_columns"]
SETTINGS = ["setting_1", "setting_2", "setting_3"]
PROFILES = {"baseline": (False, 200), "condition_age_125": (True, 125), "condition_age_170": (True, 170)}
OUT = ROOT / "reports/experiments/step14_four_datasets"


def regimes(frame, transform):
    scaler, clusters = transform
    if clusters is None:
        return np.zeros(len(frame), dtype=int)
    return clusters.predict(scaler.transform(frame[SETTINGS]))


def prepare(train, multi, enhanced):
    setting_scaler = StandardScaler().fit(train[SETTINGS])
    clusters = None
    if multi and enhanced:
        clusters = KMeans(n_clusters=6, n_init=10, random_state=42).fit(setting_scaler.transform(train[SETTINGS]))
    transform = setting_scaler, clusters
    labels = regimes(train, transform)
    scalers = {int(k): StandardScaler().fit(train.loc[labels == k, FEATURES]) for k in np.unique(labels)}
    return transform, scalers


def windows(frame, preprocessing, enhanced, split):
    transform, scalers = preprocessing
    frame = frame.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    labels = regimes(frame, transform)
    values = np.empty((len(frame), len(FEATURES)), dtype=np.float32)
    for k in np.unique(labels):
        mask = labels == k
        values[mask] = scalers[k].transform(frame.loc[mask, FEATURES])
    if enhanced:
        values = np.column_stack([values, frame.cycle.to_numpy(dtype=np.float32) / 100])
    x, y, owners = [], [], []
    for engine, group in frame.groupby("engine_id", sort=True):
        trajectory = values[group.index]
        length = len(trajectory)
        if split == "test":
            ends = [length]
        elif split == "train":
            ends = np.unique(np.r_[np.arange(30, length + 1, 4), length])
        else:
            ends = np.unique(np.linspace(min(30, length), length, 21).round().astype(int))
        for end in ends:
            window = trajectory[max(0, end-30):end]
            if len(window) < 30:
                window = np.pad(window, ((30-len(window), 0), (0, 0)), mode="edge")
            x.append(window)
            y.append(length-end)
            owners.append(int(engine))
    return np.stack(x), np.asarray(y, dtype=np.float32), owners


def fit(directory, profile, seed, train, valid):
    x, y, _ = train
    xv, yv, _ = valid
    seed_everything(seed)
    device = select_device()
    config = dict(input_size=x.shape[-1], d_model=48, nhead=4, num_layers=2,
                  dim_feedforward=96, pooling_stride=5, output_scale=100.0)
    model = TransformerRegressor(**config).to(device)
    path = directory / f"{profile}_{seed}.pt"
    trainer = Trainer(model, torch.optim.AdamW(model.parameters(), lr=0.0005), torch.nn.L1Loss(), device, path, patience=6)
    loader = DataLoader(TemporalDataset(x, np.minimum(y, PROFILES[profile][1])), batch_size=128,
                        shuffle=True, generator=torch.Generator().manual_seed(seed))
    history = trainer.fit(loader, DataLoader(TemporalDataset(xv, yv), batch_size=256), epochs=35)
    print(directory.name, profile, seed, round(history["best_validation_loss"], 3), flush=True)
    return dict(profile=profile, seed=seed, config=config, checkpoint=path.name, history=history)


def evaluate(name):
    data = load_cmapss(ROOT / "data/raw", name)
    directory = OUT / name
    directory.mkdir(parents=True, exist_ok=True)
    ids = np.random.default_rng(42).permutation(sorted(data.train.engine_id.unique()))
    dev_ids = ids[:round(0.2*len(ids))]
    train = data.train[~data.train.engine_id.isin(dev_ids)]
    dev = data.train[data.train.engine_id.isin(dev_ids)]
    prepared, preprocessors = {}, {}
    for enhanced in (False, True):
        prep = prepare(train, name in ("FD002", "FD004"), enhanced)
        preprocessors[enhanced] = prep
        prepared[enhanced] = windows(train, prep, enhanced, "train"), windows(dev, prep, enhanced, "dev")
        joblib.dump(prep, directory / f"preprocessing_{int(enhanced)}.joblib")
    runs = [fit(directory, key, 42, *prepared[enhanced]) for key, (enhanced, _) in PROFILES.items()]
    selected = min(runs, key=lambda row: row["history"]["best_validation_loss"])["profile"]
    finalists = list(dict.fromkeys(["baseline", selected]))
    for profile in finalists:
        for seed in (43, 44):
            runs.append(fit(directory, profile, seed, *prepared[PROFILES[profile][0]]))
    manifest = dict(dataset=name, development_engines=dev_ids.tolist(), training_engines=sorted(map(int, train.engine_id.unique())),
                    features=FEATURES, profiles=PROFILES, selected=selected, runs=runs)
    (directory/"training.json").write_text(json.dumps(manifest, indent=2))
    predictions = pd.DataFrame({"engine": sorted(data.test.engine_id.unique()), "actual_rul": data.rul})
    summary = []
    for profile in finalists:
        enhanced = PROFILES[profile][0]
        x, _, engines = windows(data.test, preprocessors[enhanced], enhanced, "test")
        np.testing.assert_array_equal(engines, predictions.engine)
        cols = []
        for run in (r for r in runs if r["profile"] == profile):
            model = TransformerRegressor(**run["config"]).to(select_device())
            model.load_state_dict(torch.load(directory/run["checkpoint"], weights_only=True, map_location=select_device()))
            model.eval()
            col = f"{profile}_{run['seed']}"
            with torch.inference_mode():
                predictions[col] = model(torch.from_numpy(x).to(select_device())).cpu().numpy()
            cols.append(col)
        pred = predictions[cols].mean(axis=1)
        predictions[profile] = pred
        summary.append(dict(dataset=name, profile=profile, selected=profile==selected, engines=len(x),
                            mae=mean_absolute_error(data.rul,pred), rmse=root_mean_squared_error(data.rul,pred),
                            phm=phm_score(data.rul,pred)))
    predictions.to_csv(directory/"predictions.csv", index=False)
    print(summary, flush=True)
    return summary


if __name__ == "__main__":
    records = []
    for dataset in ("FD001", "FD002", "FD003", "FD004"):
        records.extend(evaluate(dataset))
        pd.DataFrame(records).to_csv(OUT/"comparison.csv", index=False)
