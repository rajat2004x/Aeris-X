"""Train causal history Transformers and select by simulated truncations on reserved engines."""
import json

import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from run_step14_four_datasets import (
    ROOT, FEATURES, prepare, regimes, load_cmapss, TransformerRegressor,
    TemporalDataset, Trainer, seed_everything, select_device, mean_absolute_error,
    root_mean_squared_error, phm_score,
)

OUTPUT = ROOT / "reports/experiments/step14_history"
CONFIG = dict(input_size=4 * len(FEATURES) + 1, d_model=48, nhead=4, num_layers=2,
              dim_feedforward=96, pooling_stride=1, max_length=8, output_scale=100.0)
CUTOFFS = (125, 150, 170)


def samples(frame, prep, split):
    frame = frame.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    transform, scalers = prep
    condition = regimes(frame, transform)
    raw = np.empty((len(frame), len(FEATURES)), dtype=np.float32)
    for k in np.unique(condition):
        mask = condition == k
        raw[mask] = scalers[k].transform(frame.loc[mask, FEATURES])
    features, targets, owners = [], [], []
    for engine, group in frame.groupby("engine_id", sort=True):
        signals = pd.DataFrame(raw[group.index]).clip(-12, 12)
        short = signals.ewm(span=8, adjust=True).mean()
        long = signals.ewm(span=35, adjust=True).mean()
        initial = signals.expanding().mean().to_numpy().copy()
        if len(initial) > 25:
            initial[25:] = initial[24]
        history = np.column_stack((short, long, short-long, long-initial,
                                   group.cycle.to_numpy()/100)).astype(np.float32)
        n = len(group)
        if split == "test":
            ends = [n-1]
        elif split == "train":
            ends = np.unique(np.r_[np.arange(min(15,n)-1,n,3), n-1])
        else:
            # Reserve one common endpoint distribution for all three candidates.
            ends = np.unique(np.linspace(max(min(15,n)-1,n-1-170),n-1,35).round().astype(int))
        for end in ends:
            features.append(history[np.maximum(0,end-np.arange(7,-1,-1)*5)])
            targets.append(n-1-end)
            owners.append(engine)
    return np.stack(features), np.asarray(targets, dtype=np.float32), owners


def fit(folder, seed, cutoff, train, dev):
    key = f"c{cutoff}_s{seed}"
    seed_everything(seed)
    model = TransformerRegressor(**CONFIG).to(select_device())
    checkpoint = folder / (key+".pt")
    trainer = Trainer(model, torch.optim.AdamW(model.parameters(), lr=0.0006),
                      torch.nn.SmoothL1Loss(beta=12), select_device(), checkpoint, patience=8)
    x, y, _ = train
    keep = y <= cutoff
    loader = DataLoader(TemporalDataset(x[keep],y[keep]), batch_size=128, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    xv,yv,_ = dev
    validation = DataLoader(TemporalDataset(xv,yv),batch_size=256)
    history = trainer.fit(loader,validation,epochs=42)
    preds,_ = trainer.predict(validation)
    score = mean_absolute_error(yv,preds)
    print(folder.name,key,round(score,4),flush=True)
    return dict(key=key,seed=seed,cutoff=cutoff,validation_mae=score,history=history)


def run(name):
    folder = OUTPUT / name
    folder.mkdir(parents=True,exist_ok=True)
    data = load_cmapss(ROOT/"data/raw",name)
    ids = np.random.default_rng(42).permutation(sorted(data.train.engine_id.unique()))
    dev_ids = ids[:round(len(ids)*0.2)]
    train = data.train[~data.train.engine_id.isin(dev_ids)]
    prep = prepare(train,name in ("FD002","FD004"),True)
    joblib.dump(prep,folder/"preprocessing.joblib")
    training = samples(train,prep,"train")
    dev = samples(data.train[data.train.engine_id.isin(dev_ids)],prep,"dev")
    runs = [fit(folder,42,c,training,dev) for c in CUTOFFS]
    best = min(runs,key=lambda r:r["validation_mae"])
    chosen = [best]+[fit(folder,s,best["cutoff"],training,dev) for s in (43,44)]
    (folder/"training.json").write_text(json.dumps(dict(config=CONFIG,development_engines=dev_ids.tolist(),
        candidates=runs, ensemble=chosen),indent=2))
    x,_,engines = samples(data.test,prep,"test")
    np.testing.assert_array_equal(engines,np.arange(1,len(data.rul)+1))
    table = pd.DataFrame(dict(engine=engines,actual_rul=data.rul))
    for r in chosen:
        model = TransformerRegressor(**CONFIG).to(select_device())
        model.load_state_dict(torch.load(folder/(r["key"]+".pt"),weights_only=True,map_location=select_device()))
        model.eval()
        with torch.inference_mode():
            table[str(r["seed"])] = model(torch.from_numpy(x).to(select_device())).cpu().numpy()
    table["prediction"] = table[["42","43","44"]].mean(axis=1)
    table.to_csv(folder/"predictions.csv",index=False)
    p = table.prediction
    result = dict(dataset=name,engines=len(p),cutoff=best["cutoff"],mae=mean_absolute_error(data.rul,p),
                  rmse=root_mean_squared_error(data.rul,p),phm=phm_score(data.rul,p))
    print(result,flush=True)
    return result


if __name__ == "__main__":
    rows = []
    for name in ("FD001","FD002","FD003","FD004"):
        rows.append(run(name))
        pd.DataFrame(rows).to_csv(OUTPUT/"comparison.csv",index=False)
