"""Run the fixed FD001 Step 13 architecture comparison on CUDA."""
import json
import subprocess
import sys
import time

import torch
from torch.utils.data import DataLoader

from evaluate_step13_holdout import ROOT
from aeris.evaluation.benchmark import load_ml_ready_dataset
from aeris.models.temporal import GRURegressor, LSTMRegressor, TransformerRegressor
from aeris.training.datasets import TemporalDataset
from aeris.training.trainer import Trainer, seed_everything


def train(seed, factory, checkpoint, datasets):
    seed_everything(seed)
    train_data, validation_data = datasets
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_data, batch_size=128, shuffle=True, generator=generator)
    valid_loader = DataLoader(validation_data, batch_size=128)
    torch.cuda.reset_peak_memory_stats()
    model = factory().cuda()
    trainer = Trainer(model, torch.optim.Adam(model.parameters(), lr=0.001),
                      torch.nn.MSELoss(), torch.device("cuda"), checkpoint, patience=5)
    torch.cuda.synchronize()
    started = time.perf_counter()
    history = trainer.fit(train_loader, valid_loader, epochs=30)
    torch.cuda.synchronize()
    history["training_seconds"] = time.perf_counter() - started
    history["peak_training_mib"] = torch.cuda.max_memory_allocated() / 2**20
    return history


def main():
    data = ROOT / "data/processed/cmapss_fd001"
    x, y, xv, yv = load_ml_ready_dataset(data)
    datasets = TemporalDataset(x, y), TemporalDataset(xv, yv)
    models = {
        "Transformer": (TransformerRegressor, "transformer/models/transformer_gpu.pt"),
        "LSTM": (lambda: LSTMRegressor(hidden_size=64, num_layers=1), "recurrent/models/lstm.pt"),
        "GRU": (lambda: GRURegressor(hidden_size=64, num_layers=1), "recurrent/models/gru.pt"),
    }
    for seed in (42, 43, 44):
        directory = ROOT / "build/step13-final" / str(seed)
        histories = {}
        for name, (factory, relative_path) in models.items():
            print(f"Training {name}, seed {seed}", flush=True)
            histories[name] = train(seed, factory, directory / relative_path, datasets)
        (directory / "training.json").write_text(json.dumps(histories, indent=2))
        subprocess.run([sys.executable, str(ROOT / "scripts/evaluate_step13_holdout.py"),
                        "--run-dir", str(directory)], check=True)


if __name__ == "__main__":
    main()
