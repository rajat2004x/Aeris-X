# Step 13 final decision

**Select LSTM for FD001 engine-endpoint RUL estimation.** It had the lowest average test MAE, RMSE and asymmetric PHM score over three seeds. Its RMSE was lowest at every seed. GRU had lower MAE at seeds 42 and 43 and the smallest parameter count. The Transformer remains the window-level validation reference.

| Model | Validation RMSE | Test MAE | Test RMSE | Test PHM | Parameters | Training s | Peak training MiB | Batch-one ms | Peak inference MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LSTM | 29.70 | 13.34 | 17.86 | 812.42 | 20,801 | 40.74 | 55.01 | 0.96 | 17.45 |
| GRU | 28.27 | 13.55 | 18.65 | 1,379.14 | 15,617 | 39.31 | 52.81 | 0.88 | 17.38 |
| Transformer | 24.39 | 16.74 | 23.05 | 2,285.18 | 68,033 | 39.80 | 50.98 | 2.73 | 9.45 |

Values are means of the three seed-level results. For latency, each seed contributes its median synchronized single-engine time. GPU memory measures peak PyTorch allocation. PHM sums penalties over 100 test engines per seed. The same engines appear in every run, so the three seeds measure training variability. Other datasets and independent fleet performance remain unevaluated by this comparison.

## Protocol and reproduction

Run `python scripts/run_step13_multiseed.py` from the repository root with the project CUDA environment, raw FD001 data and Step 6 arrays. The runner uses seeds 42, 43 and 44, resets initialization for each architecture, and uses a separately seeded shuffle generator to give each architecture the same batches. This differs from the historical seed-42 shuffle sequence. Each run uses Adam at 0.001, MSE, batches of 128, gradient clipping at 1.0, up to 30 epochs and patience 5. Validation MSE selects each checkpoint.

Training uses 15,104 windows and validation uses 2,627 windows from disjoint engines. Each window contains 30 cycles and 15 sensors. The evaluator rebuilds the train-only scaler and checks both sets of windows and labels before applying it to the official test file. Each of the 100 test engines contributes its final window. The official test split had already been inspected during the earlier audit. This decision applies to that benchmark.

Checkpoints and rerun outputs are written under `build/step13-final/<seed>`. [Per-run comparison](comparison.csv) and the numbered directories beside it preserve the training histories, engine-level predictions, raw-data hashes and checkpoint hashes used for this decision.
