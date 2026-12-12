# AERIS-X continuation audit

This audit records the pre-closure baseline. Step 13 subsequently closed with the [three-seed decision](../reports/experiments/step13_final/report.md). Step 14 is current.

Baseline audited on 11 December 2026. The original checkout reported a clean `main` tracking `origin/main`. The workspace clone was made from that checkout at `9685e02`, one commit after the handoff’s `8d50d67`. Its `origin` points to the original local checkout. The Git pack is 15.86 MiB, excluding the 30 Git LFS objects for FD002–FD004, all verified by SHA-256 against the tracked pointers. The ignored FD001 processed inputs and raw datasets were copied from the original checkout for local validation. Six notebooks, the `src/aeris` package, experiment runners, test modules, migrations and CI are tracked.

## Verified project status

Milestone ordering comes from [the repository roadmap](../.aeris/roadmap.yaml). Status below describes the audited evidence, including experimental findings and implementation that predates its formal gate.

| Step | Audit status | Evidence and follow-up |
|---|---|---|
| 1–6 · Data foundation | Complete in tracker | The existing FD001 metadata records a 30-cycle, 15-feature window and disjoint train and validation engine lists. The canonical runtime path is ignored by Git. All five runtime files have byte-identical tracked copies under `notebooks/data/processed/cmapss_fd001`. |
| 7 · Classical RUL | Complete in tracker | [Saved metrics](../reports/experiments/step7_classical_ml/comparison_results.json) give MAE 18.6983 XGBoost, 20.8728 Random Forest, 23.1157 Linear Regression and 48.9000 mean baseline. Coverage is in `test_step7_benchmark.py`. |
| 8 · Temporal models | Complete in tracker | [CPU/GPU report](../reports/experiments/step8_temporal_dl/gpu/transformer_gpu_report.md) gives CPU MAE 17.2109, RMSE 24.5902, PHM 98,955.54 and GPU MAE 17.7934, RMSE 25.1233, PHM 61,942.23. Coverage is in `test_step8_temporal.py`. |
| 9 · Comparison and uncertainty research | Comparison complete in tracker, uncertainty partial | The [comparison](../reports/experiments/step9_comparison/FINAL_STEP9_REPORT.md) uses saved runs. The [uncertainty experiment](../reports/experiments/step9_uncertainty/uncertainty_report.md) reports 34.91% coverage for a nominal 95% interval. Both have test modules. |
| 10–10.2 · Sensor fault detection and isolation | Complete in tracker, weak baseline | The [Step 10.1 report](../reports/experiments/step10_1_fdi_improved/report.md) records statistical detector precision 0.0800, recall 0.5854 and FPR 0.2100. The autoencoder had zero recall. Several later FDI investigations and tests are already tracked. |
| 11 · Anomaly detection | Inconclusive for detector effectiveness | The [report](../reports/experiments/step11_anomaly_detection/FINAL_STEP11_REPORT.md) gives point recall 0.06, event recall 0.01 and ROC-AUC 0.5244. A focused test module exists. |
| 12 · Health state | Complete in tracker, cross-domain transfer weak | FD001 MAE is 0.055055. The [multidataset report](../reports/experiments/step12_health_state_multidataset/report.md) gives frozen FD001 → FD002 and FD001 → FD004 R² of −1.0305 and −1.1302. The original FD001 scaler was not serialized. Multiple Step 12 test modules exist. |
| 13 · LSTM/GRU | Current milestone, no clear overall winner | Fresh GPU runs reproduced all three validation results. Official FD001 test engines reverse the accuracy ranking. Focused tests passed. See [the comparison](#step-13-comparison). |
| 14–30 · Subsequent work | Formal gates blocked by Step 13 | Existing code already covers parts of data and experiment management, diagnosis, simulation, API, database, runtime and monitoring. CI runs selected platform tests and a migration. No tracked React package manifest was found. |

## Baseline checks

- `python scripts/validate_roadmap.py` and `python scripts/check_build_gate.py 13` passed. The state still names Step 13 as current.
- `python -m compileall -q src scripts tests alembic` passed.
- `alembic upgrade head` passed in a temporary SQLite database through revision `0002_inference_history`.
- `tests/test_step13_lstm_gru.py` and `tests/test_roadmap_control.py` passed together, 13 tests in the original Python 3.11.9 environment with PyTorch 2.11.0+cu128. CUDA is available on the RTX 3050 Laptop GPU.
- Plain `python -m pytest -q` under the system Python produced 33 collection errors. Setting `PYTHONPATH=src` reduced this to 17, with dependencies still missing. Use the repository CI setup (`requirements.txt`, `PYTHONPATH=src`) or the existing environment.
- The first full run in the original Python environment started before the ignored datasets were restored and hit a missing SMAP/MSL fixture. This test requires 82 train and 82 test arrays under `data/raw/SMAP_MSL`.
- After copying the original raw data, `tests/test_aerospace_data_expansion.py` and `tests/test_spacecraft_experiment.py` passed together, 10 tests.
- The Step 9 comparison test requires the ignored `reports/experiments/step7_classical_ml/models/random_forest.joblib`. Both Step 9 comparison tests passed after copying that 119 MB artifact from the original local checkout.
- The full suite passed outside the Windows sandbox after restoring the local inputs, with **138 passed and one Starlette dependency deprecation warning** in 22m 23s. The Step 12 tests write into historical experiment directories. Their generated changes were archived under `build/baseline-test-outputs` and the original files restored. Git may show the 30 materialized LFS files as modified in this workspace. Their contents match the tracked pointer hashes.

## Reproducibility and documentation gaps

- The baseline README mixed CPU Transformer MAE/RMSE with GPU PHM and suggested editable installation. The README now shows separate metric rows and the CI-compatible setup using `requirements.txt` and `PYTHONPATH=src`. The checked-in checkpoints are under the experiment directories.
- The Step 13 manifest records absolute paths and a single seed. It does not identify the exact input arrays by hash, and its results are for validation windows also used during checkpoint selection. The current Step 13 runner loads historical Transformer metrics. The GPU Transformer runner synchronizes its timing boundaries separately. Peak memory is absent from the historical comparison.
- The handoff’s numbering diverges from `.aeris/roadmap.yaml` after Step 13. For example, the repository labels Steps 14–16 Transformer, uncertainty estimation and fault diagnosis. Keep the handoff’s experiment reproducibility and FDI work as proposed scope until the ordering is reconciled explicitly.

## Step 13 comparison

Fresh seed-42 runs of the historical recurrent and GPU Transformer training paths reproduced the validation errors exactly. The underlying training and validation arrays were shared across models. The test evaluation reconstructs the scaler from training engines and verifies both sets of features and RUL labels against the saved arrays before scoring the last 30 cycles from each of the 100 official FD001 test engines. Checkpoints were chosen using validation loss. All three models were scored with the same GPU inference procedure. Latency includes input transfer and retrieval of the scalar prediction. Peak CUDA memory is allocated tensor memory during inference.

| Model | Validation MAE | Test MAE | Test RMSE | Test PHM | Parameters | Median batch-1 ms | Peak allocated MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Transformer | 17.7934 | 15.8291 | 21.6326 | 2,411.26 | 68,033 | 4.280 | 9.45 |
| LSTM | 19.9439 | 13.0428 | 17.5338 | 765.14 | 20,801 | 1.513 | 17.45 |
| GRU | 19.6595 | 14.4568 | 20.2820 | 1,734.63 | 15,617 | 1.326 | 17.38 |

Training took 52.69 s for the Transformer, 39.69 s for LSTM and 41.08 s for GRU. The original runners measure training with different timing boundaries, and other validation work ran concurrently. Treat these timings as observations. Peak training memory was not measured.

**Decision — `NO_CLEAR_WINNER` overall.** Keep the Transformer as the reference and carry forward LSTM as the strongest held-out accuracy candidate. The ranking changes with the split and scoring unit, since validation scores every window and the official test scores one window per engine. GRU has the fewest parameters and the lowest observed batch-one latency, while Transformer used the least allocated inference memory. One training seed and one benchmark subset limit the selection. The tracker stays on Step 13 pending milestone closure.

From the repository root, use the existing environment with `PYTHONPATH=src` and an empty `build/step13-recheck` for fresh checkpoints. `holdout_metrics.json` records input and checkpoint hashes, and `holdout_predictions.csv` records each engine's target and all three predictions.

```powershell
$env:PYTHONPATH = 'src'
python -c 'from aeris.step13 import run_step13; run_step13("data/processed/cmapss_fd001", "build/step13-recheck/recurrent")'
python scripts/run_step8_5_gpu_transformer.py --output-dir build/step13-recheck/transformer
python scripts/evaluate_step13_holdout.py
```
