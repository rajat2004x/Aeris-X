# FD001 Transformer optimization

The selected Transformer averages each five consecutive sensor readings, then encodes the six resulting tokens with two 48-dimensional attention layers. It scales the regression head output by 100 and trains against RUL capped at 200 cycles. Existing Transformer checkpoints load with the original defaults.

## Selection

The three candidate pairs (pooling stride, training cap) obtained seed-42 validation MAE of 17.247 for (3, 125), 16.020 for (5, 150) and 15.636 for (5, 200). Each validation engine contributed 21 evenly spaced window endpoints. Targets remained uncapped during evaluation. The selected configuration was retrained with seeds 43 and 44. All fits used AdamW, learning rate 0.0005, batch size 128, L1 loss, up to 60 epochs and eight epochs of early-stopping patience. The historical seed-42 baseline used a different optimizer and training protocol, so these runs measure the combined effect of the changes.

## Official FD001 test results

Each row averages the three model predictions for each engine before scoring its final window. All four rows use the same 100 engines and seeds 42, 43 and 44.

| Ensemble | MAE, cycles | RMSE, cycles | PHM |
|---|---:|---:|---:|
| Step 13 LSTM | 12.20 | 16.55 | 709.67 |
| Step 13 GRU | 12.66 | 17.27 | 814.17 |
| Optimized Transformer | 14.61 | 20.79 | 2,595.16 |
| Step 13 Transformer | 15.87 | 21.83 | 1,742.19 |

The optimized Transformer improves MAE and RMSE over its predecessor. Its higher asymmetric PHM penalty makes it a poor replacement when late predictions carry extra cost. LSTM remains the preferred endpoint model. This benchmark was also used in Step 13. An independent dataset would be needed to assess transfer.

## Reproduction

Run `python scripts/run_step14_transformer.py` from the repository root using the project environment and FD001 inputs. The selected checkpoints are `stride5_cap200_seed42.pt`, `stride5_cap200_seed43.pt` and `stride5_cap200_seed44.pt`. Load each with the configuration stored under `selected` in [training.json](training.json) and average its cycle-valued prediction on the same train-scaled 30-cycle window. [Per-engine predictions](predictions.csv) and [individual and ensemble scores](metrics.json) record the measured outputs.
