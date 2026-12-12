# FD001–FD004 history Transformer

This experiment estimates remaining useful life at the final observed cycle of each official test engine. Each dataset has its own preprocessing, selected training horizon and three-checkpoint ensemble. Use the dataset-specific directory when loading a model.

## Training and selection

The experiment uses the previous round’s engine split (seed 42, approximately 80% training and 20% development). Sensor scaling and, for FD002 and FD004, six operating-condition clusters are fitted on training engines. At each cycle the inputs include 8- and 35-cycle exponential moving averages, their difference, change from the engine’s initial sensor levels and cycle count. During the first 25 cycles the initial level uses only observations available at that point. Eight tokens cover up to 36 observed cycles. Earlier history still contributes through the moving averages. Short prefixes repeat the first available token.

The candidate training horizons are 125, 150 and 170 cycles. A candidate trains only on endpoints whose remaining life falls within its horizon, using original RUL labels. Development endpoints span up to 170 remaining cycles and are sampled from each reserved engine. Checkpoints minimize development Smooth L1 loss and the lowest development MAE at seed 42 selects the horizon. Seeds 43 and 44 then use that choice. The official scoring uses raw labels and the mean of the three predictions per engine. The narrower training and development range targets truncated-engine forecasting. Performance on very early-life trajectories needs separate evaluation.

## Reproduction and comparison

Run `python scripts/run_step14_history.py` with the project environment and raw C-MAPSS files. Run `python scripts/verify_step14_history.py` to verify every endpoint label and aggregate score. Each dataset directory contains the training record, preprocessing object, checkpoints and per-engine predictions. The training record names the three checkpoints to use.

[Verified scores](verified_comparison.csv) compare each new ensemble with the lowest-MAE Transformer ensemble from the previous four-dataset run for that dataset. The paired intervals resample engines 5,000 times with fixed predictions. They describe variability across these engines. The historical test sets have been used in earlier rounds, so an independent dataset would be needed to establish generalization.
