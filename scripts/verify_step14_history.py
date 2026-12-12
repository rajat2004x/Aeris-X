"""Verify saved endpoint predictions against raw labels and summarize paired improvements."""

import numpy as np
import pandas as pd

from run_step14_history import OUTPUT, ROOT, phm_score

prior_dir = ROOT / "reports/experiments/step14_four_datasets"
prior = pd.read_csv(prior_dir / "comparison.csv")
current = pd.read_csv(OUTPUT / "comparison.csv").set_index("dataset")
rows = []
for name in ("FD001", "FD002", "FD003", "FD004"):
    reference = prior[prior.dataset == name].sort_values("mae").iloc[0]
    previous = pd.read_csv(prior_dir/name/"predictions.csv").set_index("engine")
    predictions = pd.read_csv(OUTPUT/name/"predictions.csv").set_index("engine")
    labels = np.loadtxt(ROOT/"data/raw"/f"RUL_{name}.txt")
    np.testing.assert_array_equal(predictions.index, np.arange(1,len(labels)+1))
    np.testing.assert_array_equal(previous.index,predictions.index)
    np.testing.assert_array_equal(labels, predictions.actual_rul)
    np.testing.assert_array_equal(labels, previous.actual_rul)
    np.testing.assert_allclose(predictions[["42","43","44"]].mean(axis=1),predictions.prediction, rtol=1e-6)
    err = predictions.prediction.to_numpy()-labels
    old = np.abs(previous[reference.profile].to_numpy()-labels)
    actual = [np.abs(err).mean(), np.sqrt((err**2).mean()), phm_score(labels,predictions.prediction)]
    np.testing.assert_allclose(actual,current.loc[name,["mae","rmse","phm"]].astype(float),rtol=1e-6)
    np.testing.assert_allclose(old.mean(), reference.mae, rtol=1e-6)
    improvement = old-np.abs(err)
    ids = np.random.default_rng(42).integers(0,len(labels),(5000,len(labels)))
    low,high = np.quantile(improvement[ids].mean(axis=1),[0.025,0.975])
    rows.append(dict(dataset=name,engines=len(labels),previous_profile=reference.profile,
                     old_mae=reference.mae,mae=actual[0],rmse=actual[1],phm=actual[2],
                     reduction_pct=100*improvement.mean()/old.mean(),
                     paired_gain_low=low,paired_gain_high=high))
table = pd.DataFrame(rows)
table.to_csv(OUTPUT/"verified_comparison.csv",index=False)
print(table.to_string(index=False))
print("Pooled MAE:", np.average(table.old_mae,weights=table.engines), np.average(table.mae,weights=table.engines))
