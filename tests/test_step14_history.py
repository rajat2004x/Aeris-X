"""Sensor history at an endpoint must be reproducible without future engine rows."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_step14_four_datasets import SETTINGS
from run_step14_history import FEATURES, prepare, samples


def test_history_matches_live_prefix_and_is_engine_local():
    rng = np.random.default_rng(121)
    frame = pd.DataFrame(rng.normal(size=(90, len(FEATURES))), columns=FEATURES)
    frame[SETTINGS] = 0.0
    frame["engine_id"] = np.repeat([1, 2], 45)
    frame["cycle"] = np.tile(np.arange(1, 46), 2)
    prep = prepare(frame, False, True)
    x, y, owners = samples(frame, prep, "train")
    for i, (remaining, engine) in enumerate(zip(y, owners)):
        prefix = frame[(frame.engine_id == engine) & (frame.cycle <= 45-remaining)]
        live, _, ids = samples(prefix, prep, "test")
        assert ids == [engine]
        np.testing.assert_array_equal(x[i], live[0])
