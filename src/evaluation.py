"""Evaluation studies: training size, tuning, interpretability (SHAP, permutation importance),
time order and robustness, and the guarded submission writer.

Like models.py, this module imports GBM libraries inside functions only and never imports torch;
the network parts of each study live in nets.py and call the helpers here.
"""

import numpy as np
import pandas as pd

from src import data
from src.params import CACHE_DIR, TEST_OPEN

TEST_DIR = CACHE_DIR / "test"             # test-set predictions, written only by the test task


# ----------------------------------------------------------------------------------------------
# Submission (written only by the test task)
# ----------------------------------------------------------------------------------------------

def write_submission(model, set_name, folder):
    """Write <folder>/submission.csv (Kaggle format row_id,target with row_id = "<stock_id>-<time_id>")
    from the test-set predictions of the test task (cache/test/<model>__<set>.parquet)."""
    assert TEST_OPEN, "the test set is closed (params.TEST_OPEN = False)"
    pred = pd.read_parquet(TEST_DIR / f"{model}__{set_name}.parquet")
    sub = pd.DataFrame({"row_id": pred["stock_id"].astype(str) + "-" + pred["time_id"].astype(str),
                        "target": pred["yhat_rmspe"].to_numpy()})
    sub.to_csv(f"{folder}/submission.csv", index=False)
    return sub
