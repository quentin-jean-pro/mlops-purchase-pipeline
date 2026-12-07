import numpy as np
import pandas as pd

from purchase_predict.pipelines.training.nodes import auto_ml


def test_auto_ml_tunes_on_train_and_scores_on_test():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(400, 4)), columns=list("abcd"))
    y = pd.DataFrame({"purchased": (X["a"] + 0.5 * rng.normal(size=400) > 0).astype(int)})
    out = auto_ml(X[:300], y[:300], X[300:], y[300:], max_evals=2)["model"]
    assert 0.0 <= out["score"] <= 1.0
    assert out["score"] > 0.5  # the signal is easy: the tuned model must beat chance
