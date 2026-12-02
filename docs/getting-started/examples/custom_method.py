"""A constant-RUL baseline with the public fit, predict and evaluate contract."""
import numpy as np

from rulforge import evaluate_predictions


class MeanRUL:
    """Estimate the mean observed training RUL for each incoming window."""

    def fit(self, X, y):
        """Store the training target mean in its original units."""
        targets = np.asarray(y, dtype=np.float64)
        if targets.shape != (len(X),) or not len(targets) or not np.isfinite(targets).all():
            raise ValueError("Supply one finite RUL target per training window")
        self.mean_ = float(targets.mean())
        return self

    def predict(self, X):
        """Broadcast the fitted mean to one prediction per window."""
        return {"y_pred": np.full(len(X), self.mean_)}

    def evaluate(self, X, y):
        """Score the predictions through RULForge's point evaluator."""
        return evaluate_predictions(y_true=y, **self.predict(X), metrics=["rmse"])


rng = np.random.RandomState(7)
X_train = rng.normal(size=(8, 4, 2)).astype(np.float32)
X_test = rng.normal(size=(4, 4, 2)).astype(np.float32)
model = MeanRUL().fit(X_train, np.arange(8))
assert model.predict(X_test)["y_pred"].shape == (4,)
assert model.evaluate(X_test, np.arange(4))["metrics"]["deterministic"]["rmse"]["status"] == "ok"
