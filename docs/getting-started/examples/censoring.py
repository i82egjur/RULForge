"""Use observed right-censoring endpoints in a common landmark cohort."""
import numpy as np

from rulforge.data import SurvivalTarget
from rulforge.methods import WeibullRUL


rng = np.random.RandomState(7)
X = [rng.normal(size=(1, 4, 2)).astype(np.float32) for _ in range(5)]
# All windows end at cycle 4. For censored assets, endpoint is the last
# observed cycle and the failure time is unknown.
y = [SurvivalTarget.from_endpoint(asset, 4, endpoint, event)
     for asset, (endpoint, event) in enumerate(((12, 1), (10, 0), (16, 1), (9, 0), (13, 1)))]
model = WeibullRUL(epochs=1, batch_size=2, lr=0.003, device="cpu")
model.fit(X[:4], y[:4], landmark=4)

forecast = model.predict(X[4:])
survival = forecast["distribution"].survival([0.0, 3.0, 6.0])
assert np.all(np.diff(survival, axis=1) <= 0.0)
assert model.evaluate(X[4:], y[4:], landmark=4, metrics=["rmse"])["metrics"]["deterministic"]["rmse"]["status"] == "ok"
