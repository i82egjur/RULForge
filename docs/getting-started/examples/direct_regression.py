import numpy as np

from rulforge import evaluate_predictions
from rulforge.methods import DirectRegression

rng = np.random.RandomState(7)
X_train = rng.normal(size=(12, 8, 3)).astype("float32")
X_test = rng.normal(size=(6, 8, 3)).astype("float32")
y_train = np.arange(11, -1, -1, dtype="float32")
y_test = np.arange(5, -1, -1, dtype="float32")

model = DirectRegression(model="lstm", epochs=1, batch_size=4, device="cpu")
model.fit(X_train, y_train)
forecast = model.predict(X_test, y_test)
report = evaluate_predictions(**forecast, metrics=["rmse"])
print(report["metrics"]["deterministic"]["rmse"]["value"])
