import numpy as np

from rulforge.components.encoders import LSTMEncoder
from rulforge.components.regressors import MLPHead
from rulforge.methods import DirectRegression

rng = np.random.RandomState(7)
X_train = rng.normal(size=(12, 8, 3)).astype(np.float32)
y_train = np.arange(11, -1, -1, dtype=np.float32)
X_test = rng.normal(size=(6, 8, 3)).astype(np.float32)

model = DirectRegression(
    encoder=LSTMEncoder(3, hidden_dim=8),
    regressor=MLPHead(8, (4,)),
    epochs=1,
    batch_size=4,
    device="cpu",
)
model.fit(X_train, y_train)
print(model.predict(X_test)["y_pred"])
