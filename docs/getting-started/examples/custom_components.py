from rulforge.components import LSTMEncoder, MLPHead
from rulforge.methods import DirectRegression

model = DirectRegression(
    backbone=LSTMEncoder(3, hidden_dim=8),
    regressor=MLPHead(8, (4,)),
    epochs=1,
    batch_size=4,
    device="cpu",
)
model.fit(X_train, y_train)
print(model.predict(X_test)["y_pred"])
