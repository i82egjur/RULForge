# Benchmark datasets

The readers prepare chronological per-asset arrays for reproducing benchmark
protocols. Use those arrays with the public model classes.

```python
from benchmarks.datasets.loading import load_partitions
from rulforge.methods import DirectRegression

data = load_partitions("FD001")
model = DirectRegression(model="lstm", epochs=1, device="cpu")
model.fit(*data.train, validation_data=data.validation)
predictions = model.predict(*data.test)
```

Dataset-specific readers may use pandas, scikit-learn, h5py, requests and
tqdm. The installed RULForge package accepts the same array inputs from
`rul_datasets` readers or other sources.
