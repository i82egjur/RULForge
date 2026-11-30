"""Model-specific bibliographic checks and implementation provenance."""

_WTTE = ("Martinsson (2017), WTTE-RNN", "https://hdl.handle.net/20.500.12380/253611")
MODEL_REFERENCES = {
    "FCSTGNN": ("Wang et al. (2024), Fully-Connected Spatial-Temporal Graph for Multivariate Time-Series Data",
               "https://arxiv.org/abs/2309.05305", "RULForge uses its shared graph preparation and regression loop."),
    "GRUCM": ("Gupta et al. (2020), Handling Variable-Dimensional Time Series with Graph Neural Networks",
              "https://arxiv.org/abs/2007.00411", "The shared fit interface uses fixed window and sensor geometry."),
    "InceptionTime": ("Ismail Fawaz et al. (2020), InceptionTime, Finding AlexNet for time series classification",
                      "https://doi.org/10.1007/s10618-020-00710-y", "The CeRULEo port uses a scalar RUL head."),
    "STAGNN": ("Huang, He and Sick (2024), Spatio-Temporal Attention Graph Neural Network for Remaining Useful Life Prediction",
               "https://arxiv.org/abs/2401.15964", "The local estimator uses the library's shared graph regression adapter."),
    "STConv": ("Wang et al. (2021), Spatio-temporal graph convolutional neural network for remaining useful life estimation of aircraft engines",
               "https://doi.org/10.1007/s42401-020-00070-x",
               "The local forward path reuses one graph and temporal block pair for both gate terms."),
    "BayesRUL": ("Basora, Viens, Chao and Olive (2024), A Benchmark on Uncertainty Quantification for Deep Learning Prognostics",
                "https://doi.org/10.1016/j.ress.2024.110513",
                "RULForge ports the uncertainty variants into its shared fitting and inference interfaces."),
    "KIDM": ("Garmaev and Fink (2024), Deep Koopman Operator-based Degradation Modelling",
             "https://doi.org/10.1016/j.ress.2024.110351",
             "The local implementation uses a reconstruction-only gradient update and a fitted least-squares readout."),
    "RVE": ("Costa and Sánchez (2022), Variational Encoding Approach for Interpretable Assessment of Remaining Useful Life Estimation",
            "https://doi.org/10.1016/j.ress.2022.108353",
            "The native PyTorch port follows the archived implementation and returns repeated latent RUL draws."),
    "CoxPH": ("Katzman et al. (2018), DeepSurv", "https://doi.org/10.1186/s12874-018-0482-1",
              "RULForge uses a sensor-window encoder and constructs a landmark survival curve from the Breslow baseline."),
    "DeepHit": ("Lee, Zame, Yoon and van der Schaar (2018), DeepHit",
                "https://cdn.aaai.org/ojs/11842/11842-13-15370-1-2-20201228.pdf",
                "The local objective models a single event on a common landmark cohort."),
    "WeibullRUL": (*_WTTE, "This is a continuous-time adaptation using observed residual duration and window-conditioned shape and scale."),
    "DiscreteWeibullRUL": (*_WTTE, "The local interface records duration by right endpoint and coarsens zero failures into the first interval."),
}
MODEL_REPOSITORIES = {
    "BayesRUL": "https://github.com/lbasora/bayesrul",
    "KIDM": "https://github.com/seregagarmaev/DKO_KIDM",
    "WeibullRUL": "https://github.com/ragulpr/wtte-rnn",
    "DiscreteWeibullRUL": "https://github.com/ragulpr/wtte-rnn",
}
