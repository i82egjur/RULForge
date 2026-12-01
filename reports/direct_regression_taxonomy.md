# Direct Regression architecture taxonomy

The production classes and named `DirectRegression` selector yielded 19 complete point networks. Each network has one primary family and one canonical scientific page.

| Family | Complete architectures |
| --- | ---: |
| Convolutional-based architectures | 3 |
| Recurrent-based architectures | 3 |
| Transformer-based architectures | 1 |
| Graph-based architectures | 12 |
| Total | 19 |

CNLSTM uses temporal convolution before its recurrent stack. AttentionLSTM uses sensor attention and a recurrent encoder–decoder with additive attention. DVGTformer mixes Transformer-style attention with temporal and sensor correlation graphs. GRUCM propagates messages across sensor nodes before its GRU. STFA uses patchwise graph attention, temporal fusion and a recurrent readout.

The probabilistic methods have their own fitting and prediction contracts. `GaussianRUL` composes a configurable encoder with a conditional Gaussian head. `BayesianRUL` supplies the recurrent network for Flipout regression. MC Dropout, Deep Ensembles and heteroscedastic regression are covered in the uncertainty documentation.

## Inventory and source moves

Both file columns are relative to `rulforge/components/direct_regression/architectures/`. The selector column shows the existing named configuration.

| Family | Class | Selector | Original source | Final source |
| --- | --- | --- | --- | --- |
| convolutional | `CNN` | `vae` | `cnn.py` | `convolutional/cnn.py` |
| convolutional | `InceptionTime` | `InceptionTime` | `inception.py` | `convolutional/inception_time.py` |
| convolutional | `MVCNN` | `MVCNN` | `multiview.py` | `convolutional/mvcnn.py` |
| recurrent | `AttentionLSTM` | `attention` | `seq2seq/sequence_network.py` | `recurrent/attention_lstm.py` |
| recurrent | `CNLSTM` | `CNLSTM` | `cnlstm.py` | `recurrent/cnlstm.py` |
| recurrent | `LSTM` | `lstm` | `lstm.py` | `recurrent/lstm.py` |
| transformer | `GCUTransformer` | `transformer` | `transformer.py` | `transformer/gcu_transformer.py` |
| graph | `ASTGCNN` | `ASTGCNN` | `graph/astgcnn/astgcnn.py` | `graph/astgcnn.py` |
| graph | `DVGTformer` | `DVGTformer` | `graph/dvgtformer/dvgtformer.py` | `graph/dvgtformer.py` |
| graph | `FCSTGNN` | `FC_STGNN` | `graph/fc_stgnn/fc_stgnn.py` | `graph/fcstgnn.py` |
| graph | `GRUCM` | `GRU_CM` | `graph/gru_cm/gru_cm.py` | `graph/grucm.py` |
| graph | `HAGCN` | `HAGCN` | `graph/hagcn/hagcn.py` | `graph/hagcn.py` |
| graph | `HierCorrPool` | `HierCorrPool` | `graph/hiercorrpool/hiercorrpool.py` | `graph/hier_corr_pool.py` |
| graph | `LOGO` | `LOGO` | `graph/logo/logo.py` | `graph/logo.py` |
| graph | `RGCNU` | `RGCNU` | `graph/rgcnu/rgcnu.py` | `graph/rgcnu.py` |
| graph | `STAGNN` | `STAGNN` | `graph/stagnn/stagnn.py` | `graph/stagnn.py` |
| graph | `STConv` | `ST_Conv` | `graph/st_conv/st_conv.py` | `graph/st_conv.py` |
| graph | `STFA` | `STFA` | `graph/stfa.py` | `graph/stfa.py` |
| graph | `STGNN` | `STGNN` | `graph/stgnn.py` | `graph/stgnn.py` |

## Imports and implementation ownership

Import the class in the inventory from `rulforge.components.direct_regression.architectures.<family>`. The family exports point to their defining modules.

```python
from rulforge.components.direct_regression.architectures.recurrent import LSTM
from rulforge.methods.direct_regression import DirectRegression

injected = DirectRegression(model=LSTM(input_size=3))
named = DirectRegression(model="lstm")
```

The public class names `CNNRUL`, `RecurrentRUL`, `EncoderDecoder` and `GCU_Transformer` became `CNN`, `LSTM`, `AttentionLSTM` and `GCUTransformer` in the family packages. Their former class names still resolve when supplied as strings to the estimator.

The existing source contained one implementation per complete network. The refactor removed the superseded package entry points and left a single definition for each network and helper. Graph-specific helpers now sit beside their architecture. Operators used by several graph networks live in `graph/components/`. `_composition.py` remains shared by the recurrent and convolutional families.

The reusable `seq2seq_lstm` decoder and its additive attention moved from `architectures/seq2seq_decoder/` to `rulforge/components/generic/decoders/recurrent/seq2seq.py` and `additive_attention.py`. The existing decoder registry key now points to the generic module. Architecture-specific feature attention moved beside `AttentionLSTM`.

## Final architecture directory

```text
architectures/
├── convolutional/
│   ├── __init__.py
│   ├── cnn.py
│   ├── inception_time.py
│   └── mvcnn.py
├── graph/
│   ├── components/
│   │   ├── __init__.py
│   │   ├── attention_layer.py
│   │   ├── attention_network.py
│   │   ├── bidirectional_lstm.py
│   │   ├── chebyshev.py
│   │   ├── chomp_1d.py
│   │   ├── construction.py
│   │   ├── convolution.py
│   │   ├── feature_graph.py
│   │   ├── message_passing.py
│   │   └── temporal_conv_net.py
│   ├── __init__.py
│   ├── _astgcnn_gated_adjacency.py
│   ├── _astgcnn_graph_gate.py
│   ├── _dvgtformer_graph_view_attention.py
│   ├── _fcstgnn_conv_node_features.py
│   ├── _fcstgnn_positional_encoding.py
│   ├── _fcstgnn_spatiotemporal_message_pool.py
│   ├── _fcstgnn_window_adjacency.py
│   ├── _grucm_propagation_layer.py
│   ├── _hagcn_isomorphism_layer.py
│   ├── _hagcn_self_attention_pool.py
│   ├── _hier_corr_pool_cluster_assignment.py
│   ├── _hier_corr_pool_hierarchical_pool.py
│   ├── _hier_corr_pool_temporal_node_features.py
│   ├── _logo_graph_attention_block.py
│   ├── _rgcnu_feature_fusion.py
│   ├── _rgcnu_learned_adjacency.py
│   ├── _rgcnu_spatial_correlation.py
│   ├── _rgcnu_temporal_dependency.py
│   ├── _st_conv_temporal_convolution.py
│   ├── _stagnn_multi_head_temporal.py
│   ├── astgcnn.py
│   ├── dvgtformer.py
│   ├── fcstgnn.py
│   ├── grucm.py
│   ├── hagcn.py
│   ├── hier_corr_pool.py
│   ├── logo.py
│   ├── rgcnu.py
│   ├── st_conv.py
│   ├── stagnn.py
│   ├── stfa.py
│   └── stgnn.py
├── recurrent/
│   ├── __init__.py
│   ├── _feature_attention.py
│   ├── attention_lstm.py
│   ├── cnlstm.py
│   └── lstm.py
├── transformer/
│   ├── __init__.py
│   └── gcu_transformer.py
├── __init__.py
└── _composition.py
```

## Validation

| Check | Result |
| --- | --- |
| Runtime | Conda `k40`, Python 3.7.12 and PyTorch 1.0.1. `rulforge` resolved to the checkout at `/home/regea/rul_lib-v0.1/rulforge/__init__.py`. |
| Imports and construction | Imported all 19 classes from their defining modules and family exports. Resolved all 19 preset names and current class names, checked the 26 prior selector spellings case-insensitively and verified that injection retains the supplied module. |
| Defaults | Compared all 19 constructor signatures with the pre-move signatures and verified byte-for-byte equality of the 44 checked JSON configuration files via SHA-256. |
| CPU forwards | All 19 default named architectures produced finite point forecasts for a synthetic batch of four 50-step, 14-channel windows. Graph networks received sensor-major tensors through their existing adapter contract. |
| LOGO and HAGCN | Exercised LOGO's graph smoothness term and all three HAGCN pooling KL terms. Both objectives supported backward passes. Named and injected versions each completed a one-epoch public fit and returned finite point forecasts. |
| Focused tests | 22 tests passed, including component injection, configured projectors, feature extraction, graph readouts, Bayesian defaults and recurrent Flipout fitting. |
| Documentation examples | All six getting-started examples passed, including object injection and conditional Gaussian prediction. |
| Catalogue coverage | The live selector, method catalogue, family exports and published tables covered the same 19 networks and 19 unique model pages. Regeneration reproduced all eight generated files. |

## Documentation build

Sphinx source is `docs/`. The scientific HTML output is `docs/_build/scientific-html/`. The existing documentation environment at `/tmp/rulforge-lumina-env` supplied Python 3.13.13, Sphinx 8.2.3 and Lumina. Sphinx is absent from `k40`.

```bash
/tmp/rulforge-lumina-env/bin/python -m sphinx -W --keep-going -b html docs docs/_build/scientific-html
```

The final build succeeded with warnings treated as errors. The local link validator checked 318 HTML pages. The rendered sidebar shows four family branches. All 19 existing model-page URLs were preserved, and implementation downloads point to the relocated files.

## Remaining limitations

The scope of runtime verification was CPU smoke tests, six documentation examples, 22 focused tests and one-epoch checks for LOGO and HAGCN. Full training benchmarks, CUDA testing and the complete test suite were outside this validation scope.

Python pickles containing whole module objects refer to the class paths used at save time. Loading a pickle from before the move requires the corresponding earlier source layout. RULForge checkpoint tests use state dictionaries with matched model constructors.
