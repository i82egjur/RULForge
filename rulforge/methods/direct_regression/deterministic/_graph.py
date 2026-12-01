"""Build graph models with their objectives, optimizers, and validation."""
from rulforge.core.training.seed import seed_training
from rulforge.components.generic.training.standard import Standard
import torch

from rulforge.components.direct_regression.architectures.graph.components.feature_graph import FeatureGraph
from rulforge.components._loss_registry import stage_loss
from rulforge.components.generic.losses.composite import add_weighted_terms
from rulforge.components.direct_regression.architectures.graph.components.feature_graph import graph_feature_config


class GraphAlgorithm(torch.nn.Module):
    """Train a registered graph architecture with its configured losses."""

    def __init__(self, name, architecture, training, device, feature_extractor, selections, loss_config, network, model=None):
        super().__init__()
        self.name = name
        self.training_options = training
        options = dict(architecture, regressor=selections.get("regressor"))
        internal_extractor = name in ("HierCorrPool", "LOGO", "DVGTformer")
        if internal_extractor:
            options["feature_extractor"] = feature_extractor
        if name == "ASTGCNN":
            options["projector"] = selections.get("projector", "original")
        if name == "RGCNU":
            options["scale_regressor"] = selections.get("scale_regressor")
        if name == "STFA":
            options["device"] = device
        self.model = network(**options) if model is None else model
        if feature_extractor is not None and not internal_extractor:
            self.model = FeatureGraph(self.model, feature_extractor)
        self.objective = stage_loss(loss_config, "supervised", device)
        self.validation = stage_loss(loss_config, "validation")
        self.regularization = (stage_loss(loss_config, "regularization", device)
                               if "regularization" in loss_config["losses"] else None)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=training["learning_rate"],
                                          weight_decay=training["weight_decay"])

    def forward(self, inputs):
        return self.model(inputs)

    def predict_with_representation(self, inputs):
        return self.model.predict_with_representation(inputs)

    def loss(self, inputs, targets):
        if self.name == "LOGO":
            prediction, terms = self.model(inputs, return_regularization_inputs=True)
            return add_weighted_terms(self.objective(prediction, targets),
                                      (self.training_options["theta"], self.regularization(*terms)))
        if self.name == "HAGCN":
            prediction, terms = self.model(inputs, return_regularization_inputs=True)
            regularization = sum(self.regularization(*pair) for pair in terms)
            return add_weighted_terms(self.objective(prediction, targets),
                                      (self.training_options["alpha"], regularization))
        if self.name == "RGCNU":
            prediction, _ = self.model(inputs, train=True)
            return self.objective(prediction, targets)
        return self.objective(self(inputs), targets)

    @staticmethod
    def fix_randomness(seed):

        seed_training(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    @staticmethod
    def build_graph_algorithm(train_dataset, method, config, device, feature_extractor, *, network, sensor_adjacency=None, model=None):
        timestamps, sensors = train_dataset["samples"][0].shape
        training = dict(config["graph_training"], batch_size=config["graph_batch_size"], learning_rate=config["lr"])
        geometry = {key: timestamps if value is None else value
                    for key, value in config["architecture"].items()}
        adjacency = config.get("sensor_adjacency") if sensor_adjacency is None else sensor_adjacency
        architecture = graph_feature_config(method, geometry, timestamps, sensors, feature_extractor, adjacency)
        expected = architecture.get("time_length")
        if "num_patch" in architecture and "patch_size" in architecture:
            expected = architecture["num_patch"] * architecture["patch_size"]
        actual = feature_extractor.output_length(timestamps) if feature_extractor is not None else timestamps
        if expected is not None and actual != expected:
            raise ValueError("{} requires {}-step windows, received {}".format(method, expected, actual))

        return GraphAlgorithm(
            method, architecture, training, device, feature_extractor, config["architectures"], config, network, model
        ).to(device)


fix_randomness = GraphAlgorithm.fix_randomness
build_graph_algorithm = GraphAlgorithm.build_graph_algorithm


def _initialize_graph(config, data, device, feature_extractor, network, model=None):
    fix_randomness(config["graph_seed"])
    contract = config["training"]["graph_contract"]
    model = build_graph_algorithm(data.train, contract, config, device, feature_extractor, network=network, model=model)
    return model, dict(regression_loss=model.objective,
                       optimization_strategy=Standard(lambda _: model.optimizer))
