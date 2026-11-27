"""Build graph models with their objectives, optimizers, and validation."""
import torch

from ._networks import build_graph
from rulforge.losses import stage_loss
from rulforge.losses.structured import add_weighted_terms
from rulforge.architectures.graph_input import graph_feature_config


class GraphAlgorithm(torch.nn.Module):
    """Train a registered graph architecture with its configured losses."""

    def __init__(self, name, architecture, training, device, feature_extractor, selections, loss_config):
        super().__init__()
        self.name = name
        self.training_options = training
        heads = {"regressor": selections.get("regressor")}
        if name == "RGCNU":
            heads["scale_regressor"] = selections.get("scale_regressor")
        self.model = build_graph(selections["model"], contract=name, config=architecture,
                                 device=device, feature_extractor=feature_extractor, **heads)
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


def fix_randomness(seed):
    from rulforge.trainers.base import BaseTrainer

    BaseTrainer.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_graph_algorithm(train_dataset, method, config, device, feature_extractor, sensor_adjacency=None):
    timestamps, sensors = train_dataset["samples"][0].shape
    training = dict(config["graph_training"], batch_size=config["graph_batch_size"], learning_rate=config["lr"])
    geometry = {key: timestamps if value is None else value
                for key, value in config["architecture"].items()}
    adjacency = config.get("sensor_adjacency") if sensor_adjacency is None else sensor_adjacency
    architecture = graph_feature_config(method, geometry, timestamps, sensors, feature_extractor, adjacency)
    if method in ("FC_STGNN", "HierCorrPool", "LOGO", "STFA", "HAGCN"):
        expected = architecture["num_patch"] * architecture["patch_size"]
        actual = feature_extractor.output_length(timestamps) if feature_extractor is not None else timestamps
        if actual != expected:
            raise ValueError("{} requires {}-step windows, received {}".format(method, expected, actual))

    return GraphAlgorithm(
        method, architecture, training, device, feature_extractor, config["architectures"], config
    ).to(device)
