"""Initialize the CNN readout and its method-specific preparation network."""

from torch import nn

from rulforge.components._registry import build_encoder, require_output
from rulforge.components.direct_regression.architectures.convolutional.cnn import CNN


def _initialize_paired_cnn(config, data, device, feature_extractor):
    from rulforge.components.representation_learning.metric_learning.pair_encoder import PairEncoder
    from rulforge.components.representation_learning.reconstruction.cnn_autoencoder import AutoencoderPretraining

    if config["encoder"] != "cnn":
        raise ValueError("Paired CNN pretraining requires the configured CNN encoder")
    _, supervised = data.train
    sample = next(iter(supervised))[0]
    length, channels = sample.shape[1:]
    selections = config["architectures"]
    architecture = dict(in_channels=channels, seq_len=length, feature_extractor=feature_extractor,
                        **{key: config[key] for key in ("num_layers", "kernel_size", "base_filters",
                                                        "latent_dim", "dropout")})
    procedure = config["training"]["builder"]
    model = CNN(selections=selections,
        normalize_embeddings=procedure != "rbm",
        **architecture).to(device)
    options = {}
    if procedure == "rbm":
        representation = build_encoder(
            selections["pretrainer"], channels=model.in_channels, feature_extractor=feature_extractor,
            defaults=("convolutional_rbm", dict(filters=config["base_filters"]))).to(device)
        require_output(representation, "feature_map")
        from rulforge.methods.representation_learning.generative._energy_plan import rbm_transfer_parameters
        rbm_transfer_parameters(model, representation)
    elif procedure == "pair_encoder":
        representation = PairEncoder(encoder=model.encoder,
            feature_extractor=feature_extractor,
            channels=model.in_channels)
    else:
        shared = isinstance(selections["encoder"], nn.Module)
        representation = AutoencoderPretraining(selections=selections,
            domain_tradeoff=config["domain_tradeoff"],
            reconstruction_encoder=model.encoder if shared else None,
            **architecture)
        if isinstance(selections.get("decoder"), nn.Module):
            from rulforge.components.representation_learning.fine_tuning.parameter_selection import ParameterSelection

            options["fine_tuning_strategy"] = ParameterSelection(tuple(model.children()))
            model.reconstruction_decoder = representation.decoder
        if config["domain_tradeoff"] > 0 and representation.domain_disc is None:
            raise ValueError("Positive domain tradeoff requires a domain discriminator")
    return model, dict(options, pretraining_components=representation)
