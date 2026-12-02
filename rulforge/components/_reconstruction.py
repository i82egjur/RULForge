"""Complete reconstruction configurations and their scientific boundaries."""

from .representation_learning.reconstruction.cnn_autoencoder import AutoencoderPretraining
from .similarity.autoencoders import LSTMAutoencoder, SMSAE


_RECONSTRUCTION = {
    "cnn_autoencoder": (AutoencoderPretraining, ("AE",), "vector", "sensor window"),
    "lstm_autoencoder": (LSTMAutoencoder, ("Similarity",), "health_sequence", "masked sensor sequence"),
    "smsae": (SMSAE, ("Similarity",), "health_sequence", "masked sensor sequence"),
}


def reconstruction_architectures():
    """Describe registered complete window and health-trajectory architectures.

    Returns
    -------
    dict
        Architecture metadata keyed by identifier. Each entry describes its
        implementation, estimator consumers, representation and reconstruction.
    """
    return {
        identifier: dict(
            implementation=module.__module__ + "." + module.__name__,
            name=module.__name__, consumers=consumers, representation=representation,
            reconstruction=reconstruction,
        )
        for identifier, (module, consumers, representation, reconstruction) in _RECONSTRUCTION.items()
    }


def select_reconstruction(identifier, consumer, required):
    alternatives = ", ".join(name for name, (_, consumers, _, _) in _RECONSTRUCTION.items()
                             if consumer in consumers)
    if not isinstance(identifier, str) or identifier not in _RECONSTRUCTION:
        raise ValueError("Unknown {} architecture {!r}. Supported alternatives: {}".format(
            consumer, identifier, alternatives))
    module, consumers, representation, _ = _RECONSTRUCTION[identifier]
    if consumer not in consumers:
        raise ValueError("{} ({!r}) produces {!r}; {} requires {}. Supported alternatives: {}".format(
            module.__name__, identifier, representation, consumer, required, alternatives))
    return module
