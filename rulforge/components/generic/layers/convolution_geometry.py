"""Padding and output geometry for stride-one convolutions."""

from torch.nn import functional as F


def alternating_convolution_length(seq_len, num_layers, kernel_size):
    """Compute the latent time axis of the alternating-pad CNN and decoder."""
    # Layer zero and every even-indexed layer use valid convolution.
    valid_layers = (num_layers + 1) // 2
    return seq_len - valid_layers * (kernel_size - 1)


def causal_padding(kernel_size):
    """Return left and right padding for a causal convolution."""
    return kernel_size - 1, 0


def same_padding(size):
    """Split stride-one padding around one axis."""
    left = (size - 1) // 2
    return left, size - 1 - left


def pad_if_needed(inputs, padding):
    """Apply nonzero padding before the convolution."""
    return F.pad(inputs, padding) if any(padding) else inputs
