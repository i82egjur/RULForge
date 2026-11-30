class ConvolutionGeometry:
    @staticmethod
    def alternating_convolution_length(seq_len, num_layers, kernel_size):
        """Compute the latent time axis of the alternating-pad CNN and decoder."""
        return seq_len - num_layers // 2 * (kernel_size - kernel_size % 2)

    @staticmethod
    def causal_padding(kernel_size):
        """Return the left and right padding used by the paired CNN components."""
        return kernel_size - 1, 0

    @staticmethod
    def _same_padding(size):
        left = (size - 1) // 2
        return left, size - 1 - left


alternating_convolution_length = ConvolutionGeometry.alternating_convolution_length
causal_padding = ConvolutionGeometry.causal_padding
