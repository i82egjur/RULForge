"""Sequence-to-sequence RUL prediction with feature and temporal attention.

Notes
-----
**attention**

The attention preset uses the supervised training plan. Feature attention
precedes a recurrent encoder and attentive readout. Exact source schedule and
attribution are unresolved. Start with ordered floating sensor windows
(windows, time, channels), grouped by trajectory. Fit feature attention,
recurrent encoding and the attention decoder jointly by MSE. Use RMSE for
validation.

The default components are model=seq2seq, encoder=seq2seq_lstm,
decoder=seq2seq_lstm, regressor=linear. The configured loss slots are
supervised=mse, validation=rmse. Prediction returns a deterministic point
vector (observations,) in dataset RUL units. The named preset and dataset
determine architecture geometry, training options and which component
substitutions are accepted. Inspect the resolved settings with
:func:`rulforge.load_config`.
"""
from torch import nn

from rulforge.architectures.components.attention import SelfConcatAttentionForSeq


class EncoderDecoder(nn.Module):
    """Implement the encoder decoder component.

    Parameters
    ----------
    encoder : torch.nn.Module or None
        Encoder whose output shape and kind must match the downstream
        component.
    decoder : torch.nn.Module
        Decoder whose latent input geometry matches the encoder.
    input_size : int
        Width of each input feature vector.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    feature_attention_size : int
        Hidden width of the corresponding attention scorer. Default is ``4``.
    """
    def __init__(self, encoder, decoder, input_size, feature_extractor=None, feature_attention_size=4):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.feature_extractor = feature_extractor
        if feature_extractor is not None:
            input_size = feature_extractor.output_channels(input_size)
        self.norm = nn.LayerNorm(input_size)
        self.feature_attention = SelfConcatAttentionForSeq(input_size, feature_attention_size)

    def forward(self, encoder_x):
        """Apply the layer to the supplied inputs.

        Parameters
        ----------
        encoder_x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels). An attached
            extractor transforms raw time and sensor axes before encoding.

        Returns
        -------
        torch.Tensor
            Normalized point RUL column of shape (batch, 1).
        """
        return self.predict_with_representation(encoder_x)[0]

    def predict_with_representation(self, encoder_x):
        """Return the forecast and the representation used for prediction.

        Parameters
        ----------
        encoder_x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels). An attached
            extractor transforms raw time and sensor axes before encoding.

        Returns
        -------
        tuple of torch.Tensor
            Point RUL (batch, 1) and the encoder's last recurrent output (batch,
            hidden).
        """
        if self.feature_extractor is not None:
            encoder_x = self.feature_extractor(encoder_x)
        encoder_x = self.norm(encoder_x)
        sequence, state = self.encoder(encoder_x)
        decoder_x, _ = self.feature_attention(encoder_x, encoder_x, encoder_x)
        prediction = self.decoder(decoder_x, sequence, state)
        return prediction, sequence[:, -1]
