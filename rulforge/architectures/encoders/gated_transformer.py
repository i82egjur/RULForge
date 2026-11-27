''' Define the Layers '''
import torch.nn as nn
import torch


class EncoderLayer(nn.Module):
    """Transformer encoder block with attention and positionwise feed-forward
    layers.

    Parameters
    ----------
    d_model : int
        Width of the embedding.
    d_inner : int
        Hidden width of the feed-forward sublayer.
    n_head : int
        Positive number of attention heads. Equal-width head splits require
        divisible embedding widths.
    d_k : int
        Per-head width of the corresponding attention projection.
    d_v : int
        Per-head width of the corresponding attention projection.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.1``.
    """

    def __init__(self, d_model, d_inner, n_head, d_k, d_v, dropout=0.1):
        """See the class documentation for initialization parameters."""
        super(EncoderLayer, self).__init__()
        self.slf_attn = MultiHeadAttention(n_head, d_model, d_k, d_v, dropout=dropout)
        self.pos_ffn = PositionwiseFeedForward(d_model, d_inner, dropout=dropout)

    def forward(self, enc_input, slf_attn_mask=None):
        """Apply self-attention and the positionwise feed-forward sublayer.

        Parameters
        ----------
        enc_input : torch.Tensor
            Floating embeddings of shape (batch, time, d_model).
        slf_attn_mask : torch.Tensor or None
            Broadcast-compatible mask with zeros at disallowed attention positions.
            Default is ``None``.

        Returns
        -------
        tuple of torch.Tensor
            Embeddings (batch, time, d_model) and attention weights (batch, heads,
            time, time).
        """
        enc_output, enc_slf_attn = self.slf_attn(
            enc_input, enc_input, enc_input, mask=slf_attn_mask)
        enc_output = self.pos_ffn(enc_output)
        return enc_output, enc_slf_attn


class Encoder(nn.Module):
    """Stack transformer blocks over an input embedding sequence.

    Parameters
    ----------
    n_layers : int
        Number of stacked layers or blocks.
    n_head : int
        Positive number of attention heads. Equal-width head splits require
        divisible embedding widths.
    d_k : int
        Per-head width of the corresponding attention projection.
    d_v : int
        Per-head width of the corresponding attention projection.
    d_model : int
        Width of the embedding.
    d_inner : int
        Hidden width of the feed-forward sublayer.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.1``.
    scale_emb : bool
        Multiply incoming embeddings by the square root of their width. Default
        is ``False``.
    """

    def __init__(
            self, n_layers, n_head, d_k, d_v,
            d_model, d_inner, dropout=0.1,scale_emb=False):

        """See the class documentation for initialization parameters."""
        super().__init__()

        # self.src_word_emb = nn.Embedding(n_src_vocab, d_word_vec, padding_idx=pad_idx)
        # self.position_enc = PositionalEncoding(d_word_vec, n_position=n_position)

        self.dropout = nn.Dropout(p=dropout)
        self.layer_stack = nn.ModuleList([
            EncoderLayer(d_model, d_inner, n_head, d_k, d_v, dropout=dropout)
            for _ in range(n_layers)])
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.scale_emb = scale_emb
        self.d_model = d_model

    def forward(self, src_seq, src_mask=None, return_attns=False):

        """Apply the self-attention stack and optionally collect its attention maps.

        Parameters
        ----------
        src_seq : torch.Tensor
            Floating embeddings of shape (batch, time, d_model).
        src_mask : torch.Tensor or None
            Broadcast-compatible mask with zeros at disallowed attention positions.
            Default is ``None``.
        return_attns : bool
            Return attention weights for each transformer layer as well as the
            encoded sequence. Default is ``False``.

        Returns
        -------
        torch.Tensor or tuple
            Encoded embeddings (batch, time, d_model). When return_attns is true,
            return the embeddings and the attention collection, currently an empty
            list.
        """
        enc_slf_attn_list = []

        # -- Forward
        enc_output = src_seq

        for enc_layer in self.layer_stack:
            enc_output, _ = enc_layer(enc_output, slf_attn_mask=src_mask)

        if return_attns:
            return enc_output, enc_slf_attn_list
        return enc_output


import torch.nn.functional as F


class ScaledDotProductAttention(nn.Module):
    """Scaled dot-product attention with optional masking and dropout.

    Parameters
    ----------
    temperature : float
        Positive divisor of the attention dot products, typically the square
        root of the key width.
    attn_dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.1``.
    """

    def __init__(self, temperature, attn_dropout=0.1):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(attn_dropout)

    def forward(self, q, k, v, mask=None):

        """Attend to value vectors using scaled similarities between query and key
        vectors.

        Parameters
        ----------
        q : torch.Tensor
            Projected queries with trailing dimensions (queries, key_features).
        k : torch.Tensor
            Projected keys with trailing dimensions (keys, key_features).
        v : torch.Tensor
            Projected values with trailing dimensions (keys, value_features).
        mask : torch.Tensor or None
            Optional Boolean or byte attention mask, interpreted by the receiving
            layer. Default is ``None``.

        Returns
        -------
        tuple of torch.Tensor
            Context (batch, heads, queries, value_features) and weights (batch,
            heads, queries, keys).
        """
        attn = torch.matmul(q / self.temperature, k.transpose(2, 3))

        if mask is not None:
            attn = attn.masked_fill(mask == 0, -1e9)

        attn = self.dropout(F.softmax(attn, dim=-1))
        output = torch.matmul(attn, v)

        return output, attn

''' Define the sublayers in encoder/decoder layer '''

class MultiHeadAttention(nn.Module):
    """Multi-head projection, attention and residual normalization.

    Parameters
    ----------
    n_head : int
        Positive number of attention heads. Equal-width head splits require
        divisible embedding widths.
    d_model : int
        Width of the embedding.
    d_k : int
        Per-head width of the corresponding attention projection.
    d_v : int
        Per-head width of the corresponding attention projection.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.1``.
    """

    def __init__(self, n_head, d_model, d_k, d_v, dropout=0.1):
        """See the class documentation for initialization parameters."""
        super().__init__()

        self.n_head = n_head
        self.d_k = d_k
        self.d_v = d_v

        self.w_qs = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_ks = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_vs = nn.Linear(d_model, n_head * d_v, bias=False)
        self.fc = nn.Linear(n_head * d_v, d_model, bias=False)

        self.attention = ScaledDotProductAttention(temperature=d_k ** 0.5)

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)


    def forward(self, q, k, v, mask=None):

        """Project queries, keys and values and apply attention in each head.

        Parameters
        ----------
        q : torch.Tensor
            Queries of shape (batch, queries, d_model).
        k : torch.Tensor
            Keys of shape (batch, keys, d_model).
        v : torch.Tensor
            Values of shape (batch, keys, d_model).
        mask : torch.Tensor or None
            Optional Boolean or byte attention mask, interpreted by the receiving
            layer. Default is ``None``.

        Returns
        -------
        tuple of torch.Tensor
            Context (batch, queries, d_model) and weights (batch, heads, queries,
            keys).
        """
        d_k, d_v, n_head = self.d_k, self.d_v, self.n_head
        sz_b, len_q, len_k, len_v = q.size(0), q.size(1), k.size(1), v.size(1)

        residual = q

        # Pass through the pre-attention projection: b x lq x (n*dv)
        # Separate different heads: b x lq x n x dv
        q = self.w_qs(q).view(sz_b, len_q, n_head, d_k)
        k = self.w_ks(k).view(sz_b, len_k, n_head, d_k)
        v = self.w_vs(v).view(sz_b, len_v, n_head, d_v)

        # Transpose for attention dot product: b x n x lq x dv
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        if mask is not None:
            mask = mask.unsqueeze(1)   # For head axis broadcasting.

        q, attn = self.attention(q, k, v, mask=mask)

        # Transpose to move the head dimension back: b x lq x n x dv
        # Combine the last two dimensions to concatenate all the heads together: b x lq x (n*dv)
        q = q.transpose(1, 2).contiguous().view(sz_b, len_q, -1)
        q = self.dropout(self.fc(q))
        q += residual

        q = self.layer_norm(q)

        return q, attn


class PositionwiseFeedForward(nn.Module):
    """Two affine layers with a ReLU, dropout and a normalized residual.

    Parameters
    ----------
    d_in : int
        Input and output width of the positionwise sublayer.
    d_hid : int
        Hidden width of the feed-forward sublayer.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.1``.
    """

    def __init__(self, d_in, d_hid, dropout=0.1):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.w_1 = nn.Linear(d_in, d_hid) # position-wise
        self.w_2 = nn.Linear(d_hid, d_in) # position-wise
        self.layer_norm = nn.LayerNorm(d_in, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        """Apply the feed-forward sublayer to each position independently.

        Parameters
        ----------
        x : torch.Tensor
            Floating embeddings with d_in on the last axis, typically (batch, time,
            d_in).

        Returns
        -------
        torch.Tensor
            Computed embeddings with the same shape as x.
        """
        residual = x

        x = self.w_2(F.relu(self.w_1(x)))
        x = self.dropout(x)
        x += residual

        x = self.layer_norm(x)

        return x


import math

class Gating(nn.Module):
    """Weight and combine embedded transformer streams.

    Parameters
    ----------
    m : int
        Feature width of the last axis of the input signal.
    d_model : int
        Width of the embedding.
    seq_len : int
        Number of time steps expected per sequence.
    kernel_size : int
        Width of the temporal kernel in samples at the layer input. Default is
        ``3``.
    """
    def __init__(self, m,d_model, seq_len, kernel_size=3): # 128,128
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.m = m
        self.seq_len = seq_len
        # the reset gate r_i
        self.W_r = nn.Parameter(torch.Tensor(m, m))
        self.V_r = nn.Parameter(torch.Tensor(m, m))
        self.b_r = nn.Parameter(torch.Tensor(m))

        # the update gate u_i
        self.W_u = nn.Parameter(torch.Tensor(m, m))
        self.V_u = nn.Parameter(torch.Tensor(m, m))
        self.b_u = nn.Parameter(torch.Tensor(m))

        # the output
        self.W_e = nn.Parameter(torch.Tensor(m, d_model))
        self.b_e = nn.Parameter(torch.Tensor(d_model))

        self.init_weights()

        self.cnn_layers = nn.Sequential(
            nn.Conv1d(seq_len,seq_len, kernel_size=kernel_size, stride=1, padding=kernel_size // 2),
        )
        

    def init_weights(self):
        """Initialize the learnable weights."""
        stdv = 1.0 / math.sqrt(self.m)
        for weight in self.parameters():
            weight.data.uniform_(-stdv, stdv)

    def forward(self, x):

        """Compute a weighted combination of embedded transformer streams.

        Parameters
        ----------
        x : torch.Tensor
            Floating signal of shape (batch, seq_len, m). The convolution slides
            along the final axis and treats sequence positions as its input
            channels.

        Returns
        -------
        torch.Tensor
            Gated embeddings of shape (batch, seq_len, d_model).
        """
        x = x
        x_i = x #only applying the gating on the current row even with the stack of 3 rows cames as input (1,1,30,14)
        h_i = self.cnn_layers(x) # shape becomes 1,1,1,14 as the nn.conv2d has output channel as 1 but the convolution is applied on whole past input (stack of three)
        r_i = torch.sigmoid(torch.matmul(h_i, self.W_r) + torch.matmul(x_i, self.V_r) + self.b_r)
        u_i = torch.sigmoid(torch.matmul(h_i, self.W_u) + torch.matmul(x_i, self.V_u) + self.b_u)
        # the output of the gating mechanism
        hh_i = torch.mul(h_i, u_i) + torch.mul(x_i, r_i)

        return torch.matmul(hh_i, self.W_e) + self.b_e # (the final output is 1,1,1,128 as the encoder has size of 128.)
        
class FixedPositionalEncoding(nn.Module):
    """Add fixed sinusoidal encodings to sequence embeddings.

    Parameters
    ----------
    d_model : int
        Width of the embedding.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.1``.
    max_len : int
        Maximum supported number of positions in the encoding table. Default is
        ``1024``.
    scale_factor : float
        Multiplier on the fixed positional encoding. Default is ``1.0``.
    """

    def __init__(self, d_model, dropout=0.1, max_len=1024, scale_factor=1.0):
        """See the class documentation for initialization parameters."""
        super(FixedPositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)  # positional encoding
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = scale_factor * pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)  # this stores the variable in the state_dict (used for non-trainable variables)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)

    def forward(self, x):
        """Add scaled sinusoidal position encodings and apply dropout.

        Parameters
        ----------
        x : torch.Tensor
            the sequence fed to the positional encoder model (required).

        Returns
        -------
        torch.Tensor
            Position-encoded tensor of shape (batch, positions, d_model).
        """


        #x = x + self.pe[:x.size(0), :]
        x = x.permute(2,0,1)
     
        x = x + self.pe[:x.size(0),:]
        x = self.layer_norm(self.dropout(x))
        return x.transpose(0,1)


class GatedTransformerEncoder(nn.Module):
    """Encode sensor sequences using convolutional gating and temporal
    self-attention.

    Parameters
    ----------
    seq_size : int
        Number of time steps expected per sequence. Default is ``50``.
    patch_size : int
        Legacy patch option retained in the constructor. Feature extraction
        uses its own patch size. Default is ``10``.
    in_chans : int
        Number of input channels. Default is ``14``.
    embed_dim : int
        Width of the embedding. Default is ``128``.
    depth : int
        Number of stacked layers or blocks. Default is ``2``.
    num_heads : int
        Positive number of attention heads. Equal-width head splits require
        divisible embedding widths. Default is ``4``.
    decoder_embed_dim : int
        Legacy decoder setting accepted by the constructor for compatibility.
        Default is ``50``.
    decoder_depth : int
        Legacy decoder setting accepted by the constructor for compatibility.
        Default is ``8``.
    decoder_num_heads : int
        Legacy decoder setting accepted by the constructor for compatibility.
        Default is ``4``.
    norm_layer : callable
        Legacy normalization factory. Active blocks use their own layer
        normalization. Default is ``nn.LayerNorm``.
    batch_size : int
        Legacy constructor option. The forward pass uses the input batch size.
        Default is ``20``.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    head_hidden : int or None
        Width of the corresponding hidden layer. Default is ``50``.
    head_output : int
        Width of the final embedding before the RUL readout. Default is ``10``.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.1``.
    max_positions : int
        Maximum supported number of positions in the encoding table. Default is
        ``1024``.
    gating_kernel : int
        Width of the temporal kernel in samples at the layer input. Default is
        ``3``.
    """
    def __init__(self, seq_size=50, patch_size=10, in_chans=14,
                 embed_dim=128, depth=2, num_heads=4,
                 decoder_embed_dim=50, decoder_depth=8, decoder_num_heads=4,
                 norm_layer=nn.LayerNorm, batch_size=20, feature_extractor=None,
                 head_hidden=50, head_output=10, dropout=0.1, max_positions=1024, gating_kernel=3):
        """See the class documentation for initialization parameters."""
        super().__init__()
        # --------------------------------------------------------------------------
        # MAE encoder specifics
        #self.patch_embed = PatchEmbedRUL(seq_size, patch_size, in_chans, embed_dim)#50, 10, 14, 128


        self.feature_extractor = feature_extractor
        input_size = in_chans
        if feature_extractor is not None:
            input_size = feature_extractor.output_channels(in_chans)

        in_chans = input_size
        if feature_extractor is not None:
            seq_size = feature_extractor.output_length(seq_size)

        if embed_dim % 2 or not 1 <= num_heads <= embed_dim:
            raise ValueError("Transformer positional encoding requires an even embed_dim and valid num_heads")
        if seq_size > max_positions or gating_kernel % 2 == 0:
            raise ValueError("Transformer requires enough positions and an odd gating kernel")
        self.patch_size = patch_size
        self.seq_size = seq_size
        self.embed_dim = embed_dim
        self.input_size = in_chans


        #self.norm = nn.BatchNorm1d(input_size)
        self.norm = nn.LayerNorm(in_chans)

        self.fd = feature_extractor is not None

        self.seq_tf = nn.Sequential(
            nn.Linear(in_features=seq_size*embed_dim, out_features=head_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(in_features=head_hidden, out_features=head_output),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
        )

        self.gating = Gating(in_chans, embed_dim, seq_size, gating_kernel)
        #self.PositionalEncoder = PositionalEncoder(embed_dim)
        self.RULPositionalEncoder = FixedPositionalEncoding(embed_dim, max_len=max_positions, dropout=dropout)

        self.encoder_block = nn.Sequential(Encoder(depth, num_heads,embed_dim//num_heads,embed_dim//num_heads,embed_dim,embed_dim//2, dropout=dropout),
                                            nn.Linear(embed_dim,embed_dim),)
                                           
        self.output_size = head_output
    def initialize_weights(self):
        #w = self.patch_embed.proj.weight.data
        #torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        #torch.nn.init.normal_(self.mask_token, std=.02)

        # initialize nn.Linear and nn.LayerNorm
        """Initialize the network weights."""
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # we use xavier_uniform following official JAX ViT:
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_encoder(self, x):
        """Apply positional encoding and transformer blocks to gated embeddings.

        Parameters
        ----------
        x : torch.Tensor
            Gated embeddings of shape (batch, time, embed_dim).

        Returns
        -------
        torch.Tensor
            Encoded sequence of shape (batch, time, embed_dim).
        """
        x = self.RULPositionalEncoder(x.transpose(1,2)) 
        enc_x = self.encoder_block(x)
        return enc_x


    def forward(self, seq):
        """Return the gated sensor-window embedding.

        Parameters
        ----------
        seq : torch.Tensor
            Floating signal windows of shape (batch, time, channels), extracted and
            normalized if configured.

        Returns
        -------
        torch.Tensor
            Window embeddings of shape (batch, head_output).
        """
        if self.fd:
            seq = self.norm(self.feature_extractor(seq))
        latent = self.forward_encoder(self.gating(seq))
        return self.seq_tf(latent.reshape(-1, self.seq_size * self.embed_dim))
