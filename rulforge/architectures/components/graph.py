"""Graph constructions and layers shared by multiple RUL architectures."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import weight_norm


def pcc_graph_construction(data, min_norm_product=None):
    """Compute the pairwise Pearson correlations of node feature vectors.

    Parameters
    ----------
    data : torch.Tensor
        Floating node feature vectors of shape (batch, nodes, features).
    min_norm_product : float or None
        Positive pairwise norm-product floor for correlation denominators, if
        specified. Default is ``None``.

    Returns
    -------
    torch.Tensor
        Batched Pearson adjacency of shape (batch, nodes, nodes).
    """
    centered = data - data.mean(dim=-1, keepdim=True)
    dot_product = torch.bmm(centered, centered.transpose(1, 2))
    norms = torch.norm(centered, dim=-1, keepdim=True)
    norms_product = torch.bmm(norms, norms.transpose(1, 2))
    if min_norm_product is not None:
        norms_product = norms_product.clamp(min=min_norm_product)
    return dot_product / norms_product


class Chomp1d(nn.Module):
    """Remove right-hand convolution padding along the time axis.

    Parameters
    ----------
    chomp_size : int
        Number of trailing time steps to remove.
    """
    def __init__(self, chomp_size):
        """See the class documentation for initialization parameters."""
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        """Remove the configured number of trailing time steps.

        Parameters
        ----------
        x : torch.Tensor
            Floating channel-first sequences of shape (batch, channels, time).

        Returns
        -------
        torch.Tensor
            Channel-first sequences with chomp_size fewer time steps.
        """
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalConvNet(nn.Module):
    """Stack causal dilated temporal convolutions.

    Parameters
    ----------
    num_inputs : int
        Number of temporal convolution input channels.
    num_channels : sequence of int
        Two channel widths. The second width gives the active convolution
        output channels.
    kernel_size : int
        Width of the temporal kernel in samples at the layer input.
    """
    def __init__(self, num_inputs, num_channels, kernel_size):
        """See the class documentation for initialization parameters."""
        super(TemporalConvNet, self).__init__()

        in_channels0 = num_inputs
        out_channels0 = num_channels[1]
        stride = 1
        dilation0 = 1
        padding0 = (kernel_size - 1) * dilation0

        # These layers are registered by the published model even though the forward
        # uses conv_block1 and conv_block2. Keep initialization order and checkpoint keys.
        self.net0 = nn.Sequential(
            weight_norm(nn.Conv1d(in_channels0, out_channels0, kernel_size, stride=stride, padding=padding0,
                                  dilation=dilation0)),
            nn.ReLU(),
            weight_norm(nn.Conv1d(out_channels0, out_channels0, kernel_size, stride=stride, padding=padding0,
                                  dilation=dilation0)),
            nn.ReLU(),
        )

        self.downsample0 = nn.Conv1d(in_channels0, out_channels0, 1) if in_channels0 != out_channels0 else None
        self.relu = nn.ReLU()

        in_channels1 = num_channels[0]
        out_channels1 = num_channels[1]
        dilation1 = 2
        padding1 = (kernel_size - 1) * dilation1
        self.net1 = nn.Sequential(
            nn.Conv1d(in_channels0, out_channels1, kernel_size, stride=stride, padding=padding1, dilation=dilation1),
            nn.ReLU(),
            nn.Conv1d(out_channels1, out_channels1, kernel_size, stride=stride, padding=padding1, dilation=dilation1),
            nn.ReLU(),
        )
        self.downsample1 = nn.Conv1d(out_channels1, out_channels1, 1) if in_channels1 != out_channels1 else None

        self.conv_block1 = nn.Sequential(
            nn.Conv1d(in_channels0, out_channels0, kernel_size=kernel_size, stride=stride, bias=False, padding=padding0,
                      dilation=dilation0),
            Chomp1d(padding0),
            nn.BatchNorm1d(out_channels0),
            nn.ReLU(),
        )

        self.conv_block2 = nn.Sequential(
            nn.Conv1d(out_channels0, out_channels1, kernel_size=kernel_size, stride=stride, bias=False,
                      padding=padding1, dilation=dilation1),
            Chomp1d(padding1),
            nn.BatchNorm1d(out_channels1),
            nn.ReLU(),
        )

    def forward(self, inputs):
        """Apply the temporal convolution stack in channel-first layout.

        Parameters
        ----------
        inputs : torch.Tensor
            Floating channel-first sequences of shape (batch, channels, time).

        Returns
        -------
        torch.Tensor
            Convolution output of shape (batch, final_channels, time).
        """
        x0 = self.conv_block1(inputs)
        res0 = inputs if self.downsample0 is None else self.downsample0(inputs)
        out_0 = self.relu(x0 + res0)

        x1 = self.conv_block2(out_0)
        res1 = out_0 if self.downsample1 is None else self.downsample1(out_0)
        return self.relu(x1 + res1)[:, :, :]


def dot_graph_construction(node_features):
    ## node features size is (bs, N, dimension)
    ## output size is (bs, N, N)
    """Construct batched adjacency weights from node dot products.

    Parameters
    ----------
    node_features : torch.Tensor
        Floating node feature vectors with shape (batch, nodes, features).

    Returns
    -------
    torch.Tensor
        Batched adjacency of shape (batch, nodes, nodes).
    """
    _, N, _ = node_features.size()

    node_features_1 = torch.transpose(node_features, 1, 2)
    Adj = torch.bmm(node_features, node_features_1)
    eyes_like = torch.eye(N, device=Adj.device, dtype=Adj.dtype).unsqueeze(0)
    eyes_like_inf = eyes_like*1e8
    Adj = F.leaky_relu(Adj-eyes_like_inf)
    Adj = F.softmax(Adj, dim = -1)
    Adj = Adj+eyes_like


    return Adj


class MessagePassing(nn.Module):
    """Project messages at each adjacency power and aggregate across depths.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    output_dim : int
        Number of output features.
    k : int
        Number of graph propagation steps or polynomial terms.
    batch_norm : bool
        Apply batch normalization to aggregated messages. Default is ``False``.
    """

    def __init__(self, input_dim, output_dim, k, batch_norm=False):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.way_multi_field = "sum"
        self.k = k
        self.theta = nn.ModuleList(nn.Linear(input_dim, output_dim) for _ in range(k))
        self.bn1 = nn.BatchNorm1d(output_dim) if batch_norm else None

    def forward(self, features, adjacency):
        """Aggregate projected messages across the configured adjacency powers.

        Parameters
        ----------
        features : torch.Tensor
            Floating node vectors of shape (batch, nodes, features).
        adjacency : torch.Tensor
            Adjacency weights with trailing axes (nodes, nodes), and a leading
            batch axis for batched graphs.

        Returns
        -------
        torch.Tensor
            Updated node features of shape (batch, nodes, output_dim).
        """
        power = adjacency
        messages = []
        for depth, projection in enumerate(self.theta):
            if depth:
                power = torch.bmm(power, adjacency)
            messages.append(projection(torch.bmm(power, features)))
        output = torch.cat(messages, -1) if self.way_multi_field == "cat" else sum(messages)
        if self.bn1 is not None:
            output = self.bn1(output.transpose(-1, -2)).transpose(-1, -2)
        return F.leaky_relu(output)


class ChebNet(nn.Module):
    """Apply graph convolution over Chebyshev polynomial basis terms.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of channels produced by the layer.
    K : int
        Number of graph propagation steps or polynomial terms.
    """
    def __init__(self, in_channels, out_channels, K):
        """See the class documentation for initialization parameters."""
        super(ChebNet, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.K = K

        self.filters = nn.Parameter(torch.Tensor(K, in_channels, out_channels))
        self.reset_parameters()

    def reset_parameters(self):
        """Reinitialize the learnable parameters."""
        nn.init.xavier_uniform_(self.filters)

    def forward(self, x, adj_matrix):
        # x: (bs, N, in_channels)
        # adj_matrix: (bs, N, N)

        # Compute Chebyshev polynomials
        """Apply the learned Chebyshev graph convolution to each node.

        Parameters
        ----------
        x : torch.Tensor
            Floating node values of shape (batch, nodes, in_channels).
        adj_matrix : torch.Tensor
            Adjacency weights with trailing axes (nodes, nodes), and a leading
            batch axis for batched graphs.

        Returns
        -------
        torch.Tensor
            Updated node features of shape (batch, nodes, out_channels).
        """
        Tx_0 = x  # T0(x)
        Tx_1 = torch.bmm(adj_matrix, x)  # T1(x)

        out = torch.matmul(Tx_0, self.filters[0])
        if self.K > 1:
            out += torch.matmul(Tx_1, self.filters[1])

        for k in range(2, self.K):
            Tx_2 = 2 * torch.bmm(adj_matrix, Tx_1) - Tx_0  # T_k(x) = 2 * A * T_{k-1}(x) - T_{k-2}(x)
            out += torch.matmul(Tx_2, self.filters[k])
            Tx_0, Tx_1 = Tx_1, Tx_2

        return out


class Bi_LSTM_Standard(nn.Module):
    """Run a bidirectional LSTM over per-node temporal features.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    num_hidden : int
        Width of the hidden representation.
    time_length : int
        Number of time steps expected per sequence.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.2``.
    """
    def __init__(self,  input_dim, num_hidden,time_length, dropout=0.2):
        """Initialize the Bi LSTM Standard component.

        Parameters
        ----------
        input_dim : int
            Width of each input feature vector.
        num_hidden : int
            Width of the hidden representation.
        time_length : int
            Number of time steps expected per sequence.
        dropout : float
            Drop probability in [0, 1] for the corresponding layer during training.
            Default is ``0.2``.
        """
        super(Bi_LSTM_Standard, self).__init__()
        # num_hidden = 64
        self.input_dim = input_dim

        self.time_length = time_length
        self.bi_lstm1 = nn.LSTM(input_size=self.input_dim,
                                hidden_size=num_hidden,
                                num_layers=1,
                                batch_first=True,
                                dropout=0,
                                bidirectional=True)
        self.drop1 = nn.Dropout(p=dropout)

        self.bi_lstm2 = nn.LSTM(input_size=num_hidden,
                                hidden_size=num_hidden*2,
                                num_layers=1,
                                batch_first=True,
                                dropout=0,
                                bidirectional=True)
        self.drop2 = nn.Dropout(p=dropout)

        self.bi_lstm3 = nn.LSTM(input_size=num_hidden*2,
                                hidden_size=num_hidden,
                                num_layers=1,
                                batch_first=True,
                                bidirectional=True)

        self.drop3 = nn.Dropout(p=dropout)


    def forward(self, x):
        ### size of x is (time_length, Bs, dimension)
        """Encode a temporal sequence with the bidirectional recurrent layer.

        Parameters
        ----------
        x : torch.Tensor
            Floating input of shape (batch_axis, sequence_axis, input_dim), as
            interpreted by the batch-first Torch LSTMs.

        Returns
        -------
        torch.Tensor
            Features with the original first two axes and a final width of
            num_hidden.
        """
        x, _ = self.bi_lstm1(x)
        x_split = torch.split(x, (x.shape[2] // 2), 2)
        x = x_split[0] + x_split[1]
        x, _ = self.bi_lstm2(x)
        x_split = torch.split(x, (x.shape[2] // 2), 2)
        x = x_split[0] + x_split[1]
        x = self.drop2(x)

        x2, _ = self.bi_lstm3(x)
        # x2_presp = torch.split(x2, 1, 1)
        x2_presp = x2

        x2_split = torch.split(x2_presp, (x2_presp.shape[2] // 2), 2)
        x2 = x2_split[0] + x2_split[1]
        x2 = self.drop3(x2)


        return F.leaky_relu(x2)


class GraphAttentionLayer(nn.Module):
    """Aggregate adjacent node features with learned attention.

    Parameters
    ----------
    in_features : int
        Number of input features.
    out_features : int
        Number of output features.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
    alpha : float
        Negative slope of the Leaky ReLU used for graph attention logits.
        Default is ``0.1``.
    factorized : bool
        Compute additive attention terms without explicitly concatenating node
        pairs. Default is ``False``.
    """
    def __init__(self, in_features, out_features, dropout, alpha=0.1, factorized=False):
        """See the class documentation for initialization parameters."""
        super(GraphAttentionLayer, self).__init__()
        self.in_features = in_features
        self.factorized = factorized
        self.out_features = out_features
        self.dropout = dropout
        self.alpha = alpha

        self.linear = nn.Linear(in_features, out_features)
        self.attention = nn.Linear(2 * out_features, 1)
        self.leakyrelu = nn.LeakyReLU(self.alpha)

    def forward(self, h, adj):
        """Weight softmax attention by adjacency and aggregate the projected
        neighbors.

        Parameters
        ----------
        h : torch.Tensor
            Floating node vectors of shape (batch, nodes, features).
        adj : torch.Tensor
            Adjacency weights with trailing axes (nodes, nodes), and a leading
            batch axis for batched graphs.

        Returns
        -------
        torch.Tensor
            Attention-aggregated node features of shape (batch, nodes,
            out_features).
        """
        Wh = self.linear(h)  # bs, N, out_features
        e = self._prepare_attentional_mechanism_input(Wh)

        attention = F.softmax(e, dim=2)
        attention = F.dropout(attention, self.dropout, training=self.training)

        # Multiply attention coefficients by the adjacency matrix

        attention = attention * adj

        h_prime = torch.matmul(attention, Wh)

        return h_prime

    def _prepare_attentional_mechanism_input(self, Wh):
        if self.factorized:
            left, right = self.attention.weight.split(self.out_features, dim=1)
            source = F.linear(Wh, left, self.attention.bias)
            target = F.linear(Wh, right).transpose(1, 2)
            return self.leakyrelu(source + target)
        bs, N, out_features = Wh.size()
        Wh1 = Wh.unsqueeze(2).repeat(1, 1, N, 1).view(bs, N * N, out_features)
        Wh2 = Wh.unsqueeze(1).repeat(1, N, 1, 1).view(bs, N * N, out_features)
        e = torch.cat([Wh1, Wh2], dim=2)
        e = self.leakyrelu(self.attention(e)).view(bs, N, N)

        return e

class GAT(nn.Module):
    """Average independently parameterized graph attention heads.

    Parameters
    ----------
    nfeat : int
        Number of input features.
    nout : int
        Number of output features.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
    nheads : int
        Positive number of attention heads. Equal-width head splits require
        divisible embedding widths.
    factorized : bool
        Compute additive attention terms without explicitly concatenating node
        pairs. Default is ``False``.
    relu : bool
        Apply the indicated activation to the aggregated node features. Default
        is ``False``.
    """
    def __init__(self, nfeat, nout, dropout, nheads, factorized=False, relu=False):
        """See the class documentation for initialization parameters."""
        super(GAT, self).__init__()
        self.dropout = dropout
        self.relu = relu
        self.attentions = [GraphAttentionLayer(nfeat, nout, dropout=dropout, factorized=factorized) for _ in range(nheads)]
        for i, attention in enumerate(self.attentions):
            self.add_module('attention_{}'.format(i), attention)

    def forward(self, x, adj):
        """Average head outputs and apply ReLU if configured.

        Parameters
        ----------
        x : torch.Tensor
            Floating node values of shape (batch, nodes, input_features).
        adj : torch.Tensor
            Adjacency weights with trailing axes (nodes, nodes), and a leading
            batch axis for batched graphs.

        Returns
        -------
        torch.Tensor
            Mean over graph attention heads, with shape (batch, nodes, nout).
        """
        x = torch.stack([att(x, adj) for att in self.attentions], dim=0)
        x = x.mean(0)
        return F.relu(x) if self.relu else x


class GCNLayer(nn.Module):
    """Project adjacency-aggregated node features.

    Parameters
    ----------
    in_features : int
        Number of input features.
    out_features : int
        Number of output features.
    leaky_relu : bool
        Apply the indicated activation to the aggregated node features. Default
        is ``False``.
    """
    def __init__(self, in_features, out_features, leaky_relu=False):
        """See the class documentation for initialization parameters."""
        super(GCNLayer, self).__init__()
        self.leaky_relu = leaky_relu
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, X, A):
        # Add self-loops to the adjacency matrix

        """Project and aggregate node features using the adjacency.

        Parameters
        ----------
        X : torch.Tensor
            Floating node values of shape (batch, nodes, input_features).
        A : torch.Tensor
            Adjacency weights with trailing axes (nodes, nodes), and a leading
            batch axis for batched graphs.

        Returns
        -------
        torch.Tensor
            Projected graph features of shape (batch, nodes, out_features).
        """
        A = A + torch.eye(A.size(1)).to(A.device)
        # Normalize the adjacency matrix
        D = torch.diag_embed(torch.sum(A, dim=-1) ** -0.5)
        A_hat = torch.bmm(D, torch.bmm(A, D))
        AX = torch.bmm(A_hat, X)
        out = self.linear(AX)
        return F.leaky_relu(out) if self.leaky_relu else out
