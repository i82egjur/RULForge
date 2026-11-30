"""Compatibility for the historical temporal graph-attention block."""
from .graph_view_attention import GraphViewAttention


class TVGTformer(GraphViewAttention):
    """Apply the temporal view using the historical constructor."""

    temporal = True

    def __init__(self, num_nodes, time_length, d_model, num_heads, lambda_param, d_ff, dropout):
        super().__init__(num_nodes + 1, d_model, num_heads, lambda_param, d_ff, dropout, temporal=True)

    def forward(self, X, A_temp):
        return super().forward(X, A_temp)
