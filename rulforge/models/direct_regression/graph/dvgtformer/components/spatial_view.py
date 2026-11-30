"""Compatibility for the historical spatial graph-attention block."""
from .graph_view_attention import GraphViewAttention


class SVGTformer(GraphViewAttention):
    """Apply the spatial view using the historical constructor."""

    temporal = False

    def __init__(self, num_nodes, time_length, d_model, num_heads, lambda_param, d_ff, dropout):
        super().__init__(time_length + 1, d_model, num_heads, lambda_param, d_ff, dropout, temporal=False)

    def forward(self, X, A_spat):
        return super().forward(X, A_spat)
