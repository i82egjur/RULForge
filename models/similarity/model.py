import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadSelfAttention(nn.Module):
    def __init__(self,
                 embed_dim: int,
                 num_heads: int,
                 dropout: float = 0.1):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # learned projections
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

        # layer norm for the residual
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        x: [B, T, D]
        mask: [B, T] boolean, True=keep, False=mask out
        """
        B, T, D = x.shape

        # project to multi-heads
        q = self.q_proj(x)  # [B, T, D]
        k = self.k_proj(x)
        v = self.v_proj(x)

        # reshape for heads
        # [B, T, num_heads, head_dim] -> [B, num_heads, T, head_dim]
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1))  # [B, h, T, T]
        scores = scores / math.sqrt(self.head_dim)

        if mask is not None:
            # mask: [B, T] -> [B, 1, 1, T]
            mask = mask.unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(~mask, float('-inf'))

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        # apply to values
        context = torch.matmul(attn, v)  # [B, h, T, head_dim]
        # reassemble heads -> [B, T, D]
        context = context.transpose(1, 2).contiguous().view(B, T, D)
        out = self.out_proj(context)
        out = self.dropout(out)

        # residual + layer norm
        return self.norm(x + out)


class SMSAE(nn.Module):
    def __init__(self, input_dim, hidden_dims,  num_heads, dropout=0.2):
        """
        Supervised Multi-head Self-Attention AutoEncoder.

        cfg must provide:
          - input_dim: number of sensor channels F
          - hidden_dims: List[int], e.g. [1280, 320, 80, 20, 10, 5, 2]
          - num_heads: number of attention heads
          - dropout: dropout probability
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.num_heads = num_heads
        self.dropout = dropout

        # Encoder: sequence of attention + linear blocks
        enc_dims = [self.input_dim] + self.hidden_dims
        self.encoder_layers = nn.ModuleList()
        for d_in, d_out in zip(enc_dims[:-1], enc_dims[1:]):
            block = nn.Sequential(
                MultiHeadSelfAttention(embed_dim=d_in,
                                       num_heads=self.num_heads,
                                       dropout=self.dropout),
                nn.Linear(d_in, d_out),
                nn.LayerNorm(d_out),
                nn.Dropout(self.dropout),
                nn.ReLU()
            )
            self.encoder_layers.append(block)

        # supervised latent: project last encoder dim to 1 per timestep
        self.latent_proj = nn.Linear(self.hidden_dims[-1], 1)

        # Decoder: mirror of encoder
        dec_dims = [1] + list(reversed(self.hidden_dims)) + [self.input_dim]
        self.decoder_layers = nn.ModuleList()
        for d_in, d_out in zip(dec_dims[:-1], dec_dims[1:]):
            block = nn.Sequential(
                nn.Linear(d_in, d_out),
                nn.LayerNorm(d_out),
                nn.Dropout(self.dropout),
                nn.ReLU(),
                # apply attention only if feature dim > 1
                *([MultiHeadSelfAttention(embed_dim=d_out,
                                           num_heads=self.num_heads,
                                           dropout=self.dropout)]
                  if d_out > 1 else [])
            )
            self.decoder_layers.append(block)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None):
        """
        x: [B, T, F]
        mask: [B, T]
        Returns:
          x_recon: [B, T, F]
          l_pred:  [B, T, 1]
        """
        h = x
        # Encoder: para cada bloque secuencial, aplicamos cada sub-módulo
        for block in self.encoder_layers:
            for module in block:
                if isinstance(module, MultiHeadSelfAttention):
                    h = module(h, mask)   # atención recibe el mask
                else:
                    h = module(h)         # los demás módulos no

        # Proyección latente supervisada
        l_pred = self.latent_proj(h)  # [B, T, 1]

        # Decoder
        d = l_pred
        for block in self.decoder_layers:
            for module in block:
                if isinstance(module, MultiHeadSelfAttention):
                    d = module(d, mask)
                else:
                    d = module(d)

        x_recon = d  # [B, T, F]
        return x_recon, l_pred