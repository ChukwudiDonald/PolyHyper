import torch
import torch.nn as nn

class CrossAttention(nn.Module):
    """
    Standard multi-head cross-attention module.
    Q comes from one set (queries), K and V from another set (keys/values).
    """
    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=d_model,
                                          num_heads=n_heads,
                                          dropout=dropout,
                                          batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: torch.Tensor, context: torch.Tensor):
        """
        query:   [B, Lq, D]
        context: [B, Lc, D]
        """
        attn_out, attn_weights = self.attn(query, context, context)  # Q,K,V
        out = self.norm(query + self.dropout(attn_out))
        return out, attn_weights