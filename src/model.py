import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HypergraphConv
from modules import *
from typing import List


class Predictor(nn.Module):
    def __init__(self, d_input: int, d_hidden: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(3 * d_input, d_hidden),  # [d1,d2,s, d1*d2,d1*s,d2*s]
            nn.ReLU(),
            nn.Linear(d_hidden, 1),
        )

    def forward(self, node_embeddings: torch.Tensor, triples_idx: List[tuple]):
        d1 = node_embeddings[triples_idx[:, 0]]
        d2 = node_embeddings[triples_idx[:, 1]]
        s = node_embeddings[triples_idx[:, 2]]
        feats = torch.cat([d1, d2, s], dim=-1)
        return self.mlp(feats).squeeze(-1)


class PredictorCrossAttention(nn.Module):
    def __init__(
        self, d_input: int, d_hidden: int = 256, n_heads: int = 4, dropout: float = 0.1
    ):
        super().__init__()
        self.cross_attn = CrossAttention(
            d_model=d_input, n_heads=n_heads, dropout=dropout
        )
        self.mlp = nn.Sequential(
            nn.Linear(3 * d_input, d_hidden),  # [d1,d2,s, d1*d2,d1*s,d2*s]
            nn.ReLU(),
            nn.Linear(d_hidden, 1),
        )

    def forward(self, node_embeddings: torch.Tensor, triples_idx: List[tuple]):
        d1 = node_embeddings[triples_idx[:, 0]]
        d2 = node_embeddings[triples_idx[:, 1]]
        s = node_embeddings[triples_idx[:, 2]]

        query_s = s.unsqueeze(1)  # [B,1,D]
        context_d = torch.stack([d1, d2], dim=1)  # [B,2,D]
        s_out, w_side = self.cross_attn(query_s, context_d)  # [B,1,D]

        query_d1 = d1.unsqueeze(1)
        context_d1 = torch.stack([d2, s], dim=1)
        d1_out, _ = self.cross_attn(query_d1, context_d1)

        query_d2 = d2.unsqueeze(1)
        context_d2 = torch.stack([d1, s], dim=1)
        d2_out, _ = self.cross_attn(query_d2, context_d2)

        feats = torch.cat(
            [s_out.squeeze(1), d1_out.squeeze(1), d2_out.squeeze(1)], dim=-1
        )

        score = self.mlp(feats).squeeze(-1)
        return score


class HGNN(nn.Module):
    def __init__(
        self,
        d_drugs: int,
        d_sides: int,
        hidden_dim: int,
        out_dim: int,
        dropout_rate: float,
        no_layers: int = 3,
    ):
        super().__init__()
        self.proj_drug = nn.Linear(d_drugs, hidden_dim, bias=False)
        self.proj_side = nn.Linear(d_sides, hidden_dim, bias=False)


        # self.conv1 = HypergraphConv(hidden_dim, hidden_dim)
        # self.norm1 = nn.LayerNorm(hidden_dim)

        # self.conv2 = HypergraphConv(hidden_dim, out_dim)
        # self.norm2 = nn.LayerNorm(hidden_dim)

        # self.conv3 = HypergraphConv(hidden_dim, out_dim)
        # self.norm3 = nn.LayerNorm(out_dim)

        # self.act = nn.ReLU()
        # self.dropout = nn.Dropout(dropout_rate)

    def forward(
        self, drug_x, side_x, hyperedge_index: torch.Tensor
    ):  # [2, n_hyperedge]
        drug_h = self.proj_drug(drug_x)  # [n_drug, hidden_dim]
        side_h = self.proj_side(side_x)  # [n_side, hidden_dim]

        node_features = torch.cat([drug_h, side_h], dim=0)  # [n_node, hidden_dim]

        # h = self.conv1(x=node_features, hyperedge_index=hyperedge_index)
        # h = node_features + h
        # h = self.norm1(h)
        # h = self.act(h)
        # h = self.dropout(h)

        # h = self.conv2(x=h, hyperedge_index=hyperedge_index)
        # h = node_features + h
        # h = self.norm2(h)
        # h = self.act(h)
        # h = self.dropout(h)

        # h = self.conv3(x=h, hyperedge_index=hyperedge_index)
        # h = self.norm3(h)
        # h = self.act(h)
        # h = self.dropout(h)

        return node_features
