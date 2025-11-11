import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HypergraphConv
from modules import *
from typing import List
from peft import LoraConfig, get_peft_model
from transformers import (
    RobertaModel,
    RobertaTokenizer,
    AutoTokenizer,
    AutoModel,
)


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
    ):
        super().__init__()
        self.proj_drug = nn.Linear(d_drugs, hidden_dim, bias=False)
        self.proj_side = nn.Linear(d_sides, hidden_dim, bias=False)

        # self.conv1 = HypergraphConv(hidden_dim, hidden_dim)
        # self.norm1 = nn.LayerNorm(hidden_dim)

        # self.conv2 = HypergraphConv(hidden_dim, hidden_dim)
        # self.norm2 = nn.LayerNorm(hidden_dim)

        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)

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

        return node_features


class DrugEncoder(nn.Module):
    def __init__(self, smiles_list, device, cfg):
        super().__init__()
        self.encoder_type = cfg["encoder_type"]
        self.embedding_layer = cfg["embedding_layer"]
        self.pooling = cfg["pooling"]

        if self.encoder_type == "chemberta":
            self.tokenizer = RobertaTokenizer.from_pretrained(
                "DeepChem/ChemBERTa-77M-MLM"
            )
            base = RobertaModel.from_pretrained("DeepChem/ChemBERTa-77M-MLM")
            base.train()
        else:
            raise ValueError(f"{cfg['encoder_type']} is not supported!")

        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["query", "key", "value", "dense"],
            bias="none",
            task_type="FEATURE_EXTRACTION",
        )
        self.model = get_peft_model(base, lora_cfg)

        tokens = self.tokenizer(
            smiles_list,
            add_special_tokens=True,
            max_length=cfg["max_len"],
            padding=cfg["padding"],
            return_attention_mask=True,
            truncation=cfg["truncation"],
            return_tensors="pt",
        )

        self.register_buffer("input_ids", tokens["input_ids"], persistent=False)
        self.register_buffer(
            "attention_mask", tokens["attention_mask"], persistent=False
        )

    def forward(self):
        outputs = self.model(
            input_ids=self.input_ids,
            attention_mask=self.attention_mask,
            output_hidden_states=True,
        )

        if self.encoder_type in ["chemberta", "sapbert"]:
            if self.embedding_layer == "first_last":
                H = outputs.hidden_states[-1] + outputs.hidden_states[1]
            elif self.embedding_layer == "last":
                H = outputs.hidden_states[-1]  # [B, S, H]
            elif self.embedding_layer == "last2":
                H = outputs.hidden_states[-1] + outputs.hidden_states[-2]
            elif self.embedding_layer == "cls":
                raise NotImplementedError(self.embedding_layer)
            else:
                raise ValueError(f"Embedding Layer not found: {self.embedding_layer}")

            if self.pooling == "mean":
                # TODO check this
                attention_mask = self.attention_mask  # [B, S]
                sent_emb = (H * attention_mask.unsqueeze(-1)).sum(
                    1
                ) / attention_mask.sum(1).unsqueeze(
                    -1
                )  # [B, H]

            return sent_emb  # [B, H]


class SideEncoder(nn.Module):
    def __init__(self, side_terms, device, cfg):
        super().__init__()
        self.encoder_type = cfg["encoder_type"]
        self.embedding_layer = cfg["embedding_layer"]
        self.pooling = cfg["pooling"]

        if self.encoder_type == "sapbert":
            model_name = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            base = AutoModel.from_pretrained(model_name)
            base = base.train()
        else:
            raise ValueError(f"{self.encoder_type} is not supported!")

        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["query", "key", "value", "dense"],
            bias="none",
            task_type="FEATURE_EXTRACTION",
        )
        self.model = get_peft_model(base, lora_cfg)

        tokens = self.tokenizer(
            side_terms,
            add_special_tokens=True,
            max_length=cfg["max_len"],
            padding=cfg["padding"],
            return_attention_mask=True,
            truncation=cfg["truncation"],
            return_tensors="pt",
        )

        self.register_buffer("input_ids", tokens["input_ids"], persistent=False)
        self.register_buffer(
            "attention_mask", tokens["attention_mask"], persistent=False
        )

    def forward(self):
        outputs = self.model(
            input_ids=self.input_ids,
            attention_mask=self.attention_mask,
            output_hidden_states=True,
        )

        if self.encoder_type in ["sapbert"]:
            if self.embedding_layer == "first_last":
                H = outputs.hidden_states[-1] + outputs.hidden_states[1]
            elif self.embedding_layer == "last":
                H = outputs.hidden_states[-1]  # [B, S, H]
            elif self.embedding_layer == "last2":
                H = outputs.hidden_states[-1] + outputs.hidden_states[-2]
            elif self.embedding_layer == "cls":
                raise NotImplementedError(self.embedding_layer)
            else:
                raise ValueError(f"Embedding Layer not found: {self.embedding_layer}")

            if self.pooling == "mean":
                # TODO check this
                attention_mask = self.attention_mask  # [B, S]
                sent_emb = (H * attention_mask.unsqueeze(-1)).sum(
                    1
                ) / attention_mask.sum(1).unsqueeze(
                    -1
                )  # [B, H]

            return sent_emb  # [B, H]


# class PolyHyper(nn.Module):
#     def __init__(
#         self,
#         d_drugs: int,
#         d_sides: int,
#         hidden_dim: int,
#         out_dim: int,
#         dropout_rate: float,
#         predictor_type: str = "mlp",
#     ):
#         super().__init__()
#         self.hgnn = HGNN(
#             d_drugs=d_drugs,
#             d_sides=d_sides,
#             hidden_dim=hidden_dim,
#             out_dim=out_dim,
#             dropout_rate=dropout_rate,
#         )

#         if predictor_type == "mlp":
#             self.predictor = Predictor(d_input=out_dim)
#         elif predictor_type == "cross_attention":
#             self.predictor = PredictorCrossAttention(d_input=out_dim)
#         else:
#             raise ValueError(f"Unknown predictor type: {predictor_type}")

#     def forward(
#         self, drug_x, side_x, hyperedge_index: torch.Tensor, triples_idx: List[tuple]
#     ):
#         node_embeddings = self.hgnn(drug_x, side_x, hyperedge_index)
#         scores = self.predictor(node_embeddings, triples_idx)
#         return scores
