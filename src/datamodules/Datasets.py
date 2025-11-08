import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import os
from typing import List, Literal, Optional, Union
import sys
import requests
from tqdm import tqdm
from requests.auth import HTTPBasicAuth
from transformers import (
    RobertaModel,
    RobertaTokenizer,
    AutoTokenizer,
    AutoModel,
)
from transformers.models.bert.configuration_bert import BertConfig
from accelerate import Accelerator
from utils.logger import get_logger

accelerator = Accelerator()


@torch.no_grad()
def encode_with_huggingface_models(
    sequences: List[str],
    model,
    tokenizer,
    embedding_layer: str,
    max_len: int,
    pooling: bool,
    device: torch.device,
    model_type: str,
    padding: str = "max_length",
    truncation: bool = True,
) -> torch.Tensor:
    tokens = tokenizer(
        sequences,
        add_special_tokens=True,
        max_length=max_len,
        padding=padding,
        return_attention_mask=True,
        truncation=truncation,
        return_tensors="pt",
    )

    tokens = tokens.to(device)  # [B, S]
    with torch.no_grad():
        outputs = model(  # dict: loss, logits, hidden_states
            input_ids=tokens["input_ids"],
            attention_mask=tokens["attention_mask"],
            output_hidden_states=True,
        )

    if model_type in ["chemberta", "sapbert"]:
        if embedding_layer == "first_last":
            sequence_tok_embed = outputs.hidden_states[-1] + outputs.hidden_states[1]
        elif embedding_layer == "last":
            sequence_tok_embed = outputs.hidden_states[-1]  # [B, S, H]
        elif embedding_layer == "last2":
            sequence_tok_embed = outputs.hidden_states[-1] + outputs.hidden_states[-2]
        elif embedding_layer == "cls":
            raise NotImplementedError(embedding_layer)
        else:
            raise ValueError(f"Embedding Layer not found: {embedding_layer}")
    result = sequence_tok_embed

    if pooling:
        attention_mask = tokens["attention_mask"]  # [B, S]
        sent_emb = (sequence_tok_embed * attention_mask.unsqueeze(-1)).sum(
            1
        ) / attention_mask.sum(-1).unsqueeze(
            -1
        )  # [B, H]
        result = sent_emb

    return result


class DrugDataset(Dataset):
    def __init__(
        self,
        unique_drug_ids: list[str],
        embeddings_path: str,
        device,
        cfg_drug,
        smiles_path: Optional[str] = None,
    ):
        self.device = device

        if cfg_drug["retrieve_smiles"]:
            drug_smiles = self._get_smiles_from_pubchem(
                drug_list=unique_drug_ids,
                id_type="drug_cid",
                out_path=smiles_path,
            )
        else:
            drug_smiles = pd.read_csv(smiles_path)

        # cfg_drug_encoding = cfg_drug["encoding"]
        # if cfg_drug_encoding["do_encoding"]:
        #     drugs = self._encode_smiles(
        #         drug_smiles=drug_smiles,
        #         out_path=embeddings_path,
        #         max_len=cfg_drug_encoding["max_len"],
        #         pooling=cfg_drug_encoding["pooling"],
        #         encoder_type=cfg_drug_encoding["encoder_type"],
        #         embedding_layer=cfg_drug_encoding["embedding_layer"],
        #         batch_size=cfg_drug_encoding["batch_size"],
        #     )
        #     print("SMILES features saved successfully!")
        # else:
        #     print("Started loading embeddings...")
        #     drugs = pd.read_parquet(embeddings_path)
        #     print("Loaded the SMILES features!")

        items = {}
        for id, row in drug_smiles.iterrows():
            items[id] = {
                "drug_id": row['drug_id'],
                "smiles": row['smiles'],
                # "embedding": row['embedding'],
            }

        self.items = items

    def _get_smiles_from_pubchem(
        self, drug_list: list[str], id_type, max_retries=3, delay=0.2, out_path=None
    ) -> pd.DataFrame:
        import time

        records = []
        errors = []
        for drug in tqdm(drug_list):
            if id_type == "drug_name":
                url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{drug}/property/CanonicalSMILES/JSON"
            elif id_type == "drug_cid":
                url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{drug}/property/CanonicalSMILES/JSON"
            else:
                raise NotImplementedError("Not Supported Drug Format.")

            for attempt in range(max_retries):
                try:
                    response = requests.get(url, timeout=5)
                    response.raise_for_status()
                    data = response.json()
                    smiles = data["PropertyTable"]["Properties"][0][
                        "ConnectivitySMILES"
                    ]
                    records.append({"drug_id": f"CID{drug}", "smiles": smiles})
                    break
                except requests.exceptions.RequestException as e:
                    if attempt == max_retries - 1:
                        errors.append(drug)
                        print(f"Error fetching {drug}: {e}")
                    else:
                        time.sleep(delay * (2**attempt))

            time.sleep(delay)  # avoid rate-limiting

        records = pd.DataFrame(records)
        if out_path is not None:
            records.to_csv(out_path, index=False)

        return records

    def _encode_smiles(
        self,
        drug_smiles: pd.DataFrame,
        out_path: str,
        max_len: int,
        pooling: bool,
        encoder_type: Literal["chemberta"],
        embedding_layer,
        batch_size,
    ):

        records = []

        if encoder_type == "chemberta":
            tokenizer = RobertaTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MLM")
            model = RobertaModel.from_pretrained("DeepChem/ChemBERTa-77M-MLM")
            model.eval()
            model = model.to(self.device)
        else:
            raise ValueError(f"{encoder_type} is not supported!")

        smiles_list = drug_smiles["smiles"].tolist()

        for i in tqdm(range(0, len(smiles_list), batch_size), desc="Encoding SMILES"):
            batch_smiles = smiles_list[i : i + batch_size]

            smiles_embeddings = (
                encode_with_huggingface_models(
                    sequences=batch_smiles,
                    model=model,
                    tokenizer=tokenizer,
                    embedding_layer=embedding_layer,
                    model_type=encoder_type,
                    pooling=pooling,
                    max_len=max_len,
                    device=self.device,
                )
                .cpu()
                .numpy()
            )

            for j, (_, row) in enumerate(drug_smiles[i : i + batch_size].iterrows()):
                records.append(
                    {
                        "drug_id": row["drug_id"],
                        "smiles": row["smiles"],
                        "embedding": smiles_embeddings[j],
                    }
                )

        df = pd.DataFrame(records)
        df.to_parquet(out_path, compression="zstd")
        return df

    def __getitem__(self, id):
        return self.items[id]
    
    def __len__(self):
        return len(self.items)


class SideDataset(Dataset):
    def __init__(
        self,
        unique_sideeffects: pd.DataFrame,
        embeddings_path: str,
        device,
        cfg_side,
    ):
        self.device = device

        cfg_side_encoding = cfg_side["encoding"]

        if cfg_side_encoding["do_encoding"]:
            print("Start encoding side effects...")
            sides = self._encode_sides(
                side_terms=unique_sideeffects,
                out_path=embeddings_path,
                max_len=cfg_side_encoding["max_len"],
                pooling=cfg_side_encoding["pooling"],
                encoder_type=cfg_side_encoding["encoder_type"],
                embedding_layer=cfg_side_encoding["embedding_layer"],
                batch_size=cfg_side_encoding["batch_size"],
            )
        else:
            sides = pd.read_parquet(embeddings_path)
            print("Loaded the side effect features!")

        items = {}
        for id, row in sides.iterrows():
            items[id] = {
                "side_id": row['side_id'],
                "side_name": row['side_name'],
                "embedding": row['embedding'],
            }

        self.items = items

    def _encode_sides(
        self,
        side_terms: pd.DataFrame,
        out_path: str,
        max_len: int,
        pooling: bool,
        encoder_type: Literal["sapbert"],
        embedding_layer,
        batch_size,
    ):
        records = []

        if encoder_type == "sapbert":
            model_name = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModel.from_pretrained(model_name)
            model = model.eval()
            model = model.to(self.device)
        else:
            raise ValueError(f"{encoder_type} is not supported!")

        side_terms_list = side_terms["Side Effect Name"].tolist()

        for i in tqdm(
            range(0, len(side_terms_list), batch_size), desc="Encoding Side Effects"
        ):
            batch_smiles = side_terms_list[i : i + batch_size]

            side_embeddings = (
                encode_with_huggingface_models(
                    sequences=batch_smiles,
                    model=model,
                    tokenizer=tokenizer,
                    embedding_layer=embedding_layer,
                    model_type=encoder_type,
                    pooling=pooling,
                    max_len=max_len,
                    device=self.device,
                )
                .cpu()
                .numpy()
            )

            for j, (_, row) in enumerate(side_terms[i : i + batch_size].iterrows()):
                records.append(
                    {
                        "side_id": row["Polypharmacy Side Effect"],
                        "side_name": row["Side Effect Name"],
                        "embedding": side_embeddings[j],
                    }
                )

        df = pd.DataFrame(records)
        df.to_parquet(out_path, compression="zstd")
        return df

    def __getitem__(self, idx):
        return self.items[idx]

    def __len__(self):
        return len(self.items)


class TripleDataset(Dataset):
    def __init__(self, triples):
        self.triples = triples

    def __len__(self):
        return len(self.triples)

    def __getitem__(self, idx):
        return torch.tensor(self.triples[idx], dtype=torch.long)