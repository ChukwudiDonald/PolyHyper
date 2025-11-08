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

class DrugDataset(Dataset):
    def __init__(
        self,
        unique_drug_ids: list[str],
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

        items = {}
        for id, row in drug_smiles.iterrows():
            items[id] = {
                "drug_id": row['drug_id'],
                "smiles": row['smiles'],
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

    def __getitem__(self, id):
        return self.items[id]
    
    def __len__(self):
        return len(self.items)


class SideDataset(Dataset):
    def __init__(
        self,
        unique_sideeffects: pd.DataFrame,
        device,
    ):
        self.device = device

        items = {}
        for id, row in unique_sideeffects.iterrows():
            items[id] = {
                "side_id": row['Polypharmacy Side Effect'],
                "side_name": row['Side Effect Name'],
            }

        self.items = items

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