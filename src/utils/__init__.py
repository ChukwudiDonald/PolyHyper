from sklearn.model_selection import train_test_split
import numpy as np
import torch
import os
import random

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def pair_collate(batch):
    """
    Args:
        batch: list of tuples (xc, xd, y, fdr)
            xc: (I, H),
            xd: (H)
            y: (1)
            fdr: (1)
    """
    batch_size = len(batch)
    iso_no = [b[0].shape[0] for b in batch]
    hidden_size = batch[0][0].shape[1]
    max_iso_no = max(iso_no)

    iso = np.zeros((batch_size, max_iso_no, hidden_size), dtype=np.float32)
    mask = np.zeros((batch_size, max_iso_no), dtype=bool)

    for i, (xc, _, _, _) in enumerate(batch):
        n = xc.shape[0]
        iso[i, :n] = xc
        mask[i, :n] = True

    xd = torch.stack([b[1] for b in batch], dim=0)
    y = torch.stack([b[2] for b in batch], dim=0)
    fdr = torch.stack([b[3] for b in batch], dim=0)

    return (
        torch.from_numpy(iso),
        torch.from_numpy(mask),
        xd,
        y,
        fdr,
    )

def random_pair_split(df, val_size=0.1, test_size=0.2, seed=42):
    train_set, test_set = train_test_split(df, test_size=test_size, random_state=seed)
    rel_val = val_size / (1 - test_size)
    train_set, val_set = train_test_split(train_set, test_size=rel_val, random_state=seed)
    return train_set.reset_index(drop=True), val_set.reset_index(drop=True), test_set.reset_index(drop=True)


def cold_start_split_by_entity(df, entity_col, val_size=0.1, test_size=0.2, seed=42):
    rng = np.random.default_rng(seed)
    entity = df[entity_col].unique()
    val_entity = set(rng.choice(entity, size=int(len(entity)*val_size), replace=False))
    remain_entity = list(set(entity) - val_entity)
    test_entity = set(rng.choice(remain_entity, size=int(len(entity)*test_size/(1 - val_size)), replace=False))
    train_entity = set(entity) - val_entity - test_entity
    
    train_set = df[df[entity_col].isin(train_entity)].reset_index(drop=True)
    val_set = df[df[entity_col].isin(val_entity)].reset_index(drop=True)
    test_set = df[df[entity_col].isin(test_entity)].reset_index(drop=True)
    return train_set, val_set, test_set

def cold_start_split_both(df, val_size=0.1, test_size=0.2, seed=42):
    rng = np.random.default_rng(seed)
    drugs = df['Drug_GDSC'].unique()
    genes = df['CircRNA'].unique()
    val_drugs = set(rng.choice(drugs, size=int(len(drugs)*val_size), replace=False))
    val_genes = set(rng.choice(genes, size=int(len(genes)*val_size), replace=False))
    val_mask = df['Drug_GDSC'].isin(val_drugs) & df['CircRNA'].isin(val_genes)
    val_df = df[val_mask].reset_index(drop=True)

    remain_drugs = list(set(drugs) - val_drugs)
    remain_genes = list(set(genes) - val_genes)
    test_drugs = set(rng.choice(remain_drugs, size=int(len(drugs)*test_size/(1 - val_size)), replace=False))
    test_genes = set(rng.choice(remain_genes, size=int(len(genes)*test_size/(1 - val_size)), replace=False))
    test_mask = df['Drug_GDSC'].isin(test_drugs) & df['CircRNA'].isin(test_genes)
    test_df = df[test_mask].reset_index(drop=True)

    train_drugs = list(set(drugs) - val_drugs - test_drugs)
    train_genes = list(set(genes) - val_genes - test_genes)
    train_mask = df['Drug_GDSC'].isin(train_drugs) & df['CircRNA'].isin(train_genes)
    train_df = df[train_mask].reset_index(drop=True)
    return train_df, val_df, test_df

def save_checkpoint(path, model, optimizer, epoch, iter_no, val_loss, cfg):
    state = {
        "epoch": epoch,
        "iter_no": iter_no,
        "val_loss": float(val_loss),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "cfg": cfg,
    }
    torch.save(state, path)