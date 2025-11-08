import sys
from typing import Literal
import pandas as pd
import torch
import torch.nn as nn
import numpy as np
import os
from tqdm import tqdm
import hydra
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from utils import *

# from sklearn.model_selection import KFold, StratifiedKFold
from datamodules.Datasets import DrugDataset, SideDataset, TripleDataset
from model import *
from modules.metrics import *

# TODO when to use two losses like l1 + l2? or just have the optmizier all the parameters together.

CONFIG_PATH = os.getenv("CONFIG_PATH")

print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("torch sees", torch.cuda.device_count(), "GPUs")
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i))


def sample_negatives(
    pos_batch: List[tuple],
    n_side: int,
    side_offset: int,
    pos_set_all: List[tuple],
    p_corrupt_side: float = 0.8,
    max_tries: int = 20,
    neg_per_pos: int = 1,
) -> List[tuple]:
    neg = []
    for a, b, s in pos_batch:
        for _ in range(neg_per_pos):  # negatives per positive
            if random.random() < p_corrupt_side:
                # corrupt side
                for _ in range(max_tries):
                    ns = side_offset + random.randrange(n_side)
                    cand = (a, b, ns)
                    if cand not in pos_set_all:
                        neg.append(cand)
                        break
            else:
                # corrupt one drug
                if random.random() < 0.5:
                    for _ in range(max_tries):
                        na = random.randrange(side_offset)
                        cand = (na, b, s)
                        if cand not in pos_set_all:
                            neg.append(cand)
                            break
                else:
                    for _ in range(max_tries):
                        nb = random.randrange(side_offset)
                        cand = (a, nb, s)
                        if cand not in pos_set_all:
                            neg.append(cand)
                            break
    return neg


# TODO Duouble check this function
def build_incidence(df: pd.DataFrame, drug2gid: dict, side2gid: dict) -> torch.Tensor:
    node_ids, edge_indices = [], []
    for e_id, (drug1_id, drug2_id, side_id, side_name) in enumerate(
        df.itertuples(index=False)
    ):
        d1 = drug2gid[drug1_id]
        d2 = drug2gid[drug2_id]
        se = side2gid[side_id]

        node_ids += [d1, d2, se]
        edge_indices += [e_id, e_id, e_id]
    return torch.tensor([node_ids, edge_indices], dtype=torch.long)


def df_to_triples_idx(df: pd.DataFrame, drug2gid: dict, side2gid: dict) -> List[tuple]:
    """Convert a DF row (drug1_id, drug2_id, side_id) -> (gi, gj, gs) global indices."""
    gi = df["STITCH 1"].map(drug2gid)
    gj = df["STITCH 2"].map(drug2gid)
    gs = df["Polypharmacy Side Effect"].map(side2gid)

    out = list(zip(gi.astype(int), gj.astype(int), gs.astype(int)))
    return out

@torch.no_grad()
def evaluate(
    model: HGNN,
    chem_enc: DrugEncoder,
    classifier: Predictor,
    eval_triples,
    side_x,
    hyperedge_index,
    device,
    neg_per_pos,
    side_offset,
    n_side,
    pos_set_all,
) -> float:
    chem_enc.eval(); model.eval(); classifier.eval()
    drug_x = chem_enc()
    preds, ys = [], []

    z = model(drug_x=drug_x, side_x=side_x, hyperedge_index=hyperedge_index)
    eval_triples_tensor = torch.tensor(eval_triples, dtype=torch.long).to(device)
    link_embeddings = classifier(node_embeddings=z, triples_idx=eval_triples_tensor)
    pos_scores = torch.sigmoid(link_embeddings).cpu().numpy()
    neg = sample_negatives(
        pos_batch=eval_triples,
        n_side=n_side,
        side_offset=side_offset,
        pos_set_all=pos_set_all,
        p_corrupt_side=0.8,
        max_tries=20,
        neg_per_pos=1,
    )
    # neg = []
    # for d1, d2, s in eval_triples:
    #     for _ in range(neg_per_pos):
    #         for _ in range(20):
    #             ns = side_offset + random.randrange(n_side)
    #             cand = (d1, d2, ns)
    #             if cand not in pos_set_all:
    #                 neg.append(cand)
    #                 break
    neg_tensor = torch.tensor(neg, dtype=torch.long).to(device)
    neg_link_embeddings = classifier(node_embeddings=z, triples_idx=neg_tensor)
    neg_scores = torch.sigmoid(neg_link_embeddings).cpu().numpy()

    preds = np.concatenate([pos_scores, neg_scores])
    ys = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    return ys, preds


def smiles_from_drug_dataset(drug_ds, id_order):
    # drug_ds.items: {idx -> {"drug_id", "smiles", "embedding"}}
    by_id = {v["drug_id"]: v["smiles"] for v in drug_ds.items.values()}
    return [by_id[d] for d in id_order]  # ensure alignment with drug2gid / unique_drugs_ids

@hydra.main(config_path=CONFIG_PATH, config_name="config", version_base=None)
def main(cfg: DictConfig):
    seed_everything(cfg["dataset"]["seed"])
    paths = cfg["paths"]

    device = (
        torch.device(f'cuda:{cfg["model"]["gpu_no"]}')
        if torch.cuda.is_available()
        else torch.device("cpu")
    )

    DDI_graph = pd.read_csv(paths["dataset_path"])
    DDI_graph = DDI_graph.rename(columns={"# STITCH 1": "STITCH 1"})

    DDI_graph = DDI_graph.rename(columns={"# STITCH 1": "STITCH 1"})
    side_effect_counts = DDI_graph["Side Effect Name"].value_counts()
    DDI_graph = DDI_graph[
        DDI_graph["Side Effect Name"].isin(
            side_effect_counts[side_effect_counts > 495].index
        )
    ]
    unique_drugs_ids = np.unique(DDI_graph[["STITCH 1", "STITCH 2"]].values.ravel())
    unique_drug_ids_formatted = np.char.replace(unique_drugs_ids.astype(str), "CID", "")
    unique_sideeffects = DDI_graph[
        ["Side Effect Name", "Polypharmacy Side Effect"]
    ].drop_duplicates()

    drug_ds = DrugDataset(
        unique_drug_ids=unique_drug_ids_formatted,
        embeddings_path=paths["drug_embeddings_path"],
        cfg_drug=cfg["dataset"]["drug"],
        smiles_path=paths.get("smiles_path", None),
        device=device,
    )

    side_ds = SideDataset(
        unique_sideeffects=unique_sideeffects,
        embeddings_path=paths["side_embeddings_path"],
        cfg_side=cfg["dataset"]["sides"],
        device=device,
    )

    # drug_x = torch.stack(
    #     [torch.Tensor(drug_ds[i]["embedding"]) for i in range(len(drug_ds))]
    # ).to(
    #     device
    # )  # [n_drug, d_drug]
    side_x = torch.stack(
        [torch.Tensor(side_ds[i]["embedding"]) for i in range(len(side_ds))]
    ).to(
        device
    )  # [n_side, d_side]

    triples = DDI_graph[["STITCH 1", "STITCH 2", "Polypharmacy Side Effect"]]

    if cfg["model"]["split_strategy"] == "random":
        train_df, val_df, test_df = random_pair_split(
            DDI_graph, val_size=0.1, test_size=0.2
        )
    # elif cfg["model"]["split_strategy"] == "cold_both":
    #     train_df, val_df, test_df = cold_start_split_both(
    #         DDI_graph, val_size=0.1, test_size=0.2
    #     )
    # elif cfg["model"]["split_strategy"] == "cold_drug":
    #     train_df, val_df, test_df = cold_start_split_by_entity(
    #         DDI_graph, "Drug_GDSC", val_size=0.1, test_size=0.2
    #     )
    # elif cfg["model"]["split_strategy"] == "cold_circRNA":
    #     train_df, val_df, test_df = cold_start_split_by_entity(
    #         DDI_graph, "CircRNA", val_size=0.1, test_size=0.2
    #     )
    else:
        raise NotImplementedError

    n_drug = len(unique_drugs_ids)
    n_side = len(unique_sideeffects)
    side_offset = n_drug

    drug2gid = {d: i for i, d in enumerate(unique_drugs_ids)}  # 0 .. n_drug-1
    side2gid = {
        s: n_drug + i
        for i, s in enumerate(unique_sideeffects["Polypharmacy Side Effect"].values)
    }

    print("Building incidence matrix...")
    H_train = build_incidence(train_df, drug2gid, side2gid).to(device)

    print("Preparing triples...")
    train_triples = df_to_triples_idx(train_df, drug2gid, side2gid)
    val_triples = df_to_triples_idx(val_df, drug2gid, side2gid)
    test_triples = df_to_triples_idx(test_df, drug2gid, side2gid)

    if cfg["model"].get("do_cross_attention", False):
        print("Using Cross-Attention Classifier")
        classifier = PredictorCrossAttention(
            d_input=cfg["model"]["encoder_out_dim"],
            d_hidden=cfg["model"]["classifier_hidden_dim"],
        ).to(device)
    else:
        print("Using MLP Classifier")
        classifier = Predictor(
            d_input=cfg["model"]["encoder_out_dim"],
            d_hidden=cfg["model"]["classifier_hidden_dim"],
        ).to(device)

    model = HGNN(
        d_drugs=384,
        d_sides=side_x.shape[1],
        hidden_dim=cfg["model"]["encoder_hidden_dim"],
        out_dim=cfg["model"]["encoder_out_dim"],
        dropout_rate=cfg["model"]["dropout_rate"],
    ).to(device)

    # TODO
    smiles_list = smiles_from_drug_dataset(drug_ds, unique_drugs_ids)
    chem_enc = DrugEncoder(
        smiles_list=smiles_list, device=device, cfg=cfg["dataset"]["drug"]["encoding"]
    ).to(device)

    pos_set_all = set(train_triples + val_triples + test_triples)

    train_loader_pos = DataLoader(
        TripleDataset(train_triples),
        batch_size=cfg["dataset"]["train_batch_size"],
        shuffle=True,
    )
    print("Sampling negative triples...")
    neg_triples = sample_negatives(
        pos_batch=train_triples,
        n_side=n_side,
        side_offset=side_offset,
        pos_set_all=pos_set_all,
        p_corrupt_side=0.8,
        max_tries=20,
        neg_per_pos=cfg["model"]["neg_per_pos"],
    )
    print("Number of positive samples:", len(train_triples))
    print("Number of negative samples:", len(neg_triples))
    train_loader_neg = DataLoader(
        TripleDataset(neg_triples),
        batch_size=cfg["dataset"]["train_batch_size"],
        shuffle=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        TripleDataset(val_triples),
        batch_size=cfg["dataset"]["val_batch_size"],
        shuffle=False,
    )

    optim = torch.optim.AdamW([
        {"params": chem_enc.parameters(), "lr": 1e-4},      # smaller LR for (LoRA) encoder
        {"params": model.parameters(),    "lr": 3e-4},
        {"params": classifier.parameters(),"lr": 3e-4},
    ], weight_decay=1e-4)

    num_batches = min(len(train_loader_pos), len(train_loader_neg))
    criterion = nn.BCEWithLogitsLoss()

    scorer = Scorer(cfg["model"]["task_type"], print=True)

    last_path = paths["last_checkpoint"]
    best_path = paths["best_checkpoint"]
    best_val = float("inf")
    # TODO Fix this
    val_loss = 0
    

    trainable = [(n, p.numel()) for n,p in chem_enc.named_parameters() if p.requires_grad]
    frozen    = [(n, p.numel()) for n,p in chem_enc.named_parameters() if not p.requires_grad]
    print(f"Trainable in ChemEncoder: {len(trainable)} tensors,",
        f"{sum(k for _,k in trainable):,} params")
    print("First few trainable:", [n for n,_ in trainable[:8]])

    for iter in range(cfg["model"]["iter_no"]):
        for epoch in range(cfg["model"]["epochs"]):
            print(f"Starting epoch {epoch+1}/{cfg['model']['epochs']}...")
            chem_enc.train(); model.train(); classifier.train()
            with torch.no_grad():
                pre = sum(p.float().norm().item() for p in chem_enc.parameters() if p.requires_grad)

            step, total_loss = 0, 0
            bar = tqdm(
                zip(train_loader_pos, train_loader_neg),
                desc=f"Epoch {epoch+1}/{cfg['model']['epochs']}",
                total=num_batches,
                unit="batch",
            )
            for pos_idx, neg_idx in bar:
                pos_idx = pos_idx.to(device)
                neg_idx = neg_idx.to(device)
                drug_x = chem_enc()

                all_idx = torch.cat([pos_idx, neg_idx], dim=0)
                labels = torch.cat(
                    [torch.ones(len(pos_idx)), torch.zeros(len(neg_idx))], dim=0
                ).to(device)

                z = model(drug_x=drug_x, side_x=side_x, hyperedge_index=H_train)
                scores = classifier(node_embeddings=z, triples_idx=all_idx)

                loss = criterion(scores, labels)
                total_loss += loss.item() * len(pos_idx)
                step += 1
                bar.set_postfix(loss=loss.item())
                optim.zero_grad(set_to_none=True)
                loss.backward()
                optim.step()

                with torch.no_grad():
                    post = sum(p.float().norm().item() for p in chem_enc.parameters() if p.requires_grad)
                    print(f"ChemEncoder weight norm change: {post - pre:.6e}")

            total_loss = total_loss / len(train_triples)
            bar.set_postfix(loss=f"{loss:.4f}", avg=f"{total_loss:.4f}")

            every = cfg["model"].get("checkpoint_every", 0)
            if every and (epoch + 1) % every == 0:
                #TODO put chemencoder to val
                val_ys, val_preds = evaluate(
                    model=model,
                    chem_enc=chem_enc,
                    classifier=classifier,
                    eval_triples=val_triples,
                    side_x=side_x,
                    hyperedge_index=H_train,
                    device=device,
                    neg_per_pos=cfg["model"]["neg_per_pos"],
                    side_offset=side_offset,
                    n_side=n_side,
                    pos_set_all=pos_set_all,
                )
                val_metrics = scorer(np.array(val_ys), np.array(val_preds))
                scorer.log_results(
                    experiment_id=cfg.experiment.id,
                    metrics=val_metrics,
                    epoch=epoch,
                    target_set="val",
                    log_shared=cfg["model"]["log_shared"],
                    out_path=[paths["shared_metrics"], paths["metrics"]],
                )
                save_checkpoint(
                    path=last_path,
                    model=model,
                    optimizer=optim,
                    epoch=epoch,
                    iter_no=iter,
                    val_loss=val_loss,
                    cfg=cfg,
                )
                print(
                    f"✅ Last Model @ epoch {epoch+1}: {best_val:.6f} -> saved to {last_path}"
                )

                # TODO: Later change this for classification to evaluate based on AUC not BCE loss
                if val_loss < best_val:
                    best_val = val_loss
                    save_checkpoint(
                        path=best_path,
                        model=model,
                        optimizer=optim,
                        epoch=epoch,
                        iter_no=iter,
                        val_loss=val_loss,
                        cfg=cfg,
                    )
                    print(
                        f"✅ New best @ epoch {epoch+1}: {best_val:.6f} -> saved to {best_path}"
                    )

    test_ys, test_preds = evaluate(
        model=model,
        eval_triples=test_triples,
        drug_x=drug_x,
        side_x=side_x,
        hyperedge_index=H_train,
        classifier=classifier,
        device=device,
        neg_per_pos=cfg["model"]["neg_per_pos"],
        side_offset=side_offset,
        n_side=n_side,
        pos_set_all=pos_set_all,
    )
    test_metrics = scorer(np.array(test_ys), np.array(test_preds))
    scorer.log_results(
        experiment_id=cfg.experiment.id,
        metrics=test_metrics,
        target_set="test",
        log_shared=cfg["model"]["log_shared"],
        out_path=[paths["shared_metrics"], paths["metrics"]],
    )
    save_path = paths["save_model_end"]
    torch.save(model.state_dict(), save_path)
    print(f"Model saved!")
    checkpoint = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optim.state_dict(),
        "loss": loss.item(),
    }
    torch.save(checkpoint, save_path)


if __name__ == "__main__":
    main()
