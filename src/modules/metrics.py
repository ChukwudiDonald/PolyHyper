import numpy as np
import pandas as pd
import os
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
)
from typing import List, Optional


class Scorer:
    def __init__(self, task_type: str, print=True):
        self.task_type = task_type.lower()
        self.print = print

    def __call__(self, y_true: List[int], y_pred: List[int]):
        if self.task_type == "binary":
            metrics = self._evaluate_classification(y_true, y_pred)
            if self.print:
                self.print_metrics(metrics)
            return metrics
        else:
            raise ValueError(f"Unsupported task type: {self.task_type}")

    def log_results(
        self,
        experiment_id: str,
        metrics: dict,
        target_set: str,
        log_shared: bool,
        out_path: List[
            str
        ],  # first element is a shared table, but the second is a log table
        epoch: Optional[int] = None,
        # fold: Optional[int] = None,
    ) -> None:
        if self.task_type == "regression":
            results = {
                "experiment_id": experiment_id,
                "task_type": self.task_type,
                "epoch": epoch if epoch is not None else None,
                # "fold": fold if fold is not None else None,
                "target_set": target_set,
                "RMSE": metrics["RMSE"],
                "nRMSE": metrics["nRMSE"],
                "MSE": metrics["MSE"],
                "R2": metrics["R2"],
            }
        elif self.task_type == "binary":
            results = {
                "experiment_id": experiment_id,
                "task_type": self.task_type,
                "epoch": epoch if epoch is not None else None,
                # "fold": fold if fold is not None else None,
                "target_set": target_set,
                "Accuracy": metrics["Accuracy"],
                "F1": metrics["F1"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "AUC": metrics["AUC"],
                "AUPRC": metrics["AUPRC"],
            }
        else:
            raise ValueError(f"Unsupported task type: {self.task_type}")
        row = pd.DataFrame([results])
        if log_shared:
            base, ext = os.path.splitext(out_path[0])
            shared_path = f"{base}_{self.task_type}{ext}"
            row.to_csv(
                shared_path,
                mode="a",
                header=not os.path.exists(shared_path),
                index=False,
            )
        log_path = out_path[1]
        row.to_csv(log_path, mode="a", header=not os.path.exists(log_path), index=False)

    def _evaluate_classification(self, y_true: List[int], y_pred: List[int]) -> dict:

        y_true = y_true.astype(int)
        y_pred = y_pred
        preds_thresh = (y_pred > 0.5).astype(int)
        print("")
        print("Y_True: ", y_true[:10], y_true[:10].shape)
        print("Y_pred: ", y_pred[:10], y_pred[:10].shape)
        print("Y_pred_thres: ", preds_thresh[:10], preds_thresh[:10].shape)
        print("")
        return {
            "Accuracy": accuracy_score(y_true, preds_thresh),
            "F1": f1_score(y_true, preds_thresh),
            "precision": precision_score(y_true, preds_thresh),
            "recall": recall_score(y_true, preds_thresh),
            "AUC": roc_auc_score(y_true, y_pred),
            "AUPRC": average_precision_score(y_true, y_pred),
        }

    def print_metrics(self, metrics: dict):
        line = " | ".join(f"{k}: {v}" for k, v in metrics.items())
        print("\n" + line + "\n")
