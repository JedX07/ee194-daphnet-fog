"""Unmodified model/training/selection definitions from CNN_Regularized_and_Results.ipynb cells 38–40.
Copied as a module so runs do not depend on Colab or execute notebook side effects.
"""


import pandas as pd
import torch

from torch import nn

class EvaluationCNN(nn.Module):
    def __init__(self, regularized=False):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv1d(9, 16, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),
            nn.Dropout1d(0.15) if regularized else nn.Identity(),

            nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Dropout1d(0.15) if regularized else nn.Identity(),

            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )

        self.head = nn.Sequential(
            nn.Dropout(0.20) if regularized else nn.Identity(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.head(self.encoder(x)).squeeze(-1)

import copy

import random

import time

import numpy as np

from torch.utils.data import TensorDataset, DataLoader

def train_fold_cnn(
    raw_train, train_labels, raw_val, val_labels,
    config, seed=2026
):
    # Reset randomness for each independently trained model.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    fold_device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Estimate normalization from TRAINING windows only.
    mean = raw_train.mean(
        axis=(0, 2), keepdims=True, dtype=np.float64
    ).astype(np.float32)

    std = raw_train.std(
        axis=(0, 2), keepdims=True, dtype=np.float64
    ).astype(np.float32)
    std = np.maximum(std, 1e-6)

    normalized_train = ((raw_train - mean) / std).astype(np.float32)
    normalized_val = ((raw_val - mean) / std).astype(np.float32)

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(normalized_train),
            torch.as_tensor(train_labels, dtype=torch.float32),
        ),
        batch_size=128,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    val_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(normalized_val),
            torch.as_tensor(val_labels, dtype=torch.float32),
        ),
        batch_size=256,
        shuffle=False,
    )

    fold_model = EvaluationCNN(
        regularized=config["regularized"]
    ).to(fold_device)

    positives = int(np.sum(train_labels))
    negatives = len(train_labels) - positives
    assert positives > 0 and negatives > 0

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            negatives / positives,
            dtype=torch.float32,
            device=fold_device,
        )
    )

    optimizer_class = getattr(torch.optim, config["optimizer"])
    optimizer = optimizer_class(
        fold_model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )

    history = []
    best_loss = float("inf")
    patience_reference = float("inf")
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    start = time.perf_counter()

    for epoch in range(1, 31):
        fold_model.train()
        training_total = 0.0

        for inputs, labels in train_loader:
            inputs = inputs.to(fold_device)
            labels = labels.to(fold_device)

            optimizer.zero_grad()
            loss = criterion(fold_model(inputs), labels)
            loss.backward()
            optimizer.step()
            training_total += loss.item() * len(labels)

        fold_model.eval()
        validation_total = 0.0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(fold_device)
                labels = labels.to(fold_device)
                loss = criterion(fold_model(inputs), labels)
                validation_total += loss.item() * len(labels)

        train_loss = training_total / len(train_labels)
        val_loss = validation_total / len(val_labels)

        if not np.isfinite([train_loss, val_loss]).all():
            raise RuntimeError("Non-finite loss; stop and inspect inputs.")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
        })

        print(
            f"Epoch {epoch:02d} | train: {train_loss:.4f} "
            f"| validation: {val_loss:.4f}"
        )

        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(fold_model.state_dict())

        if val_loss < patience_reference - 0.0001:
            patience_reference = val_loss
            stale_epochs = 0
        else:
            stale_epochs += 1

        if stale_epochs >= 5:
            break

    fold_model.load_state_dict(best_state)
    fold_model.eval()
    for parameter in fold_model.parameters():
        parameter.requires_grad_(False)

    return {
        "model": fold_model,
        "mean": mean,
        "std": std,
        "history": history,
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "training_seconds": time.perf_counter() - start,
        "device": str(fold_device),
        "seed": seed,
        "config": dict(config),
    }

from sklearn.pipeline import make_pipeline

from sklearn.preprocessing import StandardScaler

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import balanced_accuracy_score, roc_auc_score

def encode_windows(trained, raw_windows):
    """Extract fixed CNN features using training-derived normalization."""
    cnn = trained["model"]
    cnn.eval()
    cnn_device = next(cnn.parameters()).device
    batches = []

    with torch.no_grad():
        for start in range(0, len(raw_windows), 256):
            raw_batch = raw_windows[start:start + 256]
            normalized = (
                (raw_batch - trained["mean"]) / trained["std"]
            ).astype(np.float32)

            inputs = torch.from_numpy(normalized).to(cnn_device)
            batches.append(cnn.encoder(inputs).cpu().numpy())

    features = np.concatenate(batches)
    assert features.shape == (len(raw_windows), 32)
    assert np.isfinite(features).all()
    return features

def select_fold_decoders(
    train_features, train_labels,
    val_features, val_labels, val_people,
):
    """Fit on training data; select settings using validation data only."""
    people = sorted(np.unique(val_people))
    masks = [val_people == person for person in people]

    assert all(
        len(np.unique(val_labels[mask])) == 2
        for mask in masks
    )

    candidates = [
        ("LDA", value, LinearDiscriminantAnalysis(
            solver="lsqr", shrinkage=value
        ))
        for value in ["auto", 0.1]
    ] + [
        ("LR", value, LogisticRegression(
            C=value,
            solver="lbfgs",
            class_weight="balanced",
            max_iter=2000,
            random_state=2026,
        ))
        for value in [0.01, 0.1, 1.0]
    ]

    selected = {}
    grid = []

    for decoder, parameter, classifier in candidates:
        pipeline = make_pipeline(StandardScaler(), classifier)
        pipeline.fit(train_features, train_labels)

        scores = pipeline.predict_proba(val_features)[:, 1]

        mean_auc = float(np.mean([
            roc_auc_score(val_labels[mask], scores[mask])
            for mask in masks
        ]))

        for threshold in np.round(np.arange(0.10, 0.91, 0.05), 2):
            predictions = (scores >= threshold).astype(int)

            mean_ba = float(np.mean([
                balanced_accuracy_score(
                    val_labels[mask], predictions[mask]
                )
                for mask in masks
            ]))

            row = {
                "decoder": decoder,
                "parameter": parameter,
                "threshold": float(threshold),
                "validation_BA": mean_ba,
                "validation_AUC": mean_auc,
            }
            grid.append(row)

            # Keep the first candidate in an exact tie.
            if (
                decoder not in selected
                or mean_ba > selected[decoder]["validation_BA"]
            ):
                selected[decoder] = {
                    **row,
                    "pipeline": pipeline,
                }

    return selected, pd.DataFrame(grid)
