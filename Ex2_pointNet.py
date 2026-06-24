import os
import random
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.datasets import ModelNet
from torch_geometric.loader import DataLoader
import torch_geometric.transforms as T
from torch_geometric.nn import global_max_pool, global_mean_pool

from data.Sets.ModelNet import Config, set_seed, get_datasets
from modules.deepsets import DeepSetClassifier
from modules.Transformer import ScaledDotProductScore, SetTransformerClassifier

# -------------------------
# Training / evaluation
# -------------------------

def train_one_epoch(model, loader, optimizer, device):
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()

        logits = model(data)
        y = data.y.view(-1)

        loss = F.cross_entropy(logits, y)
        loss.backward()
        optimizer.step()

        pred = logits.argmax(dim=-1)

        total_loss += loss.item() * y.size(0)
        total_correct += int((pred == y).sum())
        total_examples += y.size(0)

    avg_loss = total_loss / total_examples
    acc = total_correct / total_examples

    return avg_loss, acc


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for data in loader:
        data = data.to(device)

        logits = model(data)
        y = data.y.view(-1)

        loss = F.cross_entropy(logits, y)
        pred = logits.argmax(dim=-1)

        total_loss += loss.item() * y.size(0)
        total_correct += int((pred == y).sum())
        total_examples += y.size(0)

    avg_loss = total_loss / total_examples
    acc = total_correct / total_examples

    return avg_loss, acc


def run_experiment(model_name, model, train_loader, test_loader, cfg):
    model = model.to(cfg.device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    best_test_acc = 0.0

    print(f"\n===== Training {model_name} =====")
    print(f"Device: {cfg.device}")

    for epoch in range(1, cfg.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, cfg.device
        )

        test_loss, test_acc = evaluate(
            model, test_loader, cfg.device
        )

        best_test_acc = max(best_test_acc, test_acc)

        print(
            f"Epoch {epoch:03d} | "
            f"train loss {train_loss:.4f} | "
            f"train acc {train_acc:.4f} | "
            f"test loss {test_loss:.4f} | "
            f"test acc {test_acc:.4f}"
        )

    print(f"Best test acc for {model_name}: {best_test_acc:.4f}")
    return best_test_acc


# -------------------------
# Main
# -------------------------

def main():
    cfg = Config()
    set_seed(cfg.seed)
    print(cfg)
    train_dataset, test_dataset = get_datasets(cfg)

    num_classes = int(cfg.name)

    print(f"Train examples: {len(train_dataset)}")
    print(f"Test examples:  {len(test_dataset)}")
    print(f"Num classes:    {num_classes}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=2,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=2,
    )

    results = {}

    settransformer = SetTransformerClassifier(score_fn=ScaledDotProductScore(head_dim=32), num_classes=num_classes)
    results["SetTransformer"] = run_experiment(
        "SetTransformer",
        settransformer,
        train_loader,
        test_loader,
        cfg,
    )
    
    deepset = DeepSetClassifier(num_classes=num_classes)
    results["DeepSet"] = run_experiment(
        "DeepSet",
        deepset,
        train_loader,
        test_loader,
        cfg,
    )



    # Optional stronger version:
    # pointnet_tnet = PointNetWithTNetClassifier(num_classes=num_classes)
    # results["PointNet + T-Net"] = run_experiment(
    #     "PointNet + T-Net",
    #     pointnet_tnet,
    #     train_loader,
    #     test_loader,
    #     cfg,
    # )

    print("\n===== Final comparison =====")
    for name, acc in results.items():
        print(f"{name:15s}: best test acc = {acc:.4f}")


if __name__ == "__main__":
    main()