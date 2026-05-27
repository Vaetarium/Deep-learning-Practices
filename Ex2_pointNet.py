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


# -------------------------
# Config
# -------------------------

@dataclass
class Config:
    root: str = "data/ModelNet10"
    name: str = "10"              # "10" or "40"
    num_points: int = 1024
    batch_size: int = 32
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


cfg = Config()


# -------------------------
# Reproducibility
# -------------------------

def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -------------------------
# Dataset
# -------------------------

def get_datasets(cfg: Config):
    """
    ModelNet contains meshes by default.
    We sample points from the mesh surface to obtain point clouds.

    Each Data object should contain:
        data.pos: [num_points, 3]
        data.y:   graph label
        data.batch after batching
    """
    transform = T.Compose([
        T.SamplePoints(cfg.num_points),
        T.NormalizeScale(),
    ])

    train_dataset = ModelNet(
        root=cfg.root,
        name=cfg.name,
        train=True,
        transform=transform,
    )

    test_dataset = ModelNet(
        root=cfg.root,
        name=cfg.name,
        train=False,
        transform=transform,
    )

    return train_dataset, test_dataset


# -------------------------
# Shared MLP helper
# -------------------------

class MLP(nn.Module):
    def __init__(self, channels, batch_norm=True, dropout=0.0):
        super().__init__()
        layers = []

        for i in range(len(channels) - 1):
            in_dim = channels[i]
            out_dim = channels[i + 1]

            layers.append(nn.Linear(in_dim, out_dim))

            is_last = i == len(channels) - 2
            if not is_last:
                if batch_norm:
                    layers.append(nn.BatchNorm1d(out_dim))
                layers.append(nn.ReLU())
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# -------------------------
# DeepSet baseline
# -------------------------

class DeepSetClassifier(nn.Module):
    """
    DeepSet idea:

        point-wise embedding:
            h_i = phi(x_i)

        permutation-invariant pooling:
            h = pool_i h_i

        set-level classifier:
            y = rho(h)

    This is already a strong baseline for unordered point sets.
    """

    def __init__(self, num_classes: int, hidden_dim: int = 128):
        super().__init__()

        self.phi = MLP(
            [3, 64, hidden_dim, hidden_dim],
            batch_norm=True,
            dropout=0.0,
        )

        self.rho = MLP(
            [hidden_dim, hidden_dim, 64, num_classes],
            batch_norm=True,
            dropout=0.3,
        )

    def forward(self, data):
        pos = data.pos          # [total_points_in_batch, 3]
        batch = data.batch      # [total_points_in_batch]

        point_features = self.phi(pos)

        # You can try mean pooling or max pooling.
        # Mean pooling is very typical for DeepSets.
        global_features = global_mean_pool(point_features, batch)

        logits = self.rho(global_features)
        return logits


# -------------------------
# Simple PointNet
# -------------------------

class PointNetClassifier(nn.Module):
    """
    Simplified PointNet for classification.

    Core idea:

        1. Shared point-wise MLP over all points.
        2. Symmetric max pooling over the point dimension.
        3. Global classifier MLP.

    Difference from DeepSet baseline:
        - PointNet usually uses max pooling.
        - PointNet often uses larger point-wise features.
        - Full PointNet has input/feature transform networks.
          This minimal version omits T-Net first.
    """

    def __init__(self, num_classes: int):
        super().__init__()

        self.point_mlp = MLP(
            [3, 64, 64, 64, 128, 1024],
            batch_norm=True,
            dropout=0.0,
        )

        self.classifier = MLP(
            [1024, 512, 256, num_classes],
            batch_norm=True,
            dropout=0.3,
        )

    def forward(self, data):
        pos = data.pos
        batch = data.batch

        point_features = self.point_mlp(pos)

        # PointNet uses symmetric max pooling.
        global_features = global_max_pool(point_features, batch)

        logits = self.classifier(global_features)
        return logits


# -------------------------
# Optional: PointNet with input transform T-Net
# -------------------------

class InputTransformNet(nn.Module):
    """
    Optional T-Net.

    It predicts a 3x3 transformation matrix from the input point cloud.
    This is closer to original PointNet, but for homework you can first
    implement the simple PointNet above.
    """

    def __init__(self):
        super().__init__()

        self.point_mlp = MLP([3, 64, 128, 1024], batch_norm=True)
        self.fc = MLP([1024, 512, 256, 9], batch_norm=True)

        # Initialize close to identity.
        self.fc.net[-1].weight.data.zero_()
        self.fc.net[-1].bias.data.zero_()

    def forward(self, pos, batch):
        x = self.point_mlp(pos)
        x = global_max_pool(x, batch)
        x = self.fc(x)

        identity = torch.eye(3, device=pos.device).view(1, 9)
        x = x + identity

        transform = x.view(-1, 3, 3)
        return transform


class PointNetWithTNetClassifier(nn.Module):
    """
    Slightly more complete PointNet with an input transform.
    """

    def __init__(self, num_classes: int):
        super().__init__()

        self.input_transform = InputTransformNet()

        self.point_mlp = MLP(
            [3, 64, 64, 64, 128, 1024],
            batch_norm=True,
            dropout=0.0,
        )

        self.classifier = MLP(
            [1024, 512, 256, num_classes],
            batch_norm=True,
            dropout=0.3,
        )

    def forward(self, data):
        pos = data.pos
        batch = data.batch

        transform = self.input_transform(pos, batch)

        # Apply one 3x3 matrix per point cloud.
        pos_transformed = torch.bmm(
            pos.unsqueeze(1),
            transform[batch],
        ).squeeze(1)

        point_features = self.point_mlp(pos_transformed)
        global_features = global_max_pool(point_features, batch)

        logits = self.classifier(global_features)
        return logits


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
        import pdb; pdb.set_trace()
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
    set_seed(cfg.seed)

    train_dataset, test_dataset = get_datasets(cfg)

    num_classes = train_dataset.num_classes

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

    deepset = DeepSetClassifier(num_classes=num_classes)
    results["DeepSet"] = run_experiment(
        "DeepSet",
        deepset,
        train_loader,
        test_loader,
        cfg,
    )

    pointnet = PointNetClassifier(num_classes=num_classes)
    results["PointNet"] = run_experiment(
        "PointNet",
        pointnet,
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