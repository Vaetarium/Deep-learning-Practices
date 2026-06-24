import os
import torch
import torch.nn.functional as F

from dataclasses import dataclass
import random
from torch_geometric.datasets import ModelNet
from torch_geometric.loader import DataLoader
import torch_geometric.transforms as T
# -------------------------
# Config
# -------------------------

@dataclass
class Config:
    root: str = "data/datasets/ModelNet10"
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
def make_fixed_dataset(dataset, seed=42):
    """
    Materialize a transformed PyG dataset into a fixed list of Data objects.
    This freezes stochastic transforms such as T.SamplePoints.
    """
    rng_state = torch.random.get_rng_state()
    torch.manual_seed(seed)

    fixed_dataset = [dataset[i].clone() for i in range(len(dataset))]

    torch.random.set_rng_state(rng_state)
    return fixed_dataset



def get_datasets(cfg: Config):
    """
    ModelNet contains meshes by default.
    We sample points from the mesh surface to obtain point clouds.

    Each Data object should contain:
        data.pos: [num_points, 3]
        data.y:   graph label
        data.batch after batching
    """
    train_transform = T.Compose([
        T.SamplePoints(cfg.num_points),
        T.NormalizeScale(),
    ])

    test_transform = T.Compose([
        T.SamplePoints(cfg.num_points),
        T.NormalizeScale(),
    ])

    train_dataset = ModelNet(
        root=cfg.root,
        name=cfg.name,
        train=True,
        transform=train_transform,
    )

    test_dataset_random = ModelNet(
        root=cfg.root,
        name=cfg.name,
        train=False,
        transform=test_transform,
    )

    # Freeze the stochastic test transform once.
    test_dataset = test_dataset_random#make_fixed_dataset(test_dataset_random, seed=cfg.seed)

    # data1 = test_dataset_random[0]
    # data2 = test_dataset_random[0]

    # print('random:',torch.allclose(data1.pos, data2.pos))

    # data1 = test_dataset[0]
    # data2 = test_dataset[0]

    # print('fixed:',torch.allclose(data1.pos, data2.pos))

    return train_dataset, test_dataset


def get_dataloaders(cfg: Config):
    train_dataset, test_dataset = get_datasets(cfg)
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
    return train_loader, test_loader