import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_seq_mnist_loaders(
    data_dir="./data/datasets",
    batch_size=128,
    num_workers=2,
    squeeze = True,  # Whether to squeeze the channel dimension (1, 28, 28) -> (28, 28)
):
    transform = transforms.Compose([
        transforms.ToTensor(),                  # [1, 28, 28]
        transforms.Lambda(lambda x: x.squeeze(0)) # [28, 28]
    ] if squeeze else transforms.ToTensor())

    train_dataset = datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform,
    )

    test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, test_loader