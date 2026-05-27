import torch
from torch.utils.data import Dataset, DataLoader, random_split


class ParityDataset(Dataset):
    def __init__(self, num_samples=10_000, seq_len=20):
        self.x = torch.randint(0, 2, (num_samples, seq_len, 1)).float()
        self.y = (self.x.sum(dim=1).squeeze(-1) % 2).long()

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


def get_parity_dataloaders(
    num_samples=10_000,
    seq_len=20,
    batch_size=64,
    train_ratio=0.8,
    seed=42,
):
    dataset = ParityDataset(num_samples=num_samples, seq_len=seq_len)

    train_size = int(train_ratio * num_samples)
    val_size = num_samples - train_size

    generator = torch.Generator().manual_seed(seed)

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=generator,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    return train_loader, val_loader