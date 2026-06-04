import torch
from torch.utils.data import Dataset, DataLoader, random_split
import torch.nn.functional as F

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


class AssociativeRecallDataset(Dataset):
    """
    Key-value associative recall dataset.

    Each sample contains:
        [K_a, V_x, K_b, V_y, ..., QUERY, K_q]

    Target:
        V corresponding to K_q

    Example:
        input:  K12 V5 K3 V8 K20 V1 QUERY K3
        target: V8

    Token layout:
        keys:   0 ... num_keys - 1
        values: num_keys ... num_keys + num_values - 1
        QUERY:  num_keys + num_values
        PAD:    num_keys + num_values + 1
    """

    def __init__(
        self,
        num_samples: int,
        num_pairs: int = 8,
        num_keys: int = 32,
        num_values: int = 32,
        seed: int | None = None,
    ):
        super().__init__()

        assert num_pairs <= num_keys, "num_pairs must be <= num_keys"

        self.num_samples = num_samples
        self.num_pairs = num_pairs
        self.num_keys = num_keys
        self.num_values = num_values

        self.query_token = num_keys + num_values
        self.pad_token = num_keys + num_values + 1
        self.vocab_size = num_keys + num_values + 2

        self.seq_len = 2 * num_pairs + 2

        self.generator = torch.Generator()
        if seed is not None:
            self.generator.manual_seed(seed)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Sample unique keys
        keys = torch.randperm(
            self.num_keys,
            generator=self.generator,
        )[: self.num_pairs]

        # Sample values, values do not need to be unique
        values = torch.randint(
            low=0,
            high=self.num_values,
            size=(self.num_pairs,),
            generator=self.generator,
        )

        # Choose one key to query
        query_pair_idx = torch.randint(
            low=0,
            high=self.num_pairs,
            size=(1,),
            generator=self.generator,
        ).item()

        query_key = keys[query_pair_idx]
        target_value = values[query_pair_idx]

        # Shift value token IDs so keys and values occupy different ranges
        value_tokens = values + self.num_keys

        # Build sequence: K1 V1 K2 V2 ... QUERY Kq
        sequence = []
        for i, (k, v) in enumerate(zip(keys, value_tokens)):
            sequence.append(k.item())
            sequence.append(v.item())
        sequence.append(self.query_token)
        sequence.append(query_key.item())

        x = torch.tensor(sequence, dtype=torch.long)
        # Target is value class index, not token ID.
        # So target is in range [0, num_values - 1].
        y = target_value.long()

        return x, y
    
def get_associative_recall_dataloaders(
    num_samples=10_000,
    num_pairs=8,
    num_keys=32,
    num_values=32,
    batch_size=64,
    train_ratio=0.8,
    seed=42,
):
    dataset = AssociativeRecallDataset(
        num_samples=num_samples,
        num_pairs=num_pairs,
        num_keys=num_keys,
        num_values=num_values,
        seed=seed,
    )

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

class SlotAssociativeRecallDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        num_samples: int,
        num_pairs: int = 8,
        num_keys: int = 32,
        num_values: int = 32,
        seed: int | None = None,
    ):
        self.num_samples = num_samples
        self.num_pairs = num_pairs
        self.num_keys = num_keys
        self.num_values = num_values

        self.null_value = num_values
        self.num_value_tokens = num_values + 1

        self.memory_type = 0
        self.query_type = 1
        self.num_types = 2

        self.seq_len = num_pairs + 1

        self.generator = torch.Generator()
        if seed is not None:
            self.generator.manual_seed(seed)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        keys = torch.randperm(
            self.num_keys,
            generator=self.generator,
        )[: self.num_pairs]

        values = torch.randint(
            low=0,
            high=self.num_values,
            size=(self.num_pairs,),
            generator=self.generator,
        )

        query_idx = torch.randint(
            low=0,
            high=self.num_pairs,
            size=(1,),
            generator=self.generator,
        ).item()

        query_key = keys[query_idx]
        target_value = values[query_idx]

        # Memory slots + one query slot
        key_ids = torch.empty(self.seq_len, dtype=torch.long)
        value_ids = torch.empty(self.seq_len, dtype=torch.long)
        type_ids = torch.empty(self.seq_len, dtype=torch.long)

        key_ids[: self.num_pairs] = keys
        value_ids[: self.num_pairs] = values
        type_ids[: self.num_pairs] = self.memory_type

        key_ids[-1] = query_key
        value_ids[-1] = self.null_value
        type_ids[-1] = self.query_type

        return (key_ids, value_ids, type_ids), target_value.long()
    
def get_slot_associative_recall_dataloaders(
    num_samples=10_000,
    num_pairs=8,
    num_keys=32,
    num_values=32,
    batch_size=64,
    train_ratio=0.8,
    seed=42,
):
    dataset = SlotAssociativeRecallDataset(
        num_samples=num_samples,
        num_pairs=num_pairs,
        num_keys=num_keys,
        num_values=num_values,
        seed=seed,
    )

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


class AddingProblemDataset(Dataset):
    def __init__(self, num_samples: int, seq_len: int, seed: int | None = None):
        super().__init__()

        self.num_samples = num_samples
        self.seq_len = seq_len

        generator = torch.Generator()
        if seed is not None:
            generator.manual_seed(seed)

        values = torch.rand(num_samples, seq_len, generator=generator)
        markers = torch.zeros(num_samples, seq_len)

        first_pos = torch.randint(
            low=0,
            high=seq_len // 2,
            size=(num_samples,),
            generator=generator,
        )

        second_pos = torch.randint(
            low=seq_len // 2,
            high=seq_len,
            size=(num_samples,),
            generator=generator,
        )

        batch_idx = torch.arange(num_samples)

        markers[batch_idx, first_pos] = 5.0
        markers[batch_idx, second_pos] = 5.0

        self.x = torch.stack([values, markers], dim=-1)
        self.y = values[batch_idx, first_pos] + values[batch_idx, second_pos]
        self.y = self.y.unsqueeze(-1)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


def get_adding_problem_dataloaders(
    batch_size: int = 128,
    seq_len: int = 100,
    train_samples: int = 20_000,
    val_samples: int = 5_000,
):
    train_dataset = AddingProblemDataset(
        num_samples=train_samples,
        seq_len=seq_len,
        seed=0,
    )

    val_dataset = AddingProblemDataset(
        num_samples=val_samples,
        seq_len=seq_len,
        seed=1,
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


class DelayedMarkedRecallDataset(Dataset):
    """
    Sequence classification task.

    Input at each step:
        [one-hot symbol, marker bit]

    Target:
        symbol at the marked position.

    Example:
        symbols:  3  7  1  8  2  5 ...
        marker:   0  1  0  0  0  0 ...
        target:   7
    """

    def __init__(
        self,
        num_samples: int,
        seq_len: int,
        num_classes: int = 10,
        marker_position: str = "first_half",
        distractors: bool = True,
        seed: int | None = None,
    ):
        super().__init__()

        self.num_samples = num_samples
        self.seq_len = seq_len
        self.num_classes = num_classes

        generator = torch.Generator()
        if seed is not None:
            generator.manual_seed(seed)

        if distractors:
            # Random symbol at every time step
            symbols = torch.randint(
                low=0,
                high=num_classes,
                size=(num_samples, seq_len),
                generator=generator,
            )
        else:
            # Only the marked position contains a symbol.
            # Other positions are zero-class blanks.
            symbols = torch.zeros(num_samples, seq_len, dtype=torch.long)

        if marker_position == "first_half":
            pos = torch.randint(
                low=0,
                high=seq_len // 2,
                size=(num_samples,),
                generator=generator,
            )
        elif marker_position == "anywhere":
            pos = torch.randint(
                low=0,
                high=seq_len,
                size=(num_samples,),
                generator=generator,
            )
        else:
            raise ValueError(marker_position)

        batch_idx = torch.arange(num_samples)

        # If no distractors, choose the actual remembered class only at marked position.
        if not distractors:
            remembered_symbols = torch.randint(
                low=0,
                high=num_classes,
                size=(num_samples,),
                generator=generator,
            )
            symbols[batch_idx, pos] = remembered_symbols

        targets = symbols[batch_idx, pos]  # [N]

        # One-hot encode symbols: [N, T, C]
        symbol_one_hot = F.one_hot(symbols, num_classes=num_classes).float()

        # Marker channel: [N, T, 1]
        markers = torch.zeros(num_samples, seq_len, 1)
        markers[batch_idx, pos, 0] = 1.0

        # Final input: [N, T, C + 1]
        self.x = torch.cat([symbol_one_hot, markers], dim=-1)

        # Target: [N], dtype long for CrossEntropyLoss
        self.y = targets.long()

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


def get_delayed_recall_dataloaders(
    batch_size: int = 128,
    seq_len: int = 100,
    num_classes: int = 10,
    train_samples: int = 20_000,
    val_samples: int = 5_000,
    distractors: bool = True,
):
    train_dataset = DelayedMarkedRecallDataset(
        num_samples=train_samples,
        seq_len=seq_len,
        num_classes=num_classes,
        distractors=distractors,
        seed=0,
    )

    val_dataset = DelayedMarkedRecallDataset(
        num_samples=val_samples,
        seq_len=seq_len,
        num_classes=num_classes,
        distractors=distractors,
        seed=1,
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


class MultiMarkedFirstRecallDataset(Dataset):
    """
    Sequence classification task.

    Input at each step:
        [one-hot symbol, marker bit]

    Target:
        symbol at the first marked position.

    Example:
        symbols:  3  7  1  8  2  5
        marker:   0  1  0  1  0  1
        target:   7
    """

    def __init__(
        self,
        num_samples: int,
        seq_len: int,
        num_classes: int = 10,
        num_markers: int = 4,
        marker_position: str = "anywhere",
        distractors: bool = True,
        seed: int | None = None,
    ):
        super().__init__()

        assert 1 <= num_markers <= seq_len

        self.num_samples = num_samples
        self.seq_len = seq_len
        self.num_classes = num_classes
        self.num_markers = num_markers

        generator = torch.Generator()
        if seed is not None:
            generator.manual_seed(seed)

        if distractors:
            symbols = torch.randint(
                low=0,
                high=num_classes,
                size=(num_samples, seq_len),
                generator=generator,
            )
        else:
            symbols = torch.zeros(num_samples, seq_len, dtype=torch.long)

        if marker_position == "anywhere":
            candidate_len = seq_len
        elif marker_position == "first_half":
            candidate_len = seq_len // 2
        else:
            raise ValueError(marker_position)

        if num_markers > candidate_len:
            raise ValueError(
                f"num_markers={num_markers} cannot be larger than "
                f"candidate_len={candidate_len}"
            )

        # Sample unique marked positions per sequence.
        # Shape: [N, K]
        marked_positions = torch.empty(
            num_samples,
            num_markers,
            dtype=torch.long,
        )

        for i in range(num_samples):
            marked_positions[i] = torch.randperm(
                candidate_len,
                generator=generator,
            )[:num_markers]

        # Sort positions so the first column is the earliest marked position.
        marked_positions, _ = marked_positions.sort(dim=1)

        first_marked_pos = marked_positions[:, 0]  # [N]

        batch_idx = torch.arange(num_samples)

        if not distractors:
            # Give every marked position a random symbol.
            marked_symbols = torch.randint(
                low=0,
                high=num_classes,
                size=(num_samples, num_markers),
                generator=generator,
            )

            row_idx = batch_idx.unsqueeze(1).expand(-1, num_markers)
            symbols[row_idx, marked_positions] = marked_symbols

        targets = symbols[batch_idx, first_marked_pos]

        symbol_one_hot = F.one_hot(
            symbols,
            num_classes=num_classes,
        ).float()

        markers = torch.zeros(num_samples, seq_len, 1)

        row_idx = batch_idx.unsqueeze(1).expand(-1, num_markers)
        markers[row_idx, marked_positions, 0] = 1.0

        self.x = torch.cat([symbol_one_hot, markers], dim=-1)
        self.y = targets.long()

        # Useful for debugging/visualization
        self.symbols = symbols
        self.marked_positions = marked_positions
        self.first_marked_pos = first_marked_pos

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]
    
def get_multi_marked_first_recall_dataloaders(
    batch_size: int = 128,
    seq_len: int = 100,
    num_classes: int = 10,
    num_markers: int = 4,
    train_samples: int = 20_000,
    val_samples: int = 5_000,
    distractors: bool = True,
):
    train_dataset = MultiMarkedFirstRecallDataset(
        num_samples=train_samples,
        seq_len=seq_len,
        num_classes=num_classes,
        num_markers=num_markers,
        distractors=distractors,
        seed=0,
    )

    val_dataset = MultiMarkedFirstRecallDataset(
        num_samples=val_samples,
        seq_len=seq_len,
        num_classes=num_classes,
        num_markers=num_markers,
        distractors=distractors,
        seed=1,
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