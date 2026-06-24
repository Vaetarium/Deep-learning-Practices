import torch
import torch.nn as nn

from torch_geometric.nn import global_max_pool, global_mean_pool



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
