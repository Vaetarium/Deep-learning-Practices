import copy
from typing import Literal

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

TaskType = Literal["classification", "regression"]


# ============================================================
# 1. Shared helpers
# ============================================================

def _unwrap_model_output(outputs):
    """Handle models that return (logits, hidden_state), etc."""
    if isinstance(outputs, tuple):
        return outputs[0]
    return outputs


def _prepare_outputs_and_labels(
    outputs: torch.Tensor,
    labels: torch.Tensor,
    task: TaskType,
):
    """Make output/label shapes and dtypes compatible with the task loss."""
    if task == "classification":
        return outputs, labels

    if task == "regression":
        # Common regression case:
        # outputs: [batch, 1], labels: [batch]
        outputs = outputs.squeeze(-1)
        labels = labels.float()
        return outputs, labels

    raise ValueError(f"Unknown task: {task}")


def _compute_metric_sum(
    outputs: torch.Tensor,
    labels: torch.Tensor,
    task: TaskType,
) -> tuple[float, str]:
    """Return metric sum over the batch and the metric name.

    Classification: number of correct predictions.
    Regression: sum of absolute errors, i.e. MAE numerator.
    """
    if task == "classification":
        preds = outputs.argmax(dim=1)
        correct = (preds == labels).sum().item()
        return float(correct), "acc"

    if task == "regression":
        absolute_error = torch.abs(outputs - labels).sum().item()
        return float(absolute_error), "mae"

    raise ValueError(f"Unknown task: {task}")


def get_metric_name(task: TaskType) -> str:
    if task == "classification":
        return "acc"
    if task == "regression":
        return "mae"
    raise ValueError(f"Unknown task: {task}")


# ============================================================
# 2. Training for one epoch
# ============================================================

def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    epoch: int | None = None,
    task: TaskType = "classification",
    grad_clip: float | None = 1.0,
):
    model.train()

    total_loss = 0.0
    total_metric = 0.0
    total_samples = 0
    metric_name = get_metric_name(task)

    progress_bar = tqdm(
        dataloader,
        desc=f"Train Epoch {epoch}" if epoch is not None else "Training",
        leave=False,
    )

    for inputs, labels in progress_bar:
        inputs = inputs.to(device)
        labels = labels.to(device)

        outputs = model(inputs)
        outputs = _unwrap_model_output(outputs)
        outputs, labels = _prepare_outputs_and_labels(outputs, labels, task)

        loss = loss_fn(outputs, labels)

        optimizer.zero_grad()
        loss.backward()

        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        metric_sum, _ = _compute_metric_sum(outputs, labels, task)
        total_metric += metric_sum

        current_loss = total_loss / total_samples
        current_metric = total_metric / total_samples

        progress_bar.set_postfix({
            "loss": f"{current_loss:.4f}",
            metric_name: f"{current_metric:.4f}",
        })

    avg_loss = total_loss / total_samples
    avg_metric = total_metric / total_samples

    return avg_loss, avg_metric


# ============================================================
# 3. Evaluation
# ============================================================

@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    epoch: int | None = None,
    task: TaskType = "classification",
):
    model.eval()

    total_loss = 0.0
    total_metric = 0.0
    total_samples = 0
    metric_name = get_metric_name(task)

    progress_bar = tqdm(
        dataloader,
        desc=f"Eval Epoch {epoch}" if epoch is not None else "Evaluating",
        leave=False,
    )

    for inputs, labels in progress_bar:
        inputs = inputs.to(device)
        labels = labels.to(device)

        outputs = model(inputs)
        outputs = _unwrap_model_output(outputs)
        outputs, labels = _prepare_outputs_and_labels(outputs, labels, task)

        loss = loss_fn(outputs, labels)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        metric_sum, _ = _compute_metric_sum(outputs, labels, task)
        total_metric += metric_sum

        current_loss = total_loss / total_samples
        current_metric = total_metric / total_samples

        progress_bar.set_postfix({
            "loss": f"{current_loss:.4f}",
            metric_name: f"{current_metric:.4f}",
        })

    avg_loss = total_loss / total_samples
    avg_metric = total_metric / total_samples

    return avg_loss, avg_metric


@torch.no_grad()
def inspect_predictions(model: nn.Module, dataloader: DataLoader, device: torch.device):
    """Inspect prediction/target distribution for regression debugging."""
    model.eval()

    all_preds = []
    all_targets = []

    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)

        pred = model(x)
        pred = _unwrap_model_output(pred)
        pred = pred.squeeze(-1)

        all_preds.append(pred.cpu())
        all_targets.append(y.cpu())

    preds = torch.cat(all_preds, dim=0)
    targets = torch.cat(all_targets, dim=0)

    print("Prediction mean:", preds.mean().item())
    print("Prediction std: ", preds.std().item())
    print("Target mean:    ", targets.mean().item())
    print("Target std:     ", targets.std().item())
    print(
        "Constant-mean baseline MSE:",
        ((targets - targets.mean()) ** 2).mean().item(),
    )


# ============================================================
# 4. Full training loop
# ============================================================

def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    num_epochs: int,
    task: TaskType = "classification",
    grad_clip: float | None = 1.0,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
):
    model.to(device)
    metric_name = get_metric_name(task)

    history = {
        "train_loss": [],
        "train_metric": [],
        "val_loss": [],
        "val_metric": [],
        "metric_name": metric_name,
        "best_epoch": None,
        "best_val_loss": None,
    }

    best_val_loss = float("inf")
    best_epoch = None
    best_model_state = None

    for epoch in range(1, num_epochs + 1):
        train_loss, train_metric = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            epoch=epoch,
            task=task,
            grad_clip=grad_clip,
        )

        val_loss, val_metric = evaluate(
            model=model,
            dataloader=val_loader,
            loss_fn=loss_fn,
            device=device,
            epoch=epoch,
            task=task,
        )

        if scheduler is not None:
            scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_metric"].append(train_metric)
        history["val_loss"].append(val_loss)
        history["val_metric"].append(val_metric)

        print(
            f"Epoch [{epoch:03d}/{num_epochs:03d}] "
            f"Train Loss: {train_loss:.4f} | Train {metric_name}: {train_metric:.4f} "
            f"Val Loss: {val_loss:.4f} | Val {metric_name}: {val_metric:.4f}"
        )

        # Save best model according to validation loss.
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_model_state = copy.deepcopy(model.state_dict())

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    history["best_epoch"] = best_epoch
    history["best_val_loss"] = best_val_loss

    return model, history


# ============================================================
# 5. Plot training history
# ============================================================

def plot_history(history: dict, title: str | None = None, save_path: str | None = None):
    """Plot training/validation loss and metric curves.

    Expected history keys:
        - train_loss
        - val_loss
        - train_metric
        - val_metric
        - metric_name
    """
    import matplotlib.pyplot as plt

    epochs = range(1, len(history["train_loss"]) + 1)
    metric_name = history.get("metric_name", "metric")

    # -------- Loss plot --------
    plt.figure()
    plt.plot(epochs, history["train_loss"], label="Train loss")
    plt.plot(epochs, history["val_loss"], label="Val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss" if title is None else f"{title} - Loss")
    plt.legend()
    plt.grid(True)
    if save_path:
        plt.savefig(save_path + "_loss.png")
    else:
        plt.show()

    # -------- Metric plot --------
    plt.figure()
    plt.plot(epochs, history["train_metric"], label=f"Train {metric_name}")
    plt.plot(epochs, history["val_metric"], label=f"Val {metric_name}")
    plt.xlabel("Epoch")
    plt.ylabel(metric_name)
    plt.title(metric_name if title is None else f"{title} - {metric_name}")
    plt.legend()
    plt.grid(True)
    if save_path:
        plt.savefig(save_path + "_metric.png")
    else:
        plt.show()

# ============================================================
# 6. Example usage
# ============================================================

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# model = MyModel()  # replace with your own model

# loss_fn = nn.CrossEntropyLoss()

# optimizer = torch.optim.Adam(
#     model.parameters(),
#     lr=1e-3,
#     weight_decay=1e-4,
# )

# num_epochs = 20

# model, history = fit(
#     model=model,
#     train_loader=train_loader,
#     val_loader=val_loader,
#     optimizer=optimizer,
#     loss_fn=loss_fn,
#     device=device,
#     num_epochs=num_epochs,
#     task="classification",
# )
