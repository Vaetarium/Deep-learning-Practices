import torch
from torch import nn
from torch.utils.data import DataLoader
from typing import Literal

# ============================================================
# 1. Training for one epoch
# ============================================================

from tqdm import tqdm

def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    epoch: int | None = None,
    task: Literal["classification", "regression"] = "classification",
):
    model.train()

    total_loss = 0.0
    total_metric = 0.0
    total_samples = 0

    progress_bar = tqdm(
        dataloader,
        desc=f"Train Epoch {epoch}" if epoch is not None else "Training",
        leave=False,
    )

    for batch in progress_bar:
        inputs, labels = batch
        inputs = inputs.to(device)
        labels = labels.to(device)

        outputs = model(inputs)

        if isinstance(outputs, tuple):
            outputs = outputs[0]

        # Important for regression:
        # outputs shape may be [batch, 1], labels may be [batch]
        if task == "regression":
            outputs = outputs.squeeze(-1)
            labels = labels.float()
        
        loss = loss_fn(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        if task == "classification":
            preds = outputs.argmax(dim=1)
            metric_value = (preds == labels).sum().item()
            total_metric += metric_value
            metric_name = "acc"
            current_metric = total_metric / total_samples

        elif task == "regression":
            # Here the meaningful metric is MAE
            # MAE = mean absolute error
            batch_mae_sum = torch.abs(outputs - labels).sum().item()
            total_metric += batch_mae_sum
            metric_name = "mae"
            current_metric = total_metric / total_samples

        else:
            raise ValueError(f"Unknown task: {task}")

        current_loss = total_loss / total_samples

        progress_bar.set_postfix({
            "loss": f"{current_loss:.4f}",
            metric_name: f"{current_metric:.4f}",
        })

    avg_loss = total_loss / total_samples
    avg_metric = total_metric / total_samples

    return avg_loss, avg_metric

# ============================================================
# 2. Evaluation
# ============================================================

@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    epoch: int | None = None,
    task: Literal["classification", "regression"] = "classification",
):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    progress_bar = tqdm(
        dataloader,
        desc=f"Eval Epoch {epoch}" if epoch is not None else "Evaluating",
        leave=False,
    )

    for batch in progress_bar:
        inputs, labels = batch
        inputs = inputs.to(device)
        labels = labels.to(device)

        outputs = model(inputs)
        loss = loss_fn(outputs, labels)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size

        preds = outputs.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        total_samples += batch_size

        current_loss = total_loss / total_samples
        current_acc = total_correct / total_samples

        progress_bar.set_postfix({
            "loss": f"{current_loss:.4f}",
            "acc": f"{current_acc:.4f}",
        })

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples

    return avg_loss, accuracy

@torch.no_grad()
def inspect_predictions(model, dataloader, device): # For regression tasks, inspect prediction distribution
    model.eval()

    all_preds = []
    all_targets = []

    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)

        pred = model(x)

        all_preds.append(pred.cpu())
        all_targets.append(y.cpu())

    preds = torch.cat(all_preds, dim=0)
    targets = torch.cat(all_targets, dim=0)

    print("Prediction mean:", preds.mean().item())
    print("Prediction std: ", preds.std().item())
    print("Target mean:    ", targets.mean().item())
    print("Target std:     ", targets.std().item())
    print("Constant-mean baseline MSE:",
          ((targets - targets.mean()) ** 2).mean().item())
# ============================================================
# 3. Full training loop
# ============================================================

def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    num_epochs: int,
    task: Literal["classification", "regression"] = "classification",
):
    model.to(device)

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    best_val_loss = float("inf")
    best_model_state = None

    for epoch in range(1, num_epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            epoch=epoch,
            task=task
        )

        val_loss, val_acc = evaluate(
            model=model,
            dataloader=val_loader,
            loss_fn=loss_fn,
            device=device,
            epoch=epoch,
            task=task
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch [{epoch:03d}/{num_epochs:03d}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
        )

        # Save best model according to validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = {
                k: v.cpu().clone()
                for k, v in model.state_dict().items()
            }

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return model, history

# ============================================================
# 4. Example usage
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
# )