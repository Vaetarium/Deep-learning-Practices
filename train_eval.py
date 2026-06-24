import copy
import math
import os
import os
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


def move_to_device(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device)

    if isinstance(x, (list, tuple)):
        return type(x)(move_to_device(item, device) for item in x)

    if isinstance(x, dict):
        return {k: move_to_device(v, device) for k, v in x.items()}

    # Works for PyTorch Geometric Data / Batch objects
    if hasattr(x, "to"):
        return x.to(device)

    return x


def unpack_batch(batch):
    """
    Converts dataloader output to: inputs, labels
    """

    # Normal PyTorch case:
    # dataloader yields (inputs, labels)
    if isinstance(batch, (list, tuple)) and len(batch) == 2:
        inputs, labels = batch
        return inputs, labels

    # PyTorch Geometric case:
    # dataloader yields one DataBatch object, e.g.
    # DataBatch(pos=[32768, 3], y=[32], batch=[32768], ptr=[33])
    if hasattr(batch, "y"):
        inputs = batch
        labels = batch.y
        return inputs, labels

    raise ValueError(f"Unsupported batch format: {type(batch)}")


def call_model(model, inputs):
    if isinstance(inputs, torch.Tensor):
        return model(inputs)

    if isinstance(inputs, (list, tuple)):
        return model(*inputs)

    # For PyG DataBatch or custom batch objects
    return model(inputs)

def run_one_epoch(
    model,
    dataloader,
    loss_fn,
    device,
    task,
    metric_name,
    optimizer=None,
    grad_clip=None,
    epoch=None,
    desc=None,
):
    is_train = optimizer is not None
    if metric_name is None:
        metric_name = get_metric_name(task)
    if is_train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_metric = 0.0
    total_samples = 0

    if desc is None:
        if is_train:
            desc = f"Train Epoch {epoch}" if epoch is not None else "Training"
        else:
            desc = "Evaluating"

    progress_bar = tqdm(dataloader, desc=desc, leave=False)

    # Enables grad only during training
    with torch.set_grad_enabled(is_train):
        for batch in progress_bar:
            inputs, labels = unpack_batch(batch)

            inputs = move_to_device(inputs, device)
            labels = labels.to(device)

            outputs = call_model(model, inputs)

            outputs = _unwrap_model_output(outputs)
            outputs, labels = _prepare_outputs_and_labels(outputs, labels, task)

            loss = loss_fn(outputs, labels)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()

                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        max_norm=grad_clip,
                    )

                optimizer.step()

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            # Safer to detach outputs for metrics
            metric_sum, _ = _compute_metric_sum(
                outputs.detach(),
                labels.detach(),
                task,
            )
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
# 2. Training for one epoch
# ============================================================


def train_one_epoch(
    model,
    dataloader,
    loss_fn,
    optimizer,
    device,
    task,
    metric_name,
    epoch=None,
    grad_clip=None,
):
    return run_one_epoch(
        model=model,
        dataloader=dataloader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        device=device,
        task=task,
        metric_name=metric_name,
        epoch=epoch,
        grad_clip=grad_clip,
    )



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
    metric_name: str = None,
    task: TaskType = "classification",
):
    return run_one_epoch(
        model=model,
        dataloader=dataloader,
        loss_fn=loss_fn,
        optimizer=None,
        device=device,
        task=task,
        epoch=epoch,
        metric_name=metric_name,
        desc="Evaluating",
    )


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
            metric_name=metric_name,
            grad_clip=grad_clip,
        )


        val_loss, val_metric = evaluate(
            model=model,
            dataloader=val_loader,
            loss_fn=loss_fn,
            device=device,
            epoch=epoch,
            metric_name=metric_name,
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
        if os.path.dirname(save_path) and not os.path.exists(os.path.dirname(save_path)):
            os.makedirs(os.path.dirname(save_path))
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
        if os.path.dirname(save_path) and not os.path.exists(os.path.dirname(save_path)):
            os.makedirs(os.path.dirname(save_path))
        plt.savefig(save_path + "_metric.png")
    else:
        plt.show()

# ============================================================
# 6. Plot attention heatmap
# ============================================================

@torch.no_grad()
def plot_attention_heatmap(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    sample_idx: int = 0,
    head_idx: int | None = 0,
    token_labels: list[str] | None = None,
    title: str | None = None,
    save_path: str | None = None,
):
    """Plot attention score heatmap for one sample after training.

    Assumes the model returns:
        outputs, attention_weights

    where attention_weights is either:
        [batch, heads, query_len, key_len]
    or:
        [batch, query_len, key_len]

    Args:
        model: trained model
        dataloader: validation/test dataloader
        device: torch device
        sample_idx: which sample inside the first batch to visualize
        head_idx: which attention head to visualize.
                  If None and attention has multiple heads, average over heads.
        token_labels: optional labels for x/y ticks
        title: optional plot title
    """
    import matplotlib.pyplot as plt

    model.eval()

    batch = next(iter(dataloader))
    inputs, labels = unpack_batch(batch)
    inputs, labels = batch
    sample_input = [inp[sample_idx] for inp in inputs] if isinstance(inputs, list) else inputs[sample_idx]
    print(f"inputs is: {sample_input}, labels is: {labels[sample_idx]}")
    if isinstance(inputs, list):
        inputs = tuple(inp.to(device) for inp in inputs)
    else:
        inputs = inputs.to(device)


    outputs = model(inputs, return_attn_weights=True) if isinstance(inputs, torch.Tensor) else model(*inputs, return_attn_weights=True)

    if not isinstance(outputs, tuple) or len(outputs) < 2:
        raise ValueError(
            "Expected model to return (logits, attention_weights). "
            "You may need to modify your model forward() method."
        )

    _, attn_weights = outputs
    
    if isinstance(attn_weights, list):
        attn_matrices = []

        for attn in attn_weights:
            attn = attn.detach().cpu()

            if attn.dim() == 4:
                if head_idx is None:
                    attn_matrix = attn[sample_idx].mean(dim=0)
                else:
                    attn_matrix = attn[sample_idx, head_idx]
            elif attn.dim() == 3:
                attn_matrix = attn[sample_idx]
            else:
                raise ValueError(f"Unexpected attention shape: {attn.shape}")

            attn_matrices.append(attn_matrix)

        vmax = max(matrix.max().item() for matrix in attn_matrices)
        num_layers = len(attn_weights)

        # Choose a nice grid size
        num_cols = min(4, num_layers)
        num_rows = math.ceil(num_layers / num_cols)
        fig, axes = plt.subplots(
            num_rows,
            num_cols,
            figsize=(4 * num_cols, 3.5 * num_rows),
            squeeze=False,
        )

        last_im = None
        for layer_idx, attn in enumerate(attn_weights):
            row = layer_idx // num_cols
            col = layer_idx % num_cols
            ax = axes[row][col]

            attn = attn.detach().cpu()

            # Case 1: [batch, heads, query_len, key_len]
            if attn.dim() == 4:
                if head_idx is None:
                    attn_matrix = attn[sample_idx].mean(dim=0)
                    head_name = "avg heads"
                else:
                    attn_matrix = attn[sample_idx, head_idx]
                    head_name = f"head {head_idx}"

            # Case 2: [batch, query_len, key_len]
            elif attn.dim() == 3:
                attn_matrix = attn[sample_idx]
                head_name = "single head"

            else:
                raise ValueError(
                    f"Unexpected attention shape at layer {layer_idx}: {attn.shape}"
                )

            last_im = ax.imshow(
                        attn_matrix,
                        aspect="auto",
                        vmin=0.0,
                        vmax=vmax,
                    )
            ax.set_title(f"Layer {layer_idx} ({head_name})")
            ax.set_xlabel("Key position")
            ax.set_ylabel("Query position")

            if token_labels is not None:
                seq_len = len(token_labels)
                ax.set_xticks(range(seq_len))
                ax.set_xticklabels(token_labels, rotation=90)
                ax.set_yticks(range(seq_len))
                ax.set_yticklabels(token_labels)

        # Hide unused subplots
        for layer_idx in range(num_layers, num_rows * num_cols):
            row = layer_idx // num_cols
            col = layer_idx % num_cols
            axes[row][col].axis("off")

        if title is not None:
            fig.suptitle(title, fontsize=14)

        fig.subplots_adjust(
            right=0.88,
            top=0.82,
            wspace=0.25,
            hspace=0.35,
        )

        cbar_ax = fig.add_axes([0.90, 0.20, 0.015, 0.60])

        if last_im is not None:
            fig.colorbar(
                last_im,
                cax=cbar_ax,
                label="Attention weight",
            )
        if save_path:
            if os.path.dirname(save_path) and not os.path.exists(os.path.dirname(save_path)):
                os.makedirs(os.path.dirname(save_path))
            plt.savefig(save_path + "_attention.png")
        else:
            plt.show()
        return # We are done if we plotted all layers
    # Move attention to CPU
    attn = attn.detach().cpu()

    # Case 1: [batch, heads, query_len, key_len]
    if attn.dim() == 4:
        if head_idx is None:
            attn_matrix = attn[sample_idx].mean(dim=0)
            head_name = "mean over heads"
        else:
            attn_matrix = attn[sample_idx, head_idx]
            head_name = f"head {head_idx}"

    # Case 2: [batch, query_len, key_len]
    elif attn.dim() == 3:
        attn_matrix = attn[sample_idx]
        head_name = "single-head attention"

    else:
        raise ValueError(
            f"Unexpected attention shape: {attn.shape}. "
            "Expected [batch, heads, query_len, key_len] or [batch, query_len, key_len]."
        )

    plt.figure(figsize=(7, 6))
    plt.imshow(attn_matrix, aspect="auto")
    plt.colorbar(label="Attention weight")

    plt.xlabel("Key position")
    plt.ylabel("Query position")

    if token_labels is not None:
        seq_len = len(token_labels)
        plt.xticks(range(seq_len), token_labels, rotation=90)
        plt.yticks(range(seq_len), token_labels)

    if title is None:
        plt.title(f"Attention heatmap ({head_name})")
    else:
        plt.title(f"{title} ({head_name})")

    plt.tight_layout()
    if save_path:
        if os.path.dirname(save_path) and not os.path.exists(os.path.dirname(save_path)):
            os.makedirs(os.path.dirname(save_path))
        plt.savefig(save_path + "_attention.png")
    else:
        plt.show()

# ============================================================
# 7. Example usage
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
