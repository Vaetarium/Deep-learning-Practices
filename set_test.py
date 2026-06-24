import torch
from modules.Transformer import SetTransformerClassifier, ScaledDotProductScore
from modules.deepsets import DeepSetClassifier
from train_eval import *
import torch.nn as nn
import time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def print_results(results):
    print("\n\nSummary of Results:")
    for model_name, metrics in results.items():
        print(f"{model_name}:")
        for metric_name, value in metrics.items():
            print(f"  {metric_name}: {value:.4f}" if isinstance(value, float) else f"  {metric_name}: {value}")

def trafo_deepset_modelNet10():
    from data.Sets.ModelNet import Config, get_dataloaders
    num_classes = 10
    cfg = Config(epochs=20,batch_size=32,name=str(num_classes))
    num_epochs = cfg.epochs
    d_model = 64
    num_heads = 2

    num_points = cfg.num_points
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = get_dataloaders(cfg)
    loss_fn = nn.CrossEntropyLoss()
    settransformer = SetTransformerClassifier(emb_dim=d_model,
                                              ff_dim=64, 
                                              num_layers=0,
                                              num_layers_induced=2,
                                              num_inducing_points=[num_points//2**k for k in range(1,3)],
                                              num_heads=num_heads,
                                              dropout=0.1,
                                              score_fn=ScaledDotProductScore(head_dim=d_model // num_heads), num_classes=num_classes)

    deepset = DeepSetClassifier(num_classes=num_classes, hidden_dim=256)
    results = {}
    for model, lr in [(settransformer,8e-4), 
                  (deepset, 1e-4),
                     ]:
        optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=cfg.weight_decay,)
        print(f"Training {model.__class__.__name__} (#params {sum(p.numel() for p in model.parameters() if p.requires_grad)}) on ModelNet10 Dataset")
        print(f"lr={lr}")
        model.to(device)
        start = time.time()
        model, history = fit(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            num_epochs=num_epochs,
        )
        # if 'Transformer' in model.__class__.__name__:
        #     plot_attention_heatmap(
        #         model=model,
        #         dataloader=val_loader,
        #         device=device,
        #         sample_idx=0,
        #         head_idx=None, #  Mean of all heads
        #         title="Attention weights-{}".format(f" ({model.__class__.__name__})"),
        #         save_path=f"plots/set_test/attention_map/{model.__class__.__name__}_ModelNet10.png"
        #     )
        eval_loss, eval_acc = evaluate(
            model=model,
            dataloader=val_loader,
            loss_fn=loss_fn,
            device=device,
            task="classification"
        )
        end = time.time()
        results[model.__class__.__name__ + f"lr{lr}"] = {
            "eval_loss": eval_loss,
            "eval_acc": eval_acc,
            "training_time": end - start,
        }
        plot_history(history, title=f"{model.__class__.__name__} on ModelNet10", save_path=f"plots/set_test/{model.__class__.__name__}_modelNet10.png")
        print(f"Training Time: {end - start:.4f} seconds")
        print(f"Final Eval Loss: {eval_loss:.4f} | Final Eval Acc: {eval_acc:.4f}")
    print("\n\nSummary of Results:")
    print_results(results)

trafo_deepset_modelNet10()