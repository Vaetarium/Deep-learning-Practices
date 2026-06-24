import torch
from modules.LSTM import LSTMCell, LSTMLayer
from modules.GRU import GRUCell, GRULayer
from data.Sequential.MNIST import get_seq_mnist_loaders
from data.Sequential.synthetic import get_multi_marked_first_recall_dataloaders, get_slot_associative_recall_dataloaders, get_associative_recall_dataloaders, get_adding_problem_dataloaders, get_delayed_recall_dataloaders, get_parity_dataloaders
from modules.Transformer import NegativeSquaredDistanceScore, NormalizedDotProductScore, TransformerClassifier, SlotTransformerClassifier, ScaledDotProductScore, CosineAttentionScore, BilinearAttentionScore, AdditiveAttentionScore
from train_eval import *
import torch.nn as nn
import time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class RNNClassifier(nn.Module):
    def __init__(
        self,
        rnn,
        hidden_dim,
        num_classes=10,
    ):
        super().__init__()
        self.rnn = rnn
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        """
        x: [batch_size, seq_len, input_dim]
        """

        output = self.rnn(x)

        # Case 1: your RNN returns only final hidden state
        if isinstance(output, torch.Tensor):
            h_last = output

        # Case 2: your RNN returns tuple of (all_hidden_states, final_hidden_state)
        elif isinstance(output, tuple):
            if len(output) == 2:
                _, h_last = output
                if isinstance(h_last, tuple):
                    h_last = h_last[0]  # If final state is (h, c), take h
                assert h_last.dim() == 2, "Expected final hidden state to be 2D (batch_size, hidden_dim)"
            else:
                raise ValueError("Unexpected RNN output tuple format.")
        else:
            raise TypeError("Unexpected RNN output type.")

        logits = self.classifier(h_last)
        return logits

class TorchRNNClassifier(nn.Module):
    def __init__(self, rnn_type, input_dim, hidden_dim, num_classes):
        super().__init__()

        if rnn_type == "gru":
            self.rnn = nn.GRU(
                input_size=input_dim,
                hidden_size=hidden_dim,
                batch_first=True,
            )
        elif rnn_type == "lstm":
            self.rnn = nn.LSTM(
                input_size=input_dim,
                hidden_size=hidden_dim,
                batch_first=True,
            )
        elif rnn_type == "rnn":
            self.rnn = nn.RNN(
                input_size=input_dim,
                hidden_size=hidden_dim,
                batch_first=True,
            )
        else:
            raise ValueError(rnn_type)

        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        output, final_state = self.rnn(x)

        if isinstance(final_state, tuple):
            h_last = final_state[0]  # LSTM: (h, c)
        else:
            h_last = final_state     # GRU: h

        h_last = h_last[-1]          # [num_layers, B, H] -> [B, H]

        return self.classifier(h_last)

def print_results(results):
    print("\n\nSummary of Results:")
    for model_name, metrics in results.items():
        print(f"{model_name}:")
        for metric_name, value in metrics.items():
            print(f"  {metric_name}: {value:.4f}" if isinstance(value, float) else f"  {metric_name}: {value}")


def mnist_test_rnn():
    lstm = RNNClassifier(LSTMLayer(d_in=28, d_hidden=128, batch_first=True)
                         , hidden_dim=128, num_classes=10)
    gru = RNNClassifier(GRULayer(d_in=28, d_hidden=128, batch_first=True), 
                            hidden_dim=128, num_classes=10)
    gru_torch = TorchRNNClassifier(rnn_type="gru", input_dim=28, hidden_dim=128, num_classes=10)

    lstm_torch = TorchRNNClassifier(rnn_type="lstm", input_dim=28, hidden_dim=128, num_classes=10)
        
    num_epochs = 10
    train_loader, val_loader = get_seq_mnist_loaders(batch_size=256)
    loss_fn = nn.CrossEntropyLoss()
    results = {}
    for model in [#lstm_torch, 
                  #gru_torch,
                  gru, lstm, 
                  ]:  # Train PyTorch models last to see if custom implementations can match them
        model.to(device)
        optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4,)
        print(f"Training {model.rnn.__class__.__name__ if hasattr(model, 'rnn') else model.__class__.__name__} on Sequential MNIST")
        start = time.time()
        model, history = fit(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            num_epochs=num_epochs,
            task="classification"
        )
        eval_loss, eval_acc = evaluate(
            model=model,
            dataloader=val_loader,
            loss_fn=loss_fn,
            device=device,
            task="classification"
        )
        end = time.time()
        plot_history(history, title=f"{model.rnn.__class__.__name__ if hasattr(model, 'rnn') else model.__class__.__name__} on Sequential MNIST", save_path=f"plots/{model.rnn.__class__.__name__ if hasattr(model, 'rnn') else model.__class__.__name__}_seq_mnist_history.png")
        results[model.rnn.__class__.__name__ if hasattr(model, 'rnn') else model.__class__.__name__] = {
            "eval_loss": eval_loss,
            "eval_acc": eval_acc,
            "training_time": end - start,
        }
        print(f"Training Time: {end - start:.4f} seconds")
        print(f"Final Eval Loss: {eval_loss:.4f} | Final Eval Acc: {eval_acc:.4f}")
    print_results(results)

def mnist_test_trafo():
    num_epochs = 10
    head_dim = 28
    num_heads = 4
    train_loader, val_loader = get_seq_mnist_loaders(batch_size=256)
    loss_fn = nn.CrossEntropyLoss()
    results = {}
    for score_fn in [ScaledDotProductScore(head_dim=head_dim), 
                     CosineAttentionScore(), 
                     BilinearAttentionScore(num_heads=num_heads, head_dim=head_dim), 
                     AdditiveAttentionScore(num_heads=num_heads, head_dim=head_dim, hidden_dim=64)]:
         # Train PyTorch models last to see if custom implementations can match them
        model = TransformerClassifier(
            score_fn=score_fn,
            vocab_size=256,
            seq_len=128,
            emb_dim=28,
            num_heads=num_heads,
            ff_dim=28 * 4,
            num_layers=2,
            num_classes=10,
        )
        model.to(device)
        optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4,)
        print(f"Training {score_fn.__class__.__name__} on Sequential MNIST")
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
        plot_history(history, title=f"{score_fn.__class__.__name__} on Sequential MNIST", save_path=f"plots/{score_fn.__class__.__name__}_seq_mnist_history.png")
        eval_loss, eval_acc = evaluate(
            model=model,
            dataloader=val_loader,
            loss_fn=loss_fn,
            device=device,
        )
        end = time.time()
        results[score_fn.__class__.__name__] = {
            "eval_loss": eval_loss,
            "eval_acc": eval_acc,
            "training_time": end - start,
        }
        print(f"Training Time: {end - start:.4f} seconds")
        print(f"Final Eval Loss: {eval_loss:.4f} | Final Eval Acc: {eval_acc:.4f}")
    print_results(results)

def adding_problem_test():
    train_loader, val_loader = get_adding_problem_dataloaders(
        batch_size=128,
        seq_len=100,
        train_samples=20_000,
        val_samples=5_000,
    )

    models = {
        "RNN": TorchRNNClassifier(
            rnn_type="rnn",
            input_dim=2,
            hidden_dim=128,
            num_classes=1,
        ),
        "LSTM": TorchRNNClassifier(
            rnn_type="lstm",
            input_dim=2,
            hidden_dim=128,
            num_classes=1,
        ),
        # "GRU": TorchRNNClassifier(
        #     rnn_type="gru",
        #     input_dim=2,
        #     hidden_dim=128,
        #     num_classes=1,
        # ),
        # "Transformer": TransformerClassifier(
        #     score_fn=ScaledDotProductScore(head_dim=32),
        #     vocab_size=100,  # Not used since input is continuous, but set to seq_len for safety
        #     seq_len=100,
        #     emb_dim=2,
        #     num_heads=1,
        #     ff_dim=128,
        #     num_layers=2,
        #     num_classes=1,
        # ),
        #"myLSTM": RNNClassifier(LSTMLayer(d_in=2, d_hidden=128, batch_first=True), hidden_dim=128, num_classes=1),
        #"myGRU":RNNClassifier(GRULayer(d_in=28, d_hidden=128, batch_first=True), hidden_dim=128, num_classes=10)
    }

    num_epochs = 50
    loss_fn = nn.MSELoss()
    results = {}

    for name, model in models.items():
        model = model.to(device)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=3e-3,
        )

        print(f"\nTraining {name} on Adding Problem")

        start = time.time()

        model, history = fit(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            num_epochs=num_epochs,
            task="regression",
        )

        eval_loss, _ = evaluate(
            model=model,
            dataloader=val_loader,
            loss_fn=loss_fn,
            device=device,
            task="regression",
        )

        end = time.time()

        print(f"Training Time: {end - start:.4f} seconds")
        print(f"Final Eval Loss: {eval_loss:.6f}")

        inspect_predictions(model, val_loader, device)

        results[name] = {
            "eval_loss": eval_loss,
            "training_time": end - start,
        }

    print_results(results)



def delayed_marked_recall_test():
    def init_recurrent_model(model):
        rnn = model.rnn

        for name, param in rnn.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

        # LSTM gate order in PyTorch: input, forget, cell, output
        if isinstance(rnn, nn.LSTM):
            for name, param in rnn.named_parameters():
                if "bias" in name:
                    hidden_dim = param.shape[0] // 4
                    param.data[hidden_dim:2 * hidden_dim].fill_(1.0)
    num_classes = 60
    num_head = 1
    head_dim = (num_classes + 1) //num_head

    models = {
        # "RNN": TorchRNNClassifier(
        #     rnn_type="rnn",
        #     input_dim=num_classes + 1, # one-hot encoding of input token + mask token
        #     hidden_dim=128,
        #     num_classes=num_classes,
        # ),
        # "LSTM": TorchRNNClassifier(
        #     rnn_type="lstm",
        #     input_dim=num_classes + 1, # one-hot encoding of input token + mask token
        #     hidden_dim=128,
        #     num_classes=num_classes,
        # ),
        # "GRU": TorchRNNClassifier(
        #     rnn_type="gru",
        #     input_dim=num_classes + 1, # one-hot encoding of input token + mask token
        #     hidden_dim=128,
        #     num_classes=num_classes,
        # ),
        "Transformer_Sinusoidal_pe": TransformerClassifier(
            score_fn=ScaledDotProductScore(head_dim=head_dim),
            vocab_size=100,  # Not used since input is continuous, but set to seq_len for safety
            seq_len=256,
            emb_dim=num_classes + 1, # one-hot encoding of input token + mask token
            num_heads=1,
            ff_dim=128,
            num_layers=2,
            num_classes=num_classes,
            pe_type='Sinusoidal'
        ),
        "Transformer_learned_pe": TransformerClassifier(
            score_fn=ScaledDotProductScore(head_dim=head_dim),
            vocab_size=100,  # Not used since input is continuous, but set to seq_len for safety
            seq_len=256,
            emb_dim=num_classes + 1, # one-hot encoding of input token + mask token
            num_heads=1,
            ff_dim=128,
            num_layers=2,
            num_classes=num_classes,
            pe_type='Learned'
        ),
        # "Transformer_no_pe": TransformerClassifier(
        #     score_fn=ScaledDotProductScore(head_dim=head_dim),
        #     vocab_size=100,  # Not used since input is continuous, but set to seq_len for safety
        #     seq_len=256,
        #     emb_dim=num_classes + 1, # one-hot encoding of input token + mask token
        #     num_heads=1,
        #     ff_dim=128,
        #     num_layers=2,
        #     num_classes=num_classes,
        #     use_positional_encoding=False,
        # ),
        #"myLSTM": RNNClassifier(LSTMLayer(d_in=2, d_hidden=128, batch_first=True), hidden_dim=128, num_classes=10),
        #"myGRU":RNNClassifier(GRULayer(d_in=28, d_hidden=128, batch_first=True), hidden_dim=128, num_classes=10)
    }
    train_loader, val_loader = get_delayed_recall_dataloaders(
        batch_size=128,
        seq_len=50,
        train_samples=20_000,
        val_samples=5_000,
        num_classes=num_classes,
        distractors=True,
    ) if all("Transformer" not in name for name in models) else get_multi_marked_first_recall_dataloaders(
        batch_size=128,
        seq_len=80,
        train_samples=20_000,
        val_samples=5_000,
        num_classes=num_classes,
        num_markers=4,
        distractors=True,
    )
    num_epochs = 20
    loss_fn = nn.CrossEntropyLoss()
    results = {}

    for name, model in models.items():
        if name in ["RNN", "LSTM", "GRU"]:
            init_recurrent_model(model)
        model = model.to(device)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=3e-3,
        )

        print(f"\nTraining {name} on delayed Marked Recall Problem {'(multi-marked first recall version)' if 'Transformer' in models else ''}")

        start = time.time()

        model, history = fit(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            num_epochs=num_epochs,
            task="classification",
        )
        if "Transformer" in name:
            plot_attention_heatmap(
                model=model,
                dataloader=val_loader,
                device=device,
                sample_idx=0,
                head_idx=None, #  Mean of all heads
                title="Attention weights-{}".format(f" ({name})"),
                save_path=f"plots/across_arch_comparisons/attention_map/{name}_delayed_marked_recall_attention_heatmap.png"
            )
        eval_loss, eval_acc = evaluate(
            model=model,
            dataloader=val_loader,
            loss_fn=loss_fn,
            device=device,
            task="classification",
        )

        end = time.time()
        plot_history(history, title=f"{name} on Delayed Marked Recall", save_path=f"plots/across_arch_comparisons/{name}_delayed_marked_recall_history.png")
        print(f"Training Time: {end - start:.4f} seconds")
        print(f"Final Eval Loss: {eval_loss:.6f} | Final Eval Acc: {eval_acc:.4f}")

        results[name] = {
            "eval_loss": eval_loss,
            "eval_acc": eval_acc,
            "training_time": end - start,
        }

    print_results(results)

def parity_check(train_loader):
    ys = []
    for _, y in train_loader:
        ys.append(y)

    ys = torch.cat(ys)

    print("label counts:", torch.bincount(ys))
    print("label ratio:", torch.bincount(ys).float() / len(ys))

def parity_test():
    lstm = RNNClassifier(LSTMLayer(d_in=1, d_hidden=128, batch_first=True)
                         , hidden_dim=128, num_classes=2)
    gru = RNNClassifier(GRULayer(d_in=1, d_hidden=128, batch_first=True), 
                        hidden_dim=128, num_classes=2)
    gru_torch = TorchRNNClassifier(rnn_type="gru", input_dim=1, hidden_dim=128, num_classes=2)

    lstm_torch = TorchRNNClassifier(rnn_type="lstm", input_dim=1, hidden_dim=128, num_classes=2)

    traformer_classifier = TransformerClassifier(
        score_fn=ScaledDotProductScore(head_dim=32),
        vocab_size=3, # 0, 1, pad
        seq_len=100,
        emb_dim=128,
        num_heads=4,
        ff_dim=128 * 4,
        num_layers=3,
        num_classes=2,
    )
    num_epochs = 10
    train_loader, val_loader = get_parity_dataloaders(batch_size=256, seq_len=100)
    parity_check(train_loader)
    loss_fn = nn.CrossEntropyLoss()
    for model in [# gru_torch,lstm_torch,
                  gru,lstm]:
        optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4,)
        print(f"Training {model.rnn.__class__.__name__ if hasattr(model, 'rnn') else model.__class__.__name__} on Parity Dataset")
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
        eval_loss, eval_acc = evaluate(
            model=model,
            dataloader=val_loader,
            loss_fn=loss_fn,
            device=device,
        )
        end = time.time()
        print(f"Training Time: {end - start:.4f} seconds")
        print(f"Final Eval Loss: {eval_loss:.4f} | Final Eval Acc: {eval_acc:.4f}")


def compare_transformer_classifier_associative_recall():

    num_epochs = 20
    d_model = 128
    head_dim = 32
    num_heads = 4

    num_values = 5
    num_keys = 5
    num_pairs = 5
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = get_associative_recall_dataloaders(num_samples=10_000, num_keys=num_keys, num_values=num_values,
                                                                  num_pairs=num_pairs, batch_size=64) #vocab_size = num_keys + num_values + 2
    vocab_size = num_keys + num_values + 2
    loss_fn = nn.CrossEntropyLoss()

    results = {}
    for score_fn in [ScaledDotProductScore(head_dim=head_dim), 
                     CosineAttentionScore(), 
                     #BilinearAttentionScore(num_heads=num_heads, head_dim=head_dim), 
                     #AdditiveAttentionScore(num_heads=num_heads, head_dim=head_dim, hidden_dim=64)
                     ]:
        model =  TransformerClassifier(
        score_fn=score_fn,
        vocab_size=vocab_size,
        seq_len=128, # A upperbound of sequence length for positional encoding, should be >= 2 * num_pairs + 2 (for query and key)
        emb_dim=d_model,
        num_heads=num_heads,
        ff_dim=d_model * 4,
        num_layers=3,
        num_classes=num_pairs * 2 + 2,#num_values, # predict the value token corresponding to query key, so num_classes = num_values
    )
        optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4,)
        print(f"Training {score_fn.__class__.__name__} on associative recall Dataset")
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
        eval_loss, eval_acc = evaluate(
            model=model,
            dataloader=val_loader,
            loss_fn=loss_fn,
            device=device,
        )
        end = time.time()
        results[score_fn.__class__.__name__] = {
            "eval_loss": eval_loss,
            "eval_acc": eval_acc,
            "training_time": end - start,
        }
        plot_history(history, title=f"{score_fn.__class__.__name__} on Associative Recall", save_path=f"plots/trafo_test/{score_fn.__class__.__name__}_associative_recall_history.png")
        print(f"Training Time: {end - start:.4f} seconds")
        print(f"Final Eval Loss: {eval_loss:.4f} | Final Eval Acc: {eval_acc:.4f}")
    print("\n\nSummary of Results:")
    print_results(results)

def compare_transformer_classifier_associative_recall_slot():
    num_epochs = 20
    d_model = 128
    head_dim = 32
    num_heads = 4

    num_values = 64
    num_keys = 64
    num_pairs = 30
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = get_slot_associative_recall_dataloaders(num_samples=10_000, num_keys=num_keys, num_values=num_values,
                                                                  num_pairs=num_pairs, batch_size=64) #vocab_size = num_keys + num_values + 2
    vocab_size = num_keys + num_values + 2
    loss_fn = nn.CrossEntropyLoss()

    results = {}
    for score_fn in [ScaledDotProductScore(head_dim=head_dim), 
                     NegativeSquaredDistanceScore(temperature=1.0),
                     NormalizedDotProductScore(init_temperature=10, eps=1e-6),
                     CosineAttentionScore(), 
                     BilinearAttentionScore(num_heads=num_heads, head_dim=head_dim), 
                     #AdditiveAttentionScore(num_heads=num_heads, head_dim=head_dim, hidden_dim=128)
                     ]:
        model =  SlotTransformerClassifier(
        score_fn=score_fn,
        num_keys=num_keys,
        num_values=num_values,# predict the value token corresponding to query key, so num_classes = num_values
        seq_len=128,
        emb_dim=d_model,
        num_heads=num_heads,
        ff_dim=d_model * 4,
        num_layers=3,
    )
        optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4,)
        print(f"Training {score_fn.__class__.__name__} on associative recall Dataset")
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
        plot_attention_heatmap(
            model=model,
            dataloader=val_loader,
            device=device,
            sample_idx=0,
            head_idx=None, #  Mean of all heads
            title="Attention weights-{}".format(f" ({score_fn.__class__.__name__})"),
            save_path=f"plots/trafo_test/attention_map/{score_fn.__class__.__name__}_associative_recall_attention_heatmap.png"
        )
        eval_loss, eval_acc = evaluate(
            model=model,
            dataloader=val_loader,
            loss_fn=loss_fn,
            device=device,
        )
        end = time.time()
        results[score_fn.__class__.__name__] = {
            "eval_loss": eval_loss,
            "eval_acc": eval_acc,
            "training_time": end - start,
        }
        plot_history(history, title=f"{score_fn.__class__.__name__} on Slot Associative Recall", save_path=f"plots/trafo_test/{score_fn.__class__.__name__}_associative_recall_history.png")
        print(f"Training Time: {end - start:.4f} seconds")
        print(f"Final Eval Loss: {eval_loss:.4f} | Final Eval Acc: {eval_acc:.4f}")
    print("\n\nSummary of Results:")
    print_results(results)

# adding_problem_test()
# parity_test()
# mnist_test_rnn()
#compare_transformer_classifier_associative_recall_slot()
delayed_marked_recall_test()

