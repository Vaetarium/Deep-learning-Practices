import torch
from modules.LSTM import LSTMCell, LSTMLayer
from modules.GRU import GRUCell, GRULayer
from data.Sequential.MNIST import get_seq_mnist_loaders
from data.Sequential.synthetic import get_parity_dataloaders
from train_eval import *
import torch.nn as nn
import time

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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def mnist_test():
    lstm = RNNClassifier(LSTMLayer(d_in=28, d_hidden=128, batch_first=True)
                         , hidden_dim=128, num_classes=10)
    gru = RNNClassifier(GRULayer(d_in=28, d_hidden=128, batch_first=True), 
                        hidden_dim=128, num_classes=10)
    gru_torch = TorchRNNClassifier(rnn_type="gru", input_dim=28, hidden_dim=128, num_classes=10)

    lstm_torch = TorchRNNClassifier(rnn_type="lstm", input_dim=28, hidden_dim=128, num_classes=10)

    num_epochs = 10
    train_loader, val_loader = get_seq_mnist_loaders(batch_size=256)
    loss_fn = nn.CrossEntropyLoss()
    for model in [#lstm_torch, 
                  #gru_torch,
                  gru, lstm]:  # Train PyTorch models last to see if custom implementations can match them
        model.to(device)
        optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4,)
        print(f"Training {model.rnn.__class__.__name__} on Sequential MNIST")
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
        print(f"Training {model.rnn.__class__.__name__} on Parity Dataset")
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

parity_test()
# mnist_test()