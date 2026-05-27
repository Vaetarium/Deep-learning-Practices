import torch
import torch.nn as nn
import torch.nn.functional as F

class LSTMCell(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, bias: bool = True) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.bias = bias

        # Weights for input, forget, cell, and output gates
        self.weight_hi = nn.Parameter(torch.empty(4 * d_hidden, d_in))  # Weights that operate on inputs
        self.weight_hh = nn.Parameter(torch.empty(4 * d_hidden, d_hidden))  # Weights that operate on hidden state

        if self.bias:
            self.bias_hi = nn.Parameter(torch.empty(4 * d_hidden))
            self.bias_hh = nn.Parameter(torch.empty(4 * d_hidden))
        else:
            self.register_parameter("bias_hi", None)
            self.register_parameter("bias_hh", None)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight_hi)
        nn.init.orthogonal_(self.weight_hh)

        if self.bias:
            nn.init.zeros_(self.bias_hh)
            nn.init.zeros_(self.bias_hi)
            with torch.no_grad():
                self.bias_hi[self.d_hidden:2*self.d_hidden].fill_(1.0)  # Fill 1.0 for forget gate

    def forward(self,
                x_t: torch.Tensor,
                state: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        h_prev, c_prev = state

        x_proj = F.linear(x_t, self.weight_hi, self.bias_hi)
        h_proj = F.linear(h_prev, self.weight_hh, self.bias_hh)

        gates = x_proj + h_proj
        i, f, g, o = gates.chunk(4, dim=-1)

        i = torch.sigmoid(i)  # Input gate
        f = torch.sigmoid(f)  # Forget gate
        g = torch.tanh(g)     # Cell gate
        o = torch.sigmoid(o)  # Output gate

        c_t = f * c_prev + i * g
        h_t = o * torch.tanh(c_t)

        return h_t, (h_t, c_t)


class LSTMLayer(nn.Module):
    def __init__(self, d_in: int, d_hidden: int,
                 bias: bool = True, batch_first: bool = True) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.batch_first = batch_first
        self.cell = LSTMCell(d_in=d_in, d_hidden=d_hidden, bias=bias)

    def forward(self,
                x: torch.Tensor,
                state: tuple[torch.Tensor, torch.Tensor] = None) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if x.dim() != 3:
            raise ValueError(f"Expected 3D tensor, got shape {x.shape}")

        if not self.batch_first:  # Then batch second
            x = x.transpose(0, 1)

        batch_size, seq_len, _ = x.shape
        if state is None:
            h_t = x.new_zeros(batch_size, self.d_hidden)
            c_t = x.new_zeros(batch_size, self.d_hidden)
        else:
            h_t, c_t = state

        outputs = []
        for x_t in x.unbind(dim=1):  # x_t: [B, d_in] x: [B, T, d_in]
            h_t, (h_t, c_t) = self.cell(x_t, (h_t, c_t))
            outputs.append(h_t)

        y = torch.stack(outputs, dim=1)

        return y, (h_t, c_t)
