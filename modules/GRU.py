import torch
import torch.nn as nn
import torch.nn.functional as F

class GRUCell(nn.Module):
    def __init__(self, d_in: int, d_hidden:int, bias: bool = True) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.bias = bias

        # Weights for update and reset gates
        self.weight_hi = nn.Parameter(torch.empty(3 * d_hidden, d_in)) # Weights that operate on inputs
        self.weight_hh = nn.Parameter(torch.empty(3 * d_hidden, d_hidden))
        
        # hidden to hidden weights for generates candidate h~ if we want to do it faithful to the original GRU formulation. But we can also just reuse the same weights for simplicity.
        # self.weight_hh_n = nn.Parameter(torch.empty(d_hidden, d_hidden))

        if self.bias:
            self.bias_hi = nn.Parameter(torch.empty(3*d_hidden))
            self.bias_hh = nn.Parameter(torch.empty(3*d_hidden))

            # self.bias_hh_n = nn.Parameter(torch.empty(d_hidden))
        else:
            self.register_parameter("bias_hi", None)
            self.register_parameter("bias_hh", None)

            # self.register_parameter("bias_hh_n", None)
        
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight_hi)

        # nn.init.orthogonal_(self.weight_hh_n)
        nn.init.orthogonal_(self.weight_hh)

        if self.bias:
            nn.init.zeros_(self.bias_hh)
            nn.init.zeros_(self.bias_hi)
            # nn.init.zeros_(self.bias_hh_n)
            with torch.no_grad():
                self.bias_hi[:self.d_hidden].fill_(1.0) # Fill 1.0 for update gate
    
    def forward(self, 
                x_t: torch.Tensor, 
                state: torch.Tensor) -> torch.Tensor:
        h_prev = state

        x_proj = F.linear(x_t,self.weight_hi, self.bias_hi) # This can be outside the loop and batched for all time steps   
        x_r, x_z, x_n = x_proj.chunk(3, dim=-1)

        h_proj = F.linear(h_prev, self.weight_hh, self.bias_hh)
        h_r, h_z, h_n = h_proj.chunk(3, dim=-1)

        r = torch.sigmoid(x_r + h_r)
        z = torch.sigmoid(x_z + h_z)

        # h_n = r * h_prev
        # h_n = F.linear(h_n, self.weight_hh_n, self.bias_hh_n)
  
        n = torch.tanh(x_n + r * h_n)

        h = (1 - z) * n + z * h_prev
        return h
    
class GRULayer(nn.Module):
    def __init__(self, d_in: int, d_hidden:int, 
                 bias: bool = True, batch_first: bool = True) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.batch_first = batch_first
        self.cell = GRUCell(d_in=d_in, d_hidden=d_hidden, bias=bias)

    def forward(self, 
                x: torch.tensor, 
                state: torch.tensor = None) -> tuple[torch.tensor, torch.tensor]:
        if x.dim() != 3:
            raise ValueError(f"Expected 3D tensor, got shape {x.shape}")
        
        if not self.batch_first: # Then batch second?
            x = x.transpose(0,1)
        
        batch_size, seq_len, _ = x.shape
        if state is None:
            h_t = x.new_zeros(batch_size, self.d_hidden)
        else:
            h_t = state
        
        outputs = []
        for x_t in x.unbind(dim=1): # x_t: [B, d_in] X: [B, T, d_in]
            h_t = self.cell(x_t, h_t)
            outputs.append(h_t)
        
        y = torch.stack(outputs, dim = 1)

        return y, h_t