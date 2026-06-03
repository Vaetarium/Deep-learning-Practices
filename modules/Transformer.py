import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from abc import ABC, abstractmethod

class AttentionScoreFunction(nn.Module, ABC):
    """
    Abstract class for explicit attention score functions.

    Input:
        q: (B, H, T_q, D_h)
        k: (B, H, T_k, D_h)

    Output:
        scores: (B, H, T_q, T_k)
    """

    @abstractmethod
    def forward(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        pass


class ScaledDotProductScore(AttentionScoreFunction):
    def __init__(self, head_dim: int):
        super().__init__()
        self.scale = math.sqrt(head_dim)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        return torch.matmul(q, k.transpose(-2, -1)) / self.scale

class CosineAttentionScore(AttentionScoreFunction):
    def __init__(self, temperature: float = 1.0, eps: float = 1e-8):
        super().__init__()
        self.temperature = temperature
        self.eps = eps

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        q = F.normalize(q, p=2, dim=-1, eps=self.eps)
        k = F.normalize(k, p=2, dim=-1, eps=self.eps)

        return self.temperature * torch.matmul(q, k.transpose(-2, -1))
    
class BilinearAttentionScore(AttentionScoreFunction):
    def __init__(self, num_heads: int, head_dim: int):
        super().__init__()

        self.weight = nn.Parameter(
            torch.empty(num_heads, head_dim, head_dim)
        )

        nn.init.xavier_uniform_(self.weight)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """
        q: (B, H, T_q, D_h)
        k: (B, H, T_k, D_h)

        scores: (B, H, T_q, T_k)
        """

        # qW: (B, H, T_q, D_h)
        qW = torch.einsum("bhtd,hde->bhte", q, self.weight)

        # scores: (B, H, T_q, T_k)
        scores = torch.matmul(qW, k.transpose(-2, -1))

        return scores

class AdditiveAttentionScore(AttentionScoreFunction):
    """
    Additive/Bahdanau-style attention score function.

    Input:
        q: (B, H, T_q, D_h)
        k: (B, H, T_k, D_h)

    Output:
        scores: (B, H, T_q, T_k)

    Formula:
        score(q_i, k_j) = v^T tanh(W_q q_i + W_k k_j + b)
    """

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        hidden_dim: int | None = None,
    ):
        super().__init__()

        if hidden_dim is None:
            hidden_dim = head_dim

        self.num_heads = num_heads
        self.head_dim = head_dim
        self.hidden_dim = hidden_dim

        # Head-specific parameters:
        # W_q: (H, D_h, D_a)
        # W_k: (H, D_h, D_a)
        # v:   (H, D_a)
        self.W_q = nn.Parameter(torch.empty(num_heads, head_dim, hidden_dim))
        self.W_k = nn.Parameter(torch.empty(num_heads, head_dim, hidden_dim))
        self.v = nn.Parameter(torch.empty(num_heads, hidden_dim))
        self.bias = nn.Parameter(torch.zeros(num_heads, hidden_dim))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W_q)
        nn.init.xavier_uniform_(self.W_k)
        nn.init.xavier_uniform_(self.v.unsqueeze(-1))

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """
        q: (B, H, T_q, D_h)
        k: (B, H, T_k, D_h)
        """

        # q_proj: (B, H, T_q, D_a)
        q_proj = torch.einsum("bhtd,hda->bhta", q, self.W_q)

        # k_proj: (B, H, T_k, D_a)
        k_proj = torch.einsum("bhsd,hda->bhsa", k, self.W_k)

        # Pairwise combine:
        # q_proj.unsqueeze(3): (B, H, T_q, 1,   D_a)
        # k_proj.unsqueeze(2): (B, H, 1,   T_k, D_a)
        #
        # combined: (B, H, T_q, T_k, D_a)
        combined = torch.tanh(
            q_proj.unsqueeze(3)
            + k_proj.unsqueeze(2)
            + self.bias[None, :, None, None, :]
        )

        # scores: (B, H, T_q, T_k)
        scores = torch.einsum("bhtsa,ha->bhts", combined, self.v)

        return scores

class MultiHeadAttention(nn.Module):
    """
    Generic multi-head self-attention with pluggable score function.

    Input:
        x: (B, T, d_model)

    Output:
        out: (B, T, d_model)
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        score_fn: AttentionScoreFunction,
        dropout: float = 0.1,
    ):
        super().__init__()

        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.score_fn = score_fn

        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        """
        x:
            (B, T, d_model)

        mask:
            optional mask broadcastable to (B, H, T, T)
            common shapes:
                (B, T)
                (B, 1, 1, T)
                (B, 1, T, T)
        """

        B, T, _ = x.shape

        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # scores: (B, H, T, T)
        scores = self.score_fn(q, k)

        if mask is not None:
            if mask.dim() == 2:
                # (B, T) -> (B, 1, 1, T)
                mask = mask[:, None, None, :]

            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context = torch.matmul(attn_weights, v)

        context = context.transpose(1, 2).contiguous()
        context = context.view(B, T, self.d_model)

        out = self.out_proj(context)

        return out
    
class SelfAttentionBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        score_fn: AttentionScoreFunction,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.mha = MultiHeadAttention(d_model, num_heads, score_fn, dropout)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        attn_out = self.mha(x, mask)
        out = x + self.dropout(attn_out)
        out = self.norm(out)
        return out

class SinusoidalPositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding for Transformer inputs.

    Input shape:
        x: [batch_size, seq_len, d_model]

    Output shape:
        x + positional_encoding: [batch_size, seq_len, d_model]
    """

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()

        position = torch.arange(max_len).unsqueeze(1)  # [max_len, 1]

        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )  # [ceil(d_model / 2)]

        pe = torch.zeros(max_len, d_model)

        pe[:, 0::2] = torch.sin(position * div_term)

        # In case d_model is odd, 1::2 has one fewer column than 0::2.
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])

        pe = pe.unsqueeze(0)  # [1, max_len, d_model]

        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len]
    
    
class TransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        score_fn: AttentionScoreFunction,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.self_attn = MultiHeadAttention(d_model, num_heads, score_fn, dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        attn_out = self.self_attn(self.norm1(x), mask)
        x = x + self.dropout1(attn_out)

        ffn_out = self.ffn(self.norm2(x))
        x = x + self.dropout2(ffn_out)

        return x
    
class TransformerClassifier(nn.Module):
    def __init__(
        self,
        score_fn: AttentionScoreFunction,
        vocab_size=21,
        seq_len=128,
        emb_dim=32,
        num_heads=4,
        ff_dim=64,
        num_layers=1,
        num_classes=10,
    ):
        super().__init__()

        self.emb = nn.Embedding(vocab_size, emb_dim)

        self.pos_enc = SinusoidalPositionalEncoding(
            d_model=emb_dim,
            max_len=seq_len + 1,
        )

        self.encoder = nn.ModuleList(
            [
                TransformerEncoderLayer(
            d_model=emb_dim,
            num_heads=num_heads,
            score_fn=score_fn,
            dim_feedforward=ff_dim,
            dropout=0.0,
        )
                for _ in range(num_layers)
            ]
        )

        self.out = nn.Linear(emb_dim, num_classes)

    def forward(self, x):
        if x.dtype != torch.long and x.dtype != torch.int:
            z = x  # Skip embedding if input is already continuous
            assert z.dim() == 3 and z.size(2) == self.emb.embedding_dim, f"Expected input shape (B, T, emb_dim({self.emb.embedding_dim})) when not using embedding layer, got {z.shape}"
        else:
            z = self.emb(x) * math.sqrt(self.emb.embedding_dim)
        z = self.pos_enc(z)

        for layer in self.encoder:
            z = layer(z)

        cls = z[:, -1]
        return self.out(cls)
    
