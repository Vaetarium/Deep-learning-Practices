import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from abc import ABC, abstractmethod
from typing import List

from torch_geometric.utils import to_dense_batch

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


class NormalizedDotProductScore(AttentionScoreFunction):
    def __init__(self, init_temperature: float = 10.0, eps: float = 1e-8):
        super().__init__()
        self.log_temperature = nn.Parameter(torch.log(torch.tensor(init_temperature)))
        self.eps = eps

    def forward(self, q, k):
        q = F.normalize(q, p=2, dim=-1, eps=self.eps)
        k = F.normalize(k, p=2, dim=-1, eps=self.eps)
        return self.log_temperature.exp() * torch.matmul(q, k.transpose(-2, -1))
    

class NegativeSquaredDistanceScore(AttentionScoreFunction):
    """
    Distance-based attention score.

    score(q_i, k_j) = - ||q_i - k_j||^2

    Input:
        q: (B, H, T_q, D_h)
        k: (B, H, T_k, D_h)

    Output:
        scores: (B, H, T_q, T_k)
    """

    def __init__(self, temperature: float = 1.0):
        super().__init__()
        self.temperature = temperature

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        # q_norm: (B, H, T_q, 1)
        q_norm = (q ** 2).sum(dim=-1, keepdim=True)

        # k_norm: (B, H, 1, T_k)
        k_norm = (k ** 2).sum(dim=-1).unsqueeze(-2)

        # qk: (B, H, T_q, T_k)
        qk = torch.matmul(q, k.transpose(-2, -1))

        # ||q - k||^2 = ||q||^2 + ||k||^2 - 2 q^T k
        dist_sq = q_norm + k_norm - 2.0 * qk

        # Negative distance: smaller distance -> larger score
        scores = -dist_sq / self.temperature

        return scores
    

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
        self_attention: bool = True,
    ):
        super().__init__()

        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.score_fn = score_fn
        self.self_attention = self_attention
        if self_attention:
            self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        else:
            self.q_proj = nn.Linear(d_model, d_model)
            self.kv_proj = nn.Linear(d_model, 2 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, y: torch.Tensor | None = None, mask: torch.Tensor | None = None, return_attn_weights: bool = False):
        """
        x:
            (B, T, d_model)

        y:
            (B, T, d_model)

        mask:
            optional mask broadcastable to (B, H, T, T)
            common shapes:
                (B, T)
                (B, 1, 1, T)
                (B, 1, T, T)
        """

        B, T_q, _ = x.shape

        if self.self_attention:
            qkv = self.qkv_proj(x)
            q, k, v = qkv.chunk(3, dim=-1)
            T_kv = T_q
        else:
            assert y is not None, "y must be provided for cross-attention"

            B_y, T_kv, _ = y.shape
            assert B_y == B, "x and y must have the same batch size"

            q = self.q_proj(x)
            kv = self.kv_proj(y)
            k, v = kv.chunk(2, dim=-1)

        q = q.view(B, T_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T_kv, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T_kv, self.num_heads, self.head_dim).transpose(1, 2)

        # scores: [B, H, T_q, T_kv]
        scores = self.score_fn(q, k)

        if mask is not None:
            if mask.dim() == 2:
                # mask: [B, T_kv] -> [B, 1, 1, T_kv]
                mask = mask[:, None, None, :]

            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context = torch.matmul(attn_weights, v)
        # [B, H, T_q, head_dim]

        context = context.transpose(1, 2).contiguous()
        context = context.view(B, T_q, self.d_model)

        out = self.out_proj(context)
        if return_attn_weights:
            return out, attn_weights
        return out
    
class MultiheadAttentionBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        score_fn: AttentionScoreFunction,
        dropout: float = 0.1,
        self_attention: bool = True,
    ):
        super().__init__()

        self.mha = MultiHeadAttention(d_model, num_heads, score_fn, dropout, self_attention)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.self_attention = self_attention

    def forward(self, x: torch.Tensor, y: torch.Tensor | None = None, mask: torch.Tensor | None = None, return_attn_weights: bool = False):
        if self.self_attention:
            attn_out = self.mha(x, mask, return_attn_weights=return_attn_weights)
        else:
            attn_out = self.mha(x, y, mask, return_attn_weights=return_attn_weights)
        if return_attn_weights:
            attn_out, attn_weights = attn_out
        out = x + self.dropout(attn_out)
        out = self.norm(out)
        if return_attn_weights:
            return out, attn_weights
        return out

class InducedSelfAttentionBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        score_fn: AttentionScoreFunction,
        num_inducing_points: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.inducing_points = nn.Parameter(torch.randn(num_inducing_points, d_model))

        self.mha1 = MultiHeadAttention(d_model, num_heads, score_fn, dropout)
        self.mha2 = MultiHeadAttention(d_model, num_heads, score_fn, dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        B = x.size(0)

        # Inducing points attend to input
        inducing_points_expanded = self.inducing_points.unsqueeze(0).expand(B, -1, -1)
        attn_out1 = self.mha1(inducing_points_expanded, mask)
        out1 = inducing_points_expanded + self.dropout1(attn_out1)
        out1 = self.norm1(out1)

        # Input attends to inducing points
        attn_out2 = self.mha2(x, mask)
        out2 = x + self.dropout2(attn_out2)
        out2 = self.norm2(out2)

        return out2
    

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
    
class LearnedPositionalEncoding(nn.Module):
    """
    Learned positional encoding for Transformer inputs.

    Input shape:
        x: [batch_size, seq_len, d_model]

    Output shape:
        x + positional_encoding: [batch_size, seq_len, d_model]
    """

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        self.pe = nn.Parameter(torch.randn(1, max_len, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len]

pos_enc_types = {"Sinusoidal": SinusoidalPositionalEncoding, "Learned": LearnedPositionalEncoding}

class TransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        score_fn: AttentionScoreFunction,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        induced_attention: bool = False,
        num_inducing_points: int = 16,
    ):
        super().__init__()

        if induced_attention:
            self.self_attn = InducedSelfAttentionBlock(
                d_model=d_model,
                num_heads=num_heads,
                score_fn=score_fn,
                num_inducing_points=num_inducing_points,
                dropout=dropout
            )
        else:
            self.self_attn = MultiheadAttentionBlock(d_model, num_heads, score_fn, dropout)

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

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, return_attn_weights=False):
        if return_attn_weights:
            attn_out, attn_weights = self.self_attn(self.norm1(x), mask, return_attn_weights=True)
        else:
            attn_out = self.self_attn(self.norm1(x), mask)
        x = x + self.dropout1(attn_out)

        ffn_out = self.ffn(self.norm2(x))
        x = x + self.dropout2(ffn_out)

        if return_attn_weights:
            return x, attn_weights
        return x

class SetTransformerClassifier(nn.Module):
    def __init__(
        self,
        score_fn: AttentionScoreFunction = ScaledDotProductScore(head_dim=32),
        emb_dim=64,
        num_heads=4,
        ff_dim=64,
        num_layers_induced=1,
        num_layers=1,
        num_seed_vectors=1,
        num_inducing_points: List[int] = [16],
        num_classes=10,
        dropout=0,
    ):
        super().__init__()
        assert num_layers_induced == len(num_inducing_points), f"num_layer_induced{num_layers_induced} : num_inducing_points{num_inducing_points}"
        self.set_vec = nn.Parameter(torch.randn(num_seed_vectors, emb_dim))

        self.input_proj = nn.Sequential(
            nn.Linear(3, emb_dim),
            nn.ReLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.encoder = nn.ModuleList(
            [
                TransformerEncoderLayer(
            d_model=emb_dim,
            num_heads=num_heads,
            score_fn=score_fn, # TODO: should seperate learnable parameters of score_fn (
            dim_feedforward=ff_dim,
            dropout=dropout,
            induced_attention=True,
            num_inducing_points=num_inducing_point,
            ) for num_inducing_point in num_inducing_points] 
            + 
            [
                TransformerEncoderLayer(
            d_model=emb_dim,
            num_heads=num_heads,
            score_fn=score_fn, # TODO: should seperate learnable parameters of score_fn (if exists) for different layers
            dim_feedforward=ff_dim,
            dropout=dropout,
        )
                for _ in range(num_layers) # Normal layer
            ]
        )

        self.decoder = MultiheadAttentionBlock(d_model=emb_dim, num_heads=num_heads, score_fn=score_fn, dropout=dropout, self_attention=False)

        self.out = nn.Linear(emb_dim, num_classes)

    def forward(self, x, return_attn_weights=False):
        mask = None
        if hasattr(x, "pos") and hasattr(x, "batch"):
            pos = x.pos
            batch = x.batch # We need max(batch) + 1 predictions, compare what we get in Deepsets
            z, mask = to_dense_batch(pos, batch)
        else:
            assert x.dim() == 3, f"Check input shape {x.shape}, expected [B,N,F]"
            z = x
        z = self.input_proj(z)

        attn_weights = []
        for layer in self.encoder:
            if return_attn_weights:
                z, attn_weight = layer(z, return_attn_weights=True, mask=mask)
                attn_weights.append(attn_weight)
            else:
                z = layer(z)
        z = self.decoder(self.set_vec.unsqueeze(0).expand(z.size(0), -1, -1), z)
        cls = z[:, -1]
        if return_attn_weights:
            return self.out(cls), attn_weights
        return self.out(cls)
    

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
        use_positional_encoding=True,
        pe_type:str = 'Sinusoidal'
    ):
        super().__init__()

        self.emb = nn.Embedding(vocab_size, emb_dim)
        if use_positional_encoding:
            self.pos_enc = pos_enc_types[pe_type](
                d_model=emb_dim,
                max_len=seq_len + 1,
            )
        else:
            self.pos_enc = nn.Identity()

        self.encoder = nn.ModuleList(
            [
                TransformerEncoderLayer(
            d_model=emb_dim,
            num_heads=num_heads,
            score_fn=score_fn, # TODO: should seperate learnable parameters of score_fn (if exists) for different layers
            dim_feedforward=ff_dim,
            dropout=0.0,
        )
                for _ in range(num_layers)
            ]
        )

        self.out = nn.Linear(emb_dim, num_classes)

    def forward(self, x, return_attn_weights=False):
        if x.dtype != torch.long and x.dtype != torch.int:
            z = x  # Skip embedding if input is already continuous
            assert z.dim() == 3 and z.size(2) == self.emb.embedding_dim, f"Expected input shape (B, T, emb_dim({self.emb.embedding_dim})) when not using embedding layer, got {z.shape}"
        else:
            z = self.emb(x) * math.sqrt(self.emb.embedding_dim)
        z = self.pos_enc(z)

        attn_weights = []
        for layer in self.encoder:
            if return_attn_weights:
                z, attn_weight = layer(z, return_attn_weights=True)
                attn_weights.append(attn_weight)
            else:
                z = layer(z)

        cls = z[:, -1]
        if return_attn_weights:
            return self.out(cls), attn_weights
        return self.out(cls)
    
class SlotTransformerClassifier(nn.Module):
    def __init__(
        self,
        score_fn,
        num_keys: int,
        num_values: int,
        seq_len: int,
        emb_dim: int = 128,
        num_heads: int = 4,
        ff_dim: int = 512,
        num_layers: int = 2,
    ):
        super().__init__()

        self.key_emb = nn.Embedding(num_keys, emb_dim)
        self.value_emb = nn.Embedding(num_values + 1, emb_dim)  # + NULL
        self.type_emb = nn.Embedding(2, emb_dim)                # memory/query

        self.pos_enc = SinusoidalPositionalEncoding(
            d_model=emb_dim,
            max_len=seq_len + 1,
        )

        self.encoder = nn.ModuleList([
            TransformerEncoderLayer(
                d_model=emb_dim,
                num_heads=num_heads,
                score_fn=score_fn,
                dim_feedforward=ff_dim,
                dropout=0.0,
            )
            for _ in range(num_layers)
        ])

        self.out = nn.Linear(emb_dim, num_values)

    def forward(self, key_ids, value_ids, type_ids, return_attn_weights=False):
        z = (
            self.key_emb(key_ids)
            + self.value_emb(value_ids)
            + self.type_emb(type_ids)
        )

        z = z * math.sqrt(z.size(-1))
        z = self.pos_enc(z)

        attn_weights = []
        for layer in self.encoder:
            if return_attn_weights:
                z, attn_weight = layer(z, return_attn_weights=True)
                attn_weights.append(attn_weight)
            else:
                z = layer(z)

        # Final slot is query slot
        query_repr = z[:, -1]
        if return_attn_weights:
            return self.out(query_repr), attn_weights # Note: attn_weights is a list of attention weights from each layer, each of shape (B, H, T, T)
        return self.out(query_repr)