"""
Custom message passing layer for graph neural networks.
Provides flexible aggregation strategies beyond standard GAT.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class MessagePassingLayer(nn.Module):
    """
    General message passing layer for graph-structured data.
    
    Implements the standard message-passing paradigm:
    1. Message: h_j -> m_{j->i} via learned transformation
    2. Aggregate: m_i = AGG({m_{j->i} : j ∈ N(i)})
    3. Update: h_i' = UPDATE(h_i, m_i)
    
    Supports multiple aggregation strategies.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        aggregation: str = "attention",
        dropout: float = 0.1,
        use_residual: bool = True,
    ):
        """
        Initialize message passing layer.
        
        Args:
            in_features: Input feature dimension.
            out_features: Output feature dimension.
            aggregation: "mean", "sum", "max", or "attention".
            dropout: Dropout rate.
            use_residual: Enable residual connection.
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.aggregation = aggregation
        self.use_residual = use_residual

        # Message function: transforms neighbor features
        self.msg_fn = nn.Sequential(
            nn.Linear(in_features, out_features),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Update function: combines self with aggregated messages
        self.update_fn = nn.Sequential(
            nn.Linear(in_features + out_features, out_features),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Attention parameters (used when aggregation="attention")
        if aggregation == "attention":
            self.attn_fc = nn.Linear(2 * out_features, 1)

        # Residual projection
        if use_residual and in_features != out_features:
            self.residual_proj = nn.Linear(in_features, out_features, bias=False)
        else:
            self.residual_proj = None

        self.layer_norm = nn.LayerNorm(out_features)

    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Node features, shape (N, in_features).
            adj: Adjacency matrix, shape (N, N).
        
        Returns:
            Updated node features, shape (N, out_features).
        """
        N = x.size(0)
        residual = x

        # Compute messages from all nodes
        messages = self.msg_fn(x)  # (N, out_features)

        if self.aggregation == "mean":
            agg = self._mean_aggregate(messages, adj)
        elif self.aggregation == "sum":
            agg = self._sum_aggregate(messages, adj)
        elif self.aggregation == "max":
            agg = self._max_aggregate(messages, adj)
        elif self.aggregation == "attention":
            agg = self._attention_aggregate(messages, adj)
        else:
            raise ValueError(f"Unknown aggregation: {self.aggregation}")

        # Update: combine self features with aggregated messages
        h_out = self.update_fn(torch.cat([x, agg], dim=-1))

        # Residual connection
        if self.use_residual:
            if self.residual_proj is not None:
                residual = self.residual_proj(residual)
            h_out = h_out + residual

        h_out = self.layer_norm(h_out)
        return h_out

    def _mean_aggregate(
        self, messages: torch.Tensor, adj: torch.Tensor
    ) -> torch.Tensor:
        """Mean aggregation over neighbors."""
        adj_self = adj + torch.eye(adj.size(0), device=adj.device)
        degree = adj_self.sum(dim=1, keepdim=True).clamp(min=1)
        return torch.mm(adj_self, messages) / degree

    def _sum_aggregate(
        self, messages: torch.Tensor, adj: torch.Tensor
    ) -> torch.Tensor:
        """Sum aggregation over neighbors."""
        adj_self = adj + torch.eye(adj.size(0), device=adj.device)
        return torch.mm(adj_self, messages)

    def _max_aggregate(
        self, messages: torch.Tensor, adj: torch.Tensor
    ) -> torch.Tensor:
        """Max aggregation over neighbors."""
        N = messages.size(0)
        adj_self = adj + torch.eye(N, device=adj.device)
        # Expand for broadcasting
        msgs_expanded = messages.unsqueeze(0).expand(N, -1, -1)  # (N, N, F)
        mask = (adj_self == 0).unsqueeze(-1)  # (N, N, 1)
        msgs_masked = msgs_expanded.masked_fill(mask, float("-inf"))
        agg, _ = msgs_masked.max(dim=1)  # (N, F)
        # Replace -inf with 0 for isolated nodes
        agg = agg.masked_fill(agg == float("-inf"), 0.0)
        return agg

    def _attention_aggregate(
        self, messages: torch.Tensor, adj: torch.Tensor
    ) -> torch.Tensor:
        """Attention-weighted aggregation over neighbors."""
        N = messages.size(0)
        adj_self = adj + torch.eye(N, device=adj.device)

        # Compute pairwise attention scores
        msg_i = messages.unsqueeze(1).expand(-1, N, -1)  # (N, N, F)
        msg_j = messages.unsqueeze(0).expand(N, -1, -1)  # (N, N, F)
        attn_input = torch.cat([msg_i, msg_j], dim=-1)   # (N, N, 2F)
        attn_scores = self.attn_fc(attn_input).squeeze(-1)  # (N, N)
        attn_scores = F.leaky_relu(attn_scores, 0.2)

        # Mask non-neighbors
        mask = (adj_self == 0)
        attn_scores = attn_scores.masked_fill(mask, float("-inf"))

        # Softmax
        attn_weights = F.softmax(attn_scores, dim=-1)  # (N, N)

        # Weighted sum
        agg = torch.mm(attn_weights, messages)  # (N, F)
        return agg
