"""
Graph Attention Network (GAT) module for inter-intersection communication.

Pure PyTorch implementation (no PyTorch Geometric dependency).
Each intersection's observation is refined by attending to its neighbors'
observations through multi-head attention.

Reference: Veličković et al., "Graph Attention Networks", ICLR 2018.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class GraphAttentionLayer(nn.Module):
    """
    Single Graph Attention layer.
    
    Computes attention-weighted aggregation of neighbor features.
    Supports multi-head attention with concatenation or averaging.
    
    Args:
        in_features: Input feature dimension.
        out_features: Output feature dimension (per head).
        num_heads: Number of attention heads.
        dropout: Dropout rate for attention coefficients.
        concat: If True, concatenate head outputs; else average.
        use_residual: Add residual connection if dimensions match.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_heads: int = 4,
        dropout: float = 0.1,
        concat: bool = True,
        use_residual: bool = True,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_heads = num_heads
        self.concat = concat
        self.use_residual = use_residual

        # Per-head linear transformations
        self.W = nn.Parameter(
            torch.empty(num_heads, in_features, out_features)
        )
        # Attention mechanism parameters: a = [a_left || a_right]
        self.a_left = nn.Parameter(torch.empty(num_heads, out_features, 1))
        self.a_right = nn.Parameter(torch.empty(num_heads, out_features, 1))

        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(0.2)

        # Residual projection if dimensions don't match
        if use_residual:
            total_out = out_features * num_heads if concat else out_features
            if in_features != total_out:
                self.residual_proj = nn.Linear(in_features, total_out, bias=False)
            else:
                self.residual_proj = None

        self._init_parameters()

    def _init_parameters(self):
        """Xavier uniform initialization for all parameters."""
        nn.init.xavier_uniform_(self.W)
        nn.init.xavier_uniform_(self.a_left)
        nn.init.xavier_uniform_(self.a_right)

    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass of Graph Attention layer.
        
        Args:
            x: Node feature matrix, shape (N, in_features).
            adj: Adjacency matrix, shape (N, N). 1 = connected.
            return_attention: If True, return attention coefficients.
        
        Returns:
            h_out: Updated node features, shape (N, out_dim).
            attention: Attention weights (N, N, num_heads) if requested.
        """
        N = x.size(0)
        residual = x

        # Linear transformation for each head
        # x: (N, in_features) -> (num_heads, N, out_features)
        h = torch.einsum("ni,hio->hno", x, self.W)  # (H, N, F')

        # Compute attention scores
        # Left: (H, N, 1), Right: (H, N, 1)
        attn_left = torch.matmul(h, self.a_left)    # (H, N, 1)
        attn_right = torch.matmul(h, self.a_right)  # (H, N, 1)

        # Broadcast and sum: (H, N, N) = (H, N, 1) + (H, 1, N)
        attn_scores = attn_left + attn_right.transpose(-2, -1)
        attn_scores = self.leaky_relu(attn_scores)  # (H, N, N)

        # Mask: only attend to neighbors (and self)
        # Add self-connections to adjacency
        adj_self = adj + torch.eye(N, device=adj.device)
        mask = (adj_self == 0).unsqueeze(0)  # (1, N, N)
        attn_scores = attn_scores.masked_fill(mask, float("-inf"))

        # Softmax over neighbors
        attn_weights = F.softmax(attn_scores, dim=-1)  # (H, N, N)
        attn_weights = self.dropout(attn_weights)

        # Weighted aggregation
        # (H, N, N) @ (H, N, F') -> (H, N, F')
        h_out = torch.bmm(attn_weights, h)  # (H, N, F')

        if self.concat:
            # Concatenate all heads: (N, H*F')
            h_out = h_out.permute(1, 0, 2).contiguous().view(N, -1)
        else:
            # Average across heads: (N, F')
            h_out = h_out.mean(dim=0)

        # Residual connection
        if self.use_residual:
            if self.residual_proj is not None:
                residual = self.residual_proj(residual)
            h_out = h_out + residual

        if return_attention:
            return h_out, attn_weights.permute(1, 2, 0)  # (N, N, H)
        return h_out, None


class GATModel(nn.Module):
    """
    Multi-layer Graph Attention Network for traffic signal coordination.
    
    Processes raw intersection observations through multiple GAT layers
    to produce refined embeddings that incorporate neighbor information
    via learned attention-based message passing.
    
    Architecture:
        Input (obs_dim) -> Linear -> GAT Layer 1 -> ELU -> GAT Layer 2 -> Output (embedding_dim)
    """

    def __init__(
        self,
        obs_dim: int = 20,
        hidden_dim: int = 64,
        embedding_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        use_residual: bool = True,
    ):
        """
        Initialize the GAT model.
        
        Args:
            obs_dim: Dimension of raw observation per agent.
            hidden_dim: Hidden dimension in GAT layers.
            embedding_dim: Output embedding dimension.
            num_heads: Number of attention heads per layer.
            num_layers: Number of GAT layers.
            dropout: Dropout rate.
            use_residual: Use residual connections.
        """
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers

        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
        )

        # Stack of GAT layers
        self.gat_layers = nn.ModuleList()
        for i in range(num_layers):
            in_dim = hidden_dim if i == 0 else hidden_dim * num_heads
            # Last layer: don't concatenate, average instead
            concat = (i < num_layers - 1)
            out_dim = hidden_dim if concat else embedding_dim

            self.gat_layers.append(
                GraphAttentionLayer(
                    in_features=in_dim,
                    out_features=out_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    concat=concat,
                    use_residual=use_residual,
                )
            )

        # Layer normalization for stable training
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim * num_heads if i < num_layers - 1 else embedding_dim)
            for i in range(num_layers)
        ])

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        observations: torch.Tensor,
        adj: torch.Tensor,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[list]]:
        """
        Process observations through the GAT.
        
        Args:
            observations: Raw observations, shape (N, obs_dim).
            adj: Adjacency matrix, shape (N, N).
            return_attention: Return attention weights from all layers.
        
        Returns:
            embeddings: Refined embeddings, shape (N, embedding_dim).
            attention_weights: List of attention weight tensors (if requested).
        """
        # Project raw observations to hidden dimension
        h = self.input_proj(observations)  # (N, hidden_dim)

        all_attention = []

        # Process through GAT layers
        for i, (gat_layer, layer_norm) in enumerate(
            zip(self.gat_layers, self.layer_norms)
        ):
            h, attn = gat_layer(h, adj, return_attention=return_attention)
            h = layer_norm(h)
            if i < self.num_layers - 1:
                h = F.elu(h)
                h = self.dropout(h)

            if return_attention and attn is not None:
                all_attention.append(attn)

        if return_attention:
            return h, all_attention
        return h, None
