"""
Communication protocol between traffic signal agents.
Implements attention-based message passing for inter-agent communication.
Agents broadcast embeddings and receivers weight messages by importance.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class CommunicationProtocol(nn.Module):
    """
    Attention-based communication protocol for multi-agent coordination.
    
    Each agent broadcasts its embedding to neighbors. Receivers use
    learned attention to weight the importance of incoming messages,
    producing communication-enhanced state representations.
    
    Architecture:
        1. Key/Query/Value projections from agent embeddings
        2. Scaled dot-product attention over graph neighbors
        3. Message aggregation with learned weighting
        4. Fusion of original embedding with received messages
    """

    def __init__(
        self,
        embedding_dim: int = 64,
        hidden_dim: int = 64,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        """
        Initialize communication protocol.
        
        Args:
            embedding_dim: Dimension of agent embeddings.
            hidden_dim: Dimension of communication messages.
            num_heads: Number of attention heads for communication.
            dropout: Dropout rate.
        """
        super().__init__()
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        assert hidden_dim % num_heads == 0, \
            "hidden_dim must be divisible by num_heads"

        # Query, Key, Value projections for multi-head attention
        self.W_query = nn.Linear(embedding_dim, hidden_dim)
        self.W_key = nn.Linear(embedding_dim, hidden_dim)
        self.W_value = nn.Linear(embedding_dim, hidden_dim)

        # Output projection
        self.W_out = nn.Linear(hidden_dim, embedding_dim)

        # Fusion layer: combine original embedding with received messages
        self.fusion = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, embedding_dim),
        )

        self.layer_norm = nn.LayerNorm(embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        embeddings: torch.Tensor,
        adj: torch.Tensor,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Perform one round of communication between agents.
        
        Args:
            embeddings: Agent embeddings, shape (N, embedding_dim).
            adj: Adjacency matrix, shape (N, N).
            return_attention: Return communication attention weights.
        
        Returns:
            enhanced: Communication-enhanced embeddings (N, embedding_dim).
            comm_attention: Attention weights (N, N) if requested.
        """
        N = embeddings.size(0)

        # Multi-head attention computation
        Q = self.W_query(embeddings).view(N, self.num_heads, self.head_dim)
        K = self.W_key(embeddings).view(N, self.num_heads, self.head_dim)
        V = self.W_value(embeddings).view(N, self.num_heads, self.head_dim)

        # Transpose for batch attention: (H, N, D)
        Q = Q.permute(1, 0, 2)
        K = K.permute(1, 0, 2)
        V = V.permute(1, 0, 2)

        # Scaled dot-product attention
        scale = self.head_dim ** 0.5
        attn_scores = torch.bmm(Q, K.transpose(-2, -1)) / scale  # (H, N, N)

        # Mask: only communicate with neighbors
        adj_self = adj + torch.eye(N, device=adj.device)
        mask = (adj_self == 0).unsqueeze(0)  # (1, N, N)
        attn_scores = attn_scores.masked_fill(mask, float("-inf"))

        # Softmax attention
        comm_attention = F.softmax(attn_scores, dim=-1)  # (H, N, N)
        comm_attention = self.dropout(comm_attention)

        # Weighted message aggregation
        messages = torch.bmm(comm_attention, V)  # (H, N, D)
        messages = messages.permute(1, 0, 2).contiguous().view(N, -1)  # (N, H*D)
        messages = self.W_out(messages)  # (N, embedding_dim)

        # Fuse original embeddings with received messages
        combined = torch.cat([embeddings, messages], dim=-1)
        enhanced = self.fusion(combined)

        # Residual connection + layer norm
        enhanced = self.layer_norm(enhanced + embeddings)

        avg_attention = None
        if return_attention:
            avg_attention = comm_attention.mean(dim=0)  # (N, N)

        return enhanced, avg_attention
