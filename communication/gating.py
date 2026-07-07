"""
Gating mechanism for selective inter-agent communication.
Learns when communication is beneficial and suppresses unnecessary messages
to reduce computational overhead during low-traffic periods.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class CommunicationGate(nn.Module):
    """
    Learned gating mechanism for selective communication.
    
    Each agent decides whether to broadcast its state to neighbors
    based on the urgency of its local traffic conditions.
    
    The gate produces a scalar in [0, 1] per agent:
    - 1.0 = full communication (high urgency)
    - 0.0 = no communication (low urgency)
    
    This reduces unnecessary message passing during stable traffic.
    """

    def __init__(
        self,
        embedding_dim: int = 64,
        hidden_dim: int = 32,
        threshold: float = 0.5,
        hard_gate: bool = False,
    ):
        """
        Initialize the communication gate.
        
        Args:
            embedding_dim: Dimension of agent embeddings.
            hidden_dim: Hidden layer size for gate network.
            threshold: Threshold for hard gating decision.
            hard_gate: If True, use binary (hard) gating during inference.
        """
        super().__init__()
        self.threshold = threshold
        self.hard_gate = hard_gate

        # Gate network: embedding -> communication urgency score
        self.gate_net = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        embeddings: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute communication gate values for each agent.
        
        Args:
            embeddings: Agent embeddings, shape (N, embedding_dim).
        
        Returns:
            gated_embeddings: Embeddings scaled by gate values (N, embedding_dim).
            gate_values: Per-agent gate values (N, 1).
        """
        gate_values = self.gate_net(embeddings)  # (N, 1)

        if self.hard_gate and not self.training:
            # Hard gating during inference
            gate_values = (gate_values > self.threshold).float()

        # Scale embeddings by gate values
        gated_embeddings = embeddings * gate_values  # (N, embedding_dim)

        return gated_embeddings, gate_values


class GatedCommunication(nn.Module):
    """
    Complete gated communication module.
    Combines gating with the communication protocol.
    
    This module:
    1. Computes gate values to decide communication urgency
    2. Gates outgoing messages
    3. Passes through communication protocol
    4. Returns enhanced embeddings
    
    Supports "communication OFF" mode for baseline comparison.
    """

    def __init__(
        self,
        embedding_dim: int = 64,
        comm_hidden_dim: int = 64,
        gate_hidden_dim: int = 32,
        num_heads: int = 4,
        threshold: float = 0.5,
        use_gating: bool = True,
        dropout: float = 0.1,
    ):
        """
        Initialize gated communication module.
        
        Args:
            embedding_dim: Agent embedding dimension.
            comm_hidden_dim: Communication protocol hidden dimension.
            gate_hidden_dim: Gate network hidden dimension.
            num_heads: Number of attention heads.
            threshold: Gating threshold.
            use_gating: Enable gating mechanism.
            dropout: Dropout rate.
        """
        super().__init__()
        self.use_gating = use_gating
        self.enabled = True  # Toggle for communication ON/OFF

        # Import here to avoid circular imports
        from communication.comm_protocol import CommunicationProtocol

        self.comm = CommunicationProtocol(
            embedding_dim=embedding_dim,
            hidden_dim=comm_hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
        )

        if use_gating:
            self.gate = CommunicationGate(
                embedding_dim=embedding_dim,
                hidden_dim=gate_hidden_dim,
                threshold=threshold,
            )

    def forward(
        self,
        embeddings: torch.Tensor,
        adj: torch.Tensor,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Forward pass through gated communication.
        
        Args:
            embeddings: Agent embeddings (N, embedding_dim).
            adj: Adjacency matrix (N, N).
            return_attention: Return attention weights.
        
        Returns:
            enhanced: Enhanced embeddings (N, embedding_dim).
            comm_attention: Communication attention weights.
            gate_values: Per-agent gate values (N, 1).
        """
        gate_values = None

        if not self.enabled:
            # Communication disabled - return original embeddings
            return embeddings, None, None

        if self.use_gating:
            # Apply gating to decide which agents communicate
            gated_embeddings, gate_values = self.gate(embeddings)
            enhanced, comm_attention = self.comm(
                gated_embeddings, adj, return_attention
            )
            # Blend: gated agents get enhanced, ungated keep original
            enhanced = gate_values * enhanced + (1 - gate_values) * embeddings
        else:
            enhanced, comm_attention = self.comm(
                embeddings, adj, return_attention
            )

        return enhanced, comm_attention, gate_values

    def set_communication(self, enabled: bool) -> None:
        """Toggle communication on/off for comparison experiments."""
        self.enabled = enabled
