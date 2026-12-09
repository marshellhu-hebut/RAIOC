"""Compact learned relation encoder for a frozen predictor representation."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class RelationEncoder(nn.Module):
    """Select source-learned neighbors and pool gated relation messages.

    The temporal embedding supplied by a frozen predictor has shape
    [batch, patches, channels, hidden]. This module performs inference only.
    """

    def __init__(
        self,
        n_patches: int,
        n_channels: int,
        hidden_size: int,
        n_neighbors: int = 5,
        output_size: int = 512,
    ) -> None:
        super().__init__()
        if min(n_patches, n_channels, hidden_size, n_neighbors, output_size) < 1:
            raise ValueError("all dimensions must be positive")
        self.n_patches = n_patches
        self.n_channels = n_channels
        self.hidden_size = hidden_size
        self.n_neighbors = min(n_neighbors, max(1, n_channels - 1))
        self.mapping = nn.Linear(hidden_size, hidden_size, bias=True)
        self.metric = nn.Parameter(torch.eye(hidden_size))
        self.temporal = nn.Sequential(
            nn.Linear(n_patches * hidden_size, 32),
            nn.GELU(),
            nn.Linear(32, 32),
        )
        self.edge = nn.Sequential(
            nn.Linear(65, 64),
            nn.GELU(),
            nn.Linear(64, 33),
        )
        self.projection = nn.Linear(32, output_size)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        expected = (self.n_patches, self.n_channels, self.hidden_size)
        if h.ndim != 4 or tuple(h.shape[1:]) != expected:
            raise ValueError(f"expected embeddings [batch, {expected}]")
        q = F.linear(self.mapping(h), self.metric)
        scores = torch.einsum("bpid,bpjd->bij", q, q) / self.n_patches
        off_diagonal = scores.clone()
        off_diagonal.diagonal(dim1=-2, dim2=-1).fill_(-torch.inf)
        neighbors = torch.argsort(
            off_diagonal, dim=-1, descending=True, stable=True
        )[..., : self.n_neighbors]
        own = torch.arange(self.n_channels, device=h.device)
        own = own.view(1, -1, 1).expand(len(h), -1, -1)
        indices = torch.cat([own, neighbors], dim=-1)

        batch = torch.arange(len(h), device=h.device)[:, None, None]
        temporal = self.temporal(
            h.permute(0, 2, 1, 3).reshape(
                len(h), self.n_channels, self.n_patches * self.hidden_size
            )
        )
        sender = temporal[batch, indices]
        receiver = temporal[:, :, None, :].expand_as(sender)
        edge_score = scores.gather(2, indices)[..., None]
        message = self.edge(torch.cat([receiver, sender, edge_score], dim=-1))
        gate = torch.tanh(3.0 * message[..., 32:33])
        value = F.normalize(message[..., :32], dim=-1)

        weights = torch.ones(indices.shape[-1], device=h.device)
        weights[0] = 0.3
        pooled = (value * gate * weights[None, None, :, None]).sum(2)
        pooled = pooled / (indices.shape[-1] + 0.3)
        return self.projection(pooled).mean(1), indices
