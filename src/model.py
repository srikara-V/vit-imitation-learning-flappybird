"""Action head on top of ViT [CLS] embeddings (binary flap vs no-flap)."""

from __future__ import annotations

import torch
import torch.nn as nn


class ActionHead(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: int | None = None, dropout: float = 0.1):
        super().__init__()
        h = hidden_dim or max(embed_dim // 2, 64)
        self.net = nn.Sequential(
            nn.Linear(embed_dim, h),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h, h // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h // 2, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def cls_embedding(last_hidden_state: torch.Tensor) -> torch.Tensor:
    """ViT [CLS] token at index 0."""
    return last_hidden_state[:, 0, :]
