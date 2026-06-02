"""Episode-level datasets and splits (avoids train/val frame leakage)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class EpisodeRecord:
    episode_id: str
    embeddings: np.ndarray
    actions: np.ndarray


def load_embed_episodes(embed_dir: Path) -> list[EpisodeRecord]:
    files = sorted(embed_dir.glob("ep_*.npz"))
    if not files:
        raise FileNotFoundError(f"No ep_*.npz under {embed_dir}")
    episodes: list[EpisodeRecord] = []
    for f in files:
        z = np.load(f)
        episodes.append(
            EpisodeRecord(
                episode_id=f.stem,
                embeddings=z["embeddings"].astype(np.float32),
                actions=z["actions"].astype(np.int64),
            )
        )
    return episodes


def episode_train_val_split(
    n_episodes: int,
    val_frac: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_episodes)
    n_val = max(1, int(n_episodes * val_frac))
    val_idx = sorted(perm[:n_val].tolist())
    train_idx = sorted(perm[n_val:].tolist())
    if not train_idx:
        raise ValueError("val_frac too large: no training episodes left")
    return train_idx, val_idx


def stack_episodes(episodes: list[EpisodeRecord], indices: list[int]) -> tuple[np.ndarray, np.ndarray]:
    emb = np.concatenate([episodes[i].embeddings for i in indices], axis=0)
    act = np.concatenate([episodes[i].actions for i in indices], axis=0)
    return emb, act


class EmbeddingArrayDataset(Dataset):
    def __init__(self, embeddings: np.ndarray, actions: np.ndarray):
        self.embeddings = embeddings
        self.actions = actions

    def __len__(self) -> int:
        return self.embeddings.shape[0]

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.embeddings[i]),
            torch.tensor(self.actions[i], dtype=torch.long),
        )


class AggregatedEmbeddingDataset(Dataset):
    """Growable dataset for DAgger aggregation."""

    def __init__(self) -> None:
        self._embeddings: list[np.ndarray] = []
        self._actions: list[np.ndarray] = []

    def extend(self, embeddings: np.ndarray, actions: np.ndarray) -> None:
        if len(embeddings) == 0:
            return
        self._embeddings.append(embeddings.astype(np.float32))
        self._actions.append(actions.astype(np.int64))

    def __len__(self) -> int:
        if not self._embeddings:
            return 0
        return int(np.concatenate(self._actions).shape[0])

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        if not self._embeddings:
            return np.zeros((0, 1), dtype=np.float32), np.zeros((0,), dtype=np.int64)
        return np.concatenate(self._embeddings, axis=0), np.concatenate(self._actions, axis=0)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        x, y = self.arrays()
        return torch.from_numpy(x[i]), torch.tensor(y[i], dtype=torch.long)
