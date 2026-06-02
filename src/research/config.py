"""YAML experiment configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from common import DEFAULT_VIT_ID, default_data_dir, repo_root


@dataclass
class ExperimentConfig:
    name: str = "bc_frozen_vit"
    method: str = "bc"  # bc | dagger
    seed: int = 42
    eval_seeds: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    device: str = "cuda"

    vit_model: str = DEFAULT_VIT_ID
    embed_dir: str = ""
    out_dir: str = ""

    # training
    epochs: int = 50
    batch_size: int = 256
    lr: float = 3e-4
    weight_decay: float = 0.01
    val_frac: float = 0.15
    hidden_dim: int = 256
    dropout: float = 0.1
    label_smoothing: float = 0.05
    grad_clip: float = 1.0
    patience: int = 10
    class_weights: bool = True
    epochs_per_iter: int = 15

    # dagger
    dagger_iterations: int = 8
    dagger_beta_start: float = 1.0
    dagger_beta_end: float = 0.1
    dagger_rollout_episodes: int = 5
    dagger_initial_expert_episodes: int = 20
    max_steps: int = 10_000

    # evaluation
    eval_episodes_per_seed: int = 20
    eval_baseline: bool = True

    wandb_project: str = "flappy-vit-research"
    wandb_run_name: str = ""
    no_wandb: bool = False

    @classmethod
    def from_yaml(cls, path: Path) -> ExperimentConfig:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Config must be a mapping: {path}")
        return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})

    def resolve_paths(self) -> ExperimentConfig:
        root = repo_root()
        if not self.embed_dir:
            self.embed_dir = str(default_data_dir() / "embed")
        if not self.out_dir:
            self.out_dir = str(root / "experiments" / self.name)
        return self

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}
