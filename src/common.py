"""Shared paths and environment helpers for the Flappy ViT pipeline."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch

DEFAULT_VIT_ID = "WinKawaks/vit-small-patch16-224"


def src_dir() -> Path:
    """Directory containing pipeline scripts (``src``)."""
    return Path(__file__).resolve().parent


def repo_root() -> Path:
    """Repository root (parent of ``src``)."""
    return src_dir().parent


def default_data_dir() -> Path:
    return repo_root() / "data"


def default_offline_ckpt_dir() -> Path:
    return repo_root() / "checkpoints" / "offline"


def default_live_ckpt_dir() -> Path:
    return repo_root() / "checkpoints" / "live"


def make_flappy_env(*, render_mode: str | None, use_lidar: bool = False) -> gym.Env:
    import flappy_bird_gymnasium  # noqa: F401 — registers FlappyBird-v0

    return gym.make(
        "FlappyBird-v0",
        render_mode=render_mode,
        use_lidar=use_lidar,
        normalize_obs=True,
    )


def rgb_frame(env: gym.Env) -> Any:
    """Return RGB uint8 (H, W, 3) from an env with render_mode='rgb_array'."""
    frame = env.render()
    if frame is None:
        raise RuntimeError("env.render() returned None; use render_mode='rgb_array'")
    return frame


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def torch_load(path: Path, *, weights_only: bool | None = None) -> Any:
    """Load a checkpoint; tolerate older PyTorch without ``weights_only``."""
    kwargs: dict[str, Any] = {"map_location": "cpu"}
    if weights_only is not None:
        kwargs["weights_only"] = weights_only
    try:
        return torch.load(path, **kwargs)
    except TypeError:
        kwargs.pop("weights_only", None)
        return torch.load(path, **kwargs)
