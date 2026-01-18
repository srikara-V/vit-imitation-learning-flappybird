"""Shared paths and environment helpers for the Flappy ViT pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym

DEFAULT_VIT_ID = "WinKawaks/vit-small-patch16-224"


def src_dir() -> Path:
    """Directory containing pipeline scripts (``src``)."""
    return Path(__file__).resolve().parent


def repo_root() -> Path:
    """Repository root (parent of ``src``)."""
    return src_dir().parent


def default_data_dir() -> Path:
    return repo_root() / "data"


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
