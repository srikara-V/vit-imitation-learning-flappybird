"""Multi-seed policy evaluation with confidence intervals."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from transformers import AutoImageProcessor, ViTModel

from collect import scripted_action
from common import make_flappy_env, rgb_frame, set_seed, torch_load
from model import ActionHead, cls_embedding
from research.metrics import RolloutMetrics, summarize_scores


@dataclass
class EvalReport:
    method: str
    per_seed: dict[str, RolloutMetrics]
    aggregate: RolloutMetrics

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "per_seed": {k: v.to_dict() for k, v in self.per_seed.items()},
            "aggregate": self.aggregate.to_dict(),
        }


@torch.inference_mode()
def _rollout_learned(
    env,
    processor,
    vit: ViTModel,
    head: ActionHead,
    device: torch.device,
    *,
    seed: int,
    max_steps: int,
    n_episodes: int,
) -> list[int]:
    head.eval()
    vit.eval()
    scores: list[int] = []
    for ep in range(n_episodes):
        env.reset(seed=seed + ep)
        frame = np.asarray(rgb_frame(env), dtype=np.uint8)
        for _ in range(max_steps):
            from PIL import Image

            inputs = processor(images=Image.fromarray(frame), return_tensors="pt").to(device)
            hidden = vit(**inputs).last_hidden_state
            action = int(head(cls_embedding(hidden)).argmax(dim=-1).item())
            _obs, _r, term, trunc, info = env.step(action)
            frame = np.asarray(rgb_frame(env), dtype=np.uint8)
            if term or trunc:
                scores.append(int(info.get("score", 0)))
                break
    return scores


def _rollout_scripted_expert(
    env,
    *,
    seed: int,
    max_steps: int,
    n_episodes: int,
) -> list[int]:
    scores: list[int] = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        for _ in range(max_steps):
            action = scripted_action(obs)
            obs, _r, term, trunc, info = env.step(action)
            if term or trunc:
                scores.append(int(info.get("score", 0)))
                break
    return scores


def evaluate_checkpoint(
    ckpt_dir: Path,
    *,
    eval_seeds: list[int],
    n_episodes: int,
    max_steps: int,
    device: torch.device,
) -> EvalReport:
    pack = torch_load(ckpt_dir / "action_head.pt", weights_only=False)
    meta_path = ckpt_dir / "train_meta.json"
    method = "learned"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        method = meta.get("method", meta.get("pipeline", "learned"))

    processor = AutoImageProcessor.from_pretrained(pack["vit_model"])
    vit = ViTModel.from_pretrained(pack["vit_model"]).to(device)
    vit.eval()
    head = ActionHead(
        pack["embed_dim"],
        hidden_dim=pack.get("hidden_dim", 256),
        dropout=pack.get("dropout", 0.0),
    ).to(device)
    head.load_state_dict(pack["head_state_dict"])

    env = make_flappy_env(render_mode="rgb_array", use_lidar=False)
    per_seed: dict[str, RolloutMetrics] = {}
    all_scores: list[int] = []

    for s in eval_seeds:
        set_seed(s)
        scores = _rollout_learned(
            env, processor, vit, head, device,
            seed=s, max_steps=max_steps, n_episodes=n_episodes,
        )
        per_seed[str(s)] = summarize_scores(scores)
        all_scores.extend(scores)
        print(f"  seed {s}: mean score {per_seed[str(s)].mean_score:.1f} ± {per_seed[str(s)].std_score:.1f}")

    env.close()
    aggregate = summarize_scores(all_scores)
    print(
        f"aggregate ({len(all_scores)} episodes): "
        f"{aggregate.mean_score:.1f} [{aggregate.ci95_low:.1f}, {aggregate.ci95_high:.1f}]"
    )
    return EvalReport(method=method, per_seed=per_seed, aggregate=aggregate)


def evaluate_expert_baseline(
    *,
    eval_seeds: list[int],
    n_episodes: int,
    max_steps: int,
) -> EvalReport:
    env = make_flappy_env(render_mode="rgb_array", use_lidar=False)
    per_seed: dict[str, RolloutMetrics] = {}
    all_scores: list[int] = []

    for s in eval_seeds:
        scores = _rollout_scripted_expert(env, seed=s, max_steps=max_steps, n_episodes=n_episodes)
        per_seed[str(s)] = summarize_scores(scores)
        all_scores.extend(scores)

    env.close()
    return EvalReport(method="scripted_expert", per_seed=per_seed, aggregate=summarize_scores(all_scores))
