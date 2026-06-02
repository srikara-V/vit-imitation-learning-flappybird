"""DAgger (Dataset Aggregation) with frozen ViT embeddings."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from collect import scripted_action
from common import make_flappy_env, rgb_frame, set_seed
from model import ActionHead
from research.bc import _save_checkpoint
from research.data import AggregatedEmbeddingDataset, EmbeddingArrayDataset
from research.encoder import FrozenViTEncoder
from research.metrics import (
    ClassificationMetrics,
    class_weights_from_actions,
    compute_classification_metrics,
)


@dataclass
class DaggerResult:
    iterations: list[dict]
    final_dataset_size: int


def beta_schedule(start: float, end: float, iteration: int, total: int) -> float:
    if total <= 1:
        return end
    t = iteration / (total - 1)
    return start + (end - start) * t


@torch.inference_mode()
def _policy_action(head: ActionHead, embedding: np.ndarray, device: torch.device) -> int:
    head.eval()
    x = torch.from_numpy(embedding).unsqueeze(0).to(device)
    return int(head(x).argmax(dim=-1).item())


def _collect_expert_episode(
    env,
    encoder: FrozenViTEncoder,
    *,
    seed: int,
    max_steps: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    obs, _ = env.reset(seed=seed)
    frame = np.asarray(rgb_frame(env), dtype=np.uint8)
    embs: list[np.ndarray] = []
    acts: list[int] = []
    score = 0

    for _ in range(max_steps):
        action = scripted_action(obs)
        embs.append(encoder.embed_frame(frame))
        acts.append(action)
        obs, _r, term, trunc, info = env.step(action)
        frame = np.asarray(rgb_frame(env), dtype=np.uint8)
        if term or trunc:
            score = int(info.get("score", 0))
            break

    return np.stack(embs, axis=0), np.asarray(acts, dtype=np.int64), score


def _dagger_rollout_episode(
    env,
    encoder: FrozenViTEncoder,
    head: ActionHead,
    device: torch.device,
    *,
    seed: int,
    max_steps: int,
    beta: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    obs, _ = env.reset(seed=seed)
    frame = np.asarray(rgb_frame(env), dtype=np.uint8)
    embs: list[np.ndarray] = []
    expert_acts: list[int] = []
    learner_acts: list[int] = []
    score = 0

    for _ in range(max_steps):
        emb = encoder.embed_frame(frame)
        expert_action = scripted_action(obs)
        if rng.random() < beta:
            executed = expert_action
        else:
            executed = _policy_action(head, emb, device)
        embs.append(emb)
        expert_acts.append(expert_action)
        learner_acts.append(executed)
        obs, _r, term, trunc, info = env.step(executed)
        frame = np.asarray(rgb_frame(env), dtype=np.uint8)
        if term or trunc:
            score = int(info.get("score", 0))
            break

    agreement = float(np.mean(np.asarray(expert_acts) == np.asarray(learner_acts)))
    return np.stack(embs, axis=0), np.asarray(expert_acts, dtype=np.int64), score, agreement


def _train_on_dataset(
    dataset: AggregatedEmbeddingDataset,
    *,
    embed_dim: int,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    hidden_dim: int,
    dropout: float,
    label_smoothing: float,
    grad_clip: float,
    use_class_weights: bool,
) -> tuple[ActionHead, ClassificationMetrics]:
    x, y = dataset.arrays()
    ds = EmbeddingArrayDataset(x, y)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0)
    head = ActionHead(embed_dim, hidden_dim=hidden_dim, dropout=dropout).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    class_weights = class_weights_from_actions(y).to(device) if use_class_weights else None

    for _epoch in range(epochs):
        head.train()
        logits_all: list[torch.Tensor] = []
        targets_all: list[torch.Tensor] = []
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = head(xb)
            loss = F.cross_entropy(
                logits, yb, weight=class_weights, label_smoothing=label_smoothing
            )
            opt.zero_grad()
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(head.parameters(), grad_clip)
            opt.step()
            logits_all.append(logits.detach().cpu())
            targets_all.append(yb.cpu())

    metrics = compute_classification_metrics(torch.cat(logits_all), torch.cat(targets_all))
    return head, metrics


def run_dagger(
    *,
    out_dir: Path,
    vit_model: str,
    seed: int,
    device: torch.device,
    iterations: int = 8,
    beta_start: float = 1.0,
    beta_end: float = 0.1,
    initial_expert_episodes: int = 20,
    rollout_episodes: int = 5,
    max_steps: int = 10_000,
    epochs_per_iter: int = 15,
    batch_size: int = 256,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    hidden_dim: int = 256,
    dropout: float = 0.1,
    label_smoothing: float = 0.05,
    grad_clip: float = 1.0,
    use_class_weights: bool = True,
    wandb_run=None,
) -> DaggerResult:
    set_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    encoder = FrozenViTEncoder(vit_model, device=device)
    env = make_flappy_env(render_mode="rgb_array", use_lidar=False)
    rng = np.random.default_rng(seed)

    dataset = AggregatedEmbeddingDataset()
    iteration_logs: list[dict] = []
    head: ActionHead | None = None

    print(f"DAgger init: collecting {initial_expert_episodes} expert episodes")
    init_scores: list[int] = []
    for ep in range(initial_expert_episodes):
        embs, acts, score = _collect_expert_episode(
            env, encoder, seed=seed + ep, max_steps=max_steps
        )
        dataset.extend(embs, acts)
        init_scores.append(score)
    print(f"  init expert mean score: {np.mean(init_scores):.1f}")

    for it in range(iterations):
        beta = beta_schedule(beta_start, beta_end, it, iterations)
        head, train_metrics = _train_on_dataset(
            dataset,
            embed_dim=encoder.embed_dim,
            device=device,
            epochs=epochs_per_iter,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            hidden_dim=hidden_dim,
            dropout=dropout,
            label_smoothing=label_smoothing,
            grad_clip=grad_clip,
            use_class_weights=use_class_weights,
        )

        rollout_scores: list[int] = []
        agreements: list[float] = []
        for ep in range(rollout_episodes):
            embs, expert_acts, score, agreement = _dagger_rollout_episode(
                env,
                encoder,
                head,
                device,
                seed=seed + 10_000 + it * 100 + ep,
                max_steps=max_steps,
                beta=beta,
                rng=rng,
            )
            dataset.extend(embs, expert_acts)
            rollout_scores.append(score)
            agreements.append(agreement)

        log = {
            "iteration": it + 1,
            "beta": beta,
            "dataset_size": len(dataset),
            "train_f1": train_metrics.f1,
            "rollout_mean_score": float(np.mean(rollout_scores)) if rollout_scores else 0.0,
            "expert_agreement": float(np.mean(agreements)) if agreements else 0.0,
        }
        iteration_logs.append(log)
        print(
            f"dagger iter {it+1}/{iterations}  beta={beta:.3f}  "
            f"dataset={len(dataset)}  train f1={train_metrics.f1:.3f}  "
            f"rollout score={log['rollout_mean_score']:.1f}  "
            f"expert agree={log['expert_agreement']:.3f}"
        )
        if wandb_run is not None:
            wandb_run.log(
                {
                    "dagger/iteration": it + 1,
                    "dagger/beta": beta,
                    "dagger/dataset_size": len(dataset),
                    "dagger/train_f1": train_metrics.f1,
                    "dagger/rollout_score": log["rollout_mean_score"],
                }
            )

        _save_checkpoint(
            out_dir,
            head=head,
            vit_model=vit_model,
            embed_dim=encoder.embed_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            pipeline="research",
            method="dagger",
            seed=seed,
            best_val_f1=train_metrics.f1,
            train_episodes=len(dataset),
            val_episodes=0,
            dagger_iteration=it + 1,
        )

    env.close()
    result = DaggerResult(iterations=iteration_logs, final_dataset_size=len(dataset))
    (out_dir / "dagger_history.json").write_text(json.dumps(result.__dict__, indent=2), encoding="utf-8")
    return result
