"""Rigorous behavior cloning on frozen ViT embeddings."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common import set_seed
from model import ActionHead
from research.data import (
    EmbeddingArrayDataset,
    episode_train_val_split,
    load_embed_episodes,
    stack_episodes,
)
from research.metrics import (
    ClassificationMetrics,
    class_weights_from_actions,
    compute_classification_metrics,
)


@dataclass
class TrainHistory:
    epochs: list[dict]


@dataclass
class BCTrainResult:
    embed_dim: int
    best_epoch: int
    best_val_f1: float
    history: TrainHistory
    train_size: int
    val_size: int


def _eval_loader(
    head: ActionHead,
    loader: DataLoader,
    device: torch.device,
    class_weights: torch.Tensor | None,
    label_smoothing: float,
) -> tuple[float, ClassificationMetrics]:
    head.eval()
    losses: list[float] = []
    all_logits: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = head(xb)
            loss = F.cross_entropy(
                logits, yb, weight=class_weights, label_smoothing=label_smoothing
            )
            losses.append(float(loss.item()))
            all_logits.append(logits.cpu())
            all_targets.append(yb.cpu())
    metrics = compute_classification_metrics(torch.cat(all_logits), torch.cat(all_targets))
    return float(np.mean(losses)), metrics


def train_bc(
    *,
    embed_dir: Path,
    out_dir: Path,
    vit_model: str,
    seed: int,
    device: torch.device,
    epochs: int = 50,
    batch_size: int = 256,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    val_frac: float = 0.15,
    hidden_dim: int = 256,
    dropout: float = 0.1,
    label_smoothing: float = 0.05,
    grad_clip: float = 1.0,
    patience: int = 10,
    use_class_weights: bool = True,
    wandb_run=None,
    pipeline: str = "research",
    method: str = "bc",
) -> BCTrainResult:
    set_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    episodes = load_embed_episodes(embed_dir)
    train_idx, val_idx = episode_train_val_split(len(episodes), val_frac, seed)
    x_train, y_train = stack_episodes(episodes, train_idx)
    x_val, y_val = stack_episodes(episodes, val_idx)
    embed_dim = x_train.shape[1]

    train_ds = EmbeddingArrayDataset(x_train, y_train)
    val_ds = EmbeddingArrayDataset(x_val, y_val)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    head = ActionHead(embed_dim, hidden_dim=hidden_dim, dropout=dropout).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    class_weights = class_weights_from_actions(y_train).to(device) if use_class_weights else None

    best_f1 = -1.0
    best_epoch = -1
    stale = 0
    history_epochs: list[dict] = []

    for epoch in range(epochs):
        head.train()
        train_losses: list[float] = []
        train_logits: list[torch.Tensor] = []
        train_targets: list[torch.Tensor] = []
        for xb, yb in train_loader:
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
            train_losses.append(float(loss.item()))
            train_logits.append(logits.detach().cpu())
            train_targets.append(yb.cpu())
        scheduler.step()

        train_metrics = compute_classification_metrics(
            torch.cat(train_logits), torch.cat(train_targets)
        )
        val_loss, val_metrics = _eval_loader(
            head, val_loader, device, class_weights, label_smoothing
        )

        row = {
            "epoch": epoch + 1,
            "lr": scheduler.get_last_lr()[0],
            "train_loss": float(np.mean(train_losses)),
            "val_loss": val_loss,
            "train": train_metrics.to_dict(),
            "val": val_metrics.to_dict(),
        }
        history_epochs.append(row)
        if wandb_run is not None:
            wandb_run.log(
                {
                    "epoch": epoch + 1,
                    "train/loss": row["train_loss"],
                    "val/loss": val_loss,
                    "train/f1": train_metrics.f1,
                    "val/f1": val_metrics.f1,
                    "val/accuracy": val_metrics.accuracy,
                }
            )
        print(
            f"epoch {epoch+1}/{epochs}  "
            f"train f1={train_metrics.f1:.3f}  val f1={val_metrics.f1:.3f}  "
            f"val acc={val_metrics.accuracy:.3f}"
        )

        if val_metrics.f1 > best_f1:
            best_f1 = val_metrics.f1
            best_epoch = epoch + 1
            stale = 0
            _save_checkpoint(
                out_dir,
                head=head,
                vit_model=vit_model,
                embed_dim=embed_dim,
                hidden_dim=hidden_dim,
                dropout=dropout,
                pipeline=pipeline,
                method=method,
                seed=seed,
                best_val_f1=best_f1,
                train_episodes=len(train_idx),
                val_episodes=len(val_idx),
            )
        else:
            stale += 1
            if stale >= patience:
                print(f"early stop at epoch {epoch+1} (patience={patience})")
                break

    history = TrainHistory(epochs=history_epochs)
    (out_dir / "train_history.json").write_text(
        json.dumps({"epochs": history_epochs, "best_epoch": best_epoch}, indent=2),
        encoding="utf-8",
    )
    return BCTrainResult(
        embed_dim=embed_dim,
        best_epoch=best_epoch,
        best_val_f1=best_f1,
        history=history,
        train_size=len(x_train),
        val_size=len(x_val),
    )


def _save_checkpoint(
    out_dir: Path,
    *,
    head: ActionHead,
    vit_model: str,
    embed_dim: int,
    hidden_dim: int,
    dropout: float,
    pipeline: str,
    method: str,
    seed: int,
    best_val_f1: float,
    train_episodes: int,
    val_episodes: int,
    dagger_iteration: int | None = None,
) -> None:
    payload = {
        "mode": "head",
        "pipeline": pipeline,
        "method": method,
        "vit_model": vit_model,
        "embed_dim": embed_dim,
        "head_state_dict": head.state_dict(),
        "hidden_dim": hidden_dim,
        "dropout": dropout,
    }
    torch.save(payload, out_dir / "action_head.pt")
    meta = {
        "mode": "head",
        "pipeline": pipeline,
        "method": method,
        "vit_model": vit_model,
        "embed_dim": embed_dim,
        "checkpoint": str(out_dir / "action_head.pt"),
        "seed": seed,
        "best_val_f1": best_val_f1,
        "train_episodes": train_episodes,
        "val_episodes": val_episodes,
    }
    if dagger_iteration is not None:
        meta["dagger_iteration"] = dagger_iteration
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
