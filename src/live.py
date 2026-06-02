#!/usr/bin/env python3
"""
Live imitation learning: embed and train the action head while the expert plays.

Unlike the offline pipeline (collect → embed → train), this script runs one loop:
each expert frame is ViT-embedded on the fly and fed into online SGD on the head.
Checkpoints land in ``checkpoints/live/`` and are tagged ``pipeline: live``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, ViTModel

from collect import human_action, scripted_action
from common import (
    DEFAULT_VIT_ID,
    default_live_ckpt_dir,
    make_flappy_env,
    rgb_frame,
    set_seed,
)
from model import ActionHead, cls_embedding


@dataclass
class ReplayBuffer:
    capacity: int
    embed_dim: int

    def __post_init__(self) -> None:
        self.embeddings = np.zeros((self.capacity, self.embed_dim), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.size = 0
        self.ptr = 0

    def add(self, embedding: np.ndarray, action: int) -> None:
        self.embeddings[self.ptr] = embedding
        self.actions[self.ptr] = action
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        idx = rng.integers(0, self.size, size=batch_size)
        x = torch.from_numpy(self.embeddings[idx])
        y = torch.from_numpy(self.actions[idx].astype(np.int64))
        return x, y


@torch.inference_mode()
def embed_frame(
    frame: np.ndarray,
    processor: AutoImageProcessor,
    vit: ViTModel,
    device: torch.device,
) -> np.ndarray:
    pil = Image.fromarray(frame)
    inputs = processor(images=pil, return_tensors="pt").to(device)
    return cls_embedding(vit(**inputs).last_hidden_state).squeeze(0).float().cpu().numpy()


@torch.inference_mode()
def policy_action(
    frame: np.ndarray,
    processor: AutoImageProcessor,
    vit: ViTModel,
    head: ActionHead,
    device: torch.device,
) -> int:
    emb = embed_frame(frame, processor, vit, device)
    logits = head(torch.from_numpy(emb).unsqueeze(0).to(device))
    return int(logits.argmax(dim=-1).item())


def train_step(
    head: ActionHead,
    opt: torch.optim.Optimizer,
    buffer: ReplayBuffer,
    *,
    batch_size: int,
    device: torch.device,
    rng: np.random.Generator,
) -> float | None:
    if buffer.size < batch_size:
        return None
    head.train()
    xb, yb = buffer.sample(batch_size, rng)
    xb = xb.to(device)
    yb = yb.to(device)
    logits = head(xb)
    loss = F.cross_entropy(logits, yb)
    opt.zero_grad()
    loss.backward()
    opt.step()
    return float(loss.item())


def run_expert_episode(
    env,
    *,
    mode: str,
    max_steps: int,
    seed: int,
    processor: AutoImageProcessor,
    vit: ViTModel,
    head: ActionHead,
    opt: torch.optim.Optimizer,
    buffer: ReplayBuffer,
    device: torch.device,
    batch_size: int,
    train_every: int,
    rng: np.random.Generator,
    show_window: bool,
) -> tuple[int, int, float]:
    import cv2

    obs, _ = env.reset(seed=seed)
    frame = np.asarray(rgb_frame(env), dtype=np.uint8)
    expert_steps = 0
    train_updates = 0
    loss_sum = 0.0

    for step in range(max_steps):
        if show_window:
            title = "Live IL — expert (Space=flap, Q=quit)" if mode == "human" else "Live IL — expert"
            cv2.imshow(title, frame[:, :, ::-1])
            cv2.waitKey(1)

        if mode == "human":
            action = human_action(frame, env_dt_ms=15)
        else:
            action = scripted_action(obs)

        emb = embed_frame(frame, processor, vit, device)
        buffer.add(emb, action)
        expert_steps += 1

        if expert_steps % train_every == 0:
            loss = train_step(head, opt, buffer, batch_size=batch_size, device=device, rng=rng)
            if loss is not None:
                train_updates += 1
                loss_sum += loss

        obs, _reward, term, trunc, info = env.step(action)
        frame = np.asarray(rgb_frame(env), dtype=np.uint8)
        if term or trunc:
            score = int(info.get("score", 0))
            mean_loss = loss_sum / max(1, train_updates)
            return score, expert_steps, mean_loss

    return 0, expert_steps, loss_sum / max(1, train_updates)


def run_agent_episodes(
    env,
    *,
    episodes: int,
    max_steps: int,
    processor: AutoImageProcessor,
    vit: ViTModel,
    head: ActionHead,
    device: torch.device,
    seed: int,
    show_window: bool,
) -> list[int]:
    import cv2

    head.eval()
    scores: list[int] = []
    for ep in range(episodes):
        env.reset(seed=seed + ep)
        frame = np.asarray(rgb_frame(env), dtype=np.uint8)
        total_reward = 0.0
        for _ in range(max_steps):
            if show_window:
                cv2.imshow("Live IL — learned agent", frame[:, :, ::-1])
                cv2.waitKey(1)
            action = policy_action(frame, processor, vit, head, device)
            _obs, reward, term, trunc, info = env.step(action)
            total_reward += float(reward)
            frame = np.asarray(rgb_frame(env), dtype=np.uint8)
            if term or trunc:
                score = int(info.get("score", 0))
                scores.append(score)
                print(f"eval episode {ep+1}  score={score}  return~={total_reward:.1f}")
                break
    if scores:
        print(f"eval mean score over {len(scores)} episodes: {sum(scores) / len(scores):.1f}")
    return scores


def save_checkpoint(
    ckpt_dir: Path,
    *,
    vit_model: str,
    embed_dim: int,
    head: ActionHead,
    hidden_dim: int,
    dropout: float,
    expert_episodes: int,
    buffer_size: int,
    expert_mode: str,
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "mode": "head",
        "pipeline": "live",
        "vit_model": vit_model,
        "embed_dim": embed_dim,
        "head_state_dict": head.state_dict(),
        "hidden_dim": hidden_dim,
        "dropout": dropout,
    }
    torch.save(payload, ckpt_dir / "action_head.pt")
    meta = {
        "mode": "head",
        "pipeline": "live",
        "vit_model": vit_model,
        "embed_dim": embed_dim,
        "checkpoint": str(ckpt_dir / "action_head.pt"),
        "expert_episodes": expert_episodes,
        "buffer_size": buffer_size,
        "expert_mode": expert_mode,
    }
    (ckpt_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"saved live checkpoint to {ckpt_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Live imitation learning (online embed + train)")
    parser.add_argument("--ckpt-dir", type=Path, default=None)
    parser.add_argument("--vit-model", type=str, default=DEFAULT_VIT_ID)
    parser.add_argument("--expert-episodes", type=int, default=20, help="Expert demos before eval")
    parser.add_argument("--eval-episodes", type=int, default=5, help="Rollouts with the learned policy")
    parser.add_argument("--max-steps", type=int, default=10_000)
    parser.add_argument(
        "--mode",
        choices=("scripted", "human"),
        default="scripted",
        help="Expert source: scripted heuristic or keyboard (Space/Q)",
    )
    parser.add_argument("--buffer-size", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-every", type=int, default=4, help="SGD steps every N expert frames")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--render",
        choices=("human", "none"),
        default="human",
        help="human=OpenCV window; none=headless",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    ckpt_dir = args.ckpt_dir or default_live_ckpt_dir()
    device = torch.device(args.device)
    show = args.render == "human"

    print("pipeline: live imitation (online embed + train)")
    print(f"expert: {args.mode} for {args.expert_episodes} episodes")

    processor = AutoImageProcessor.from_pretrained(args.vit_model)
    vit = ViTModel.from_pretrained(args.vit_model).to(device)
    vit.eval()
    for p in vit.parameters():
        p.requires_grad = False

    embed_dim = vit.config.hidden_size
    head = ActionHead(embed_dim, hidden_dim=args.hidden_dim, dropout=args.dropout).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    buffer = ReplayBuffer(args.buffer_size, embed_dim)
    rng = np.random.default_rng(args.seed)

    env = make_flappy_env(render_mode="rgb_array", use_lidar=False)

    for ep in range(args.expert_episodes):
        score, steps, mean_loss = run_expert_episode(
            env,
            mode=args.mode,
            max_steps=args.max_steps,
            seed=args.seed + ep,
            processor=processor,
            vit=vit,
            head=head,
            opt=opt,
            buffer=buffer,
            device=device,
            batch_size=args.batch_size,
            train_every=args.train_every,
            rng=rng,
            show_window=show,
        )
        loss_str = f"  loss~={mean_loss:.4f}" if mean_loss else ""
        print(f"expert episode {ep+1}/{args.expert_episodes}  score={score}  steps={steps}{loss_str}")

    save_checkpoint(
        ckpt_dir,
        vit_model=args.vit_model,
        embed_dim=embed_dim,
        head=head,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        expert_episodes=args.expert_episodes,
        buffer_size=args.buffer_size,
        expert_mode=args.mode,
    )

    if args.eval_episodes > 0:
        print(f"evaluating learned policy for {args.eval_episodes} episodes")
        run_agent_episodes(
            env,
            episodes=args.eval_episodes,
            max_steps=args.max_steps,
            processor=processor,
            vit=vit,
            head=head,
            device=device,
            seed=args.seed + args.expert_episodes,
            show_window=show,
        )

    env.close()
    if show:
        try:
            import cv2

            cv2.destroyAllWindows()
        except Exception:
            pass


if __name__ == "__main__":
    main()
