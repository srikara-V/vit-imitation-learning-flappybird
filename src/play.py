#!/usr/bin/env python3
"""
Run the trained agent: RGB frame -> ViT -> [CLS] -> action head (or QLoRA ViT + linear).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, ViTModel

from common import default_offline_ckpt_dir, make_flappy_env, rgb_frame, set_seed, torch_load
from model import ActionHead, cls_embedding


@torch.inference_mode()
def policy_step_head(
    frame: np.ndarray,
    processor: AutoImageProcessor,
    vit: ViTModel,
    head: ActionHead,
    device: torch.device,
) -> int:
    pil = Image.fromarray(frame)
    inputs = processor(images=pil, return_tensors="pt").to(device)
    hidden = vit(**inputs).last_hidden_state
    emb = cls_embedding(hidden)
    logits = head(emb)
    return int(logits.argmax(dim=-1).item())


@torch.inference_mode()
def policy_step_qlora(
    frame: np.ndarray,
    processor: AutoImageProcessor,
    vit: torch.nn.Module,
    classifier: torch.nn.Linear,
    device: torch.device,
) -> int:
    pil = Image.fromarray(frame)
    inputs = processor(images=pil, return_tensors="pt").to(device)
    hidden = vit(**inputs).last_hidden_state
    logits = classifier(cls_embedding(hidden))
    return int(logits.argmax(dim=-1).item())


def run_episodes(
    env,
    *,
    episodes: int,
    max_steps: int,
    policy_fn: Callable[[np.ndarray], int],
    window_title: str | None,
    seed: int = 0,
) -> list[int]:
    cv2 = None
    if window_title is not None:
        import cv2 as cv2

    scores: list[int] = []
    for ep in range(episodes):
        env.reset(seed=seed + ep)
        total_reward = 0.0
        for _t in range(max_steps):
            frame = np.asarray(rgb_frame(env), dtype=np.uint8)
            if cv2 is not None:
                cv2.imshow(window_title, frame[:, :, ::-1])
                cv2.waitKey(1)
            action = policy_fn(frame)
            _obs, reward, term, trunc, info = env.step(action)
            total_reward += float(reward)
            if term or trunc:
                score = int(info.get("score", 0))
                scores.append(score)
                print(f"episode {ep+1}  score={score}  return~={total_reward:.1f}")
                break

    if scores:
        print(f"mean score over {len(scores)} episodes: {sum(scores) / len(scores):.1f}")
    if cv2 is not None:
        cv2.destroyAllWindows()
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Play Flappy Bird with trained ViT agent")
    parser.add_argument("--ckpt-dir", type=Path, default=None)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0, help="Env reset seed for episode 1")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--render",
        choices=("human", "none"),
        default="human",
        help="human=window (slower); none=headless rgb_array loop",
    )
    args = parser.parse_args()

    set_seed(args.seed)

    ckpt_dir = args.ckpt_dir or default_offline_ckpt_dir()
    meta_path = ckpt_dir / "train_meta.json"
    if not meta_path.is_file():
        raise SystemExit(f"Missing {meta_path}; train a model first (offline or live).")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    pipeline = meta.get("pipeline", "offline")
    print(f"pipeline: {pipeline}")
    mode = meta.get("mode", "head")
    vit_id = meta["vit_model"]
    device = torch.device(args.device)
    window = "FlappyBird agent" if args.render == "human" else None

    env = make_flappy_env(render_mode="rgb_array", use_lidar=False)

    if mode == "head":
        head_ckpt = ckpt_dir / "action_head.pt"
        pack = torch_load(head_ckpt, weights_only=False)
        processor = AutoImageProcessor.from_pretrained(pack["vit_model"])
        vit = ViTModel.from_pretrained(pack["vit_model"]).to(device)
        vit.eval()
        for p in vit.parameters():
            p.requires_grad = False
        head = ActionHead(
            pack["embed_dim"],
            hidden_dim=pack.get("hidden_dim", 256),
            dropout=pack.get("dropout", 0.0),
        ).to(device)
        head.load_state_dict(pack["head_state_dict"])
        head.eval()

        run_episodes(
            env,
            episodes=args.episodes,
            max_steps=args.max_steps,
            policy_fn=lambda frame: policy_step_head(frame, processor, vit, head, device),
            window_title=window,
            seed=args.seed,
        )
        env.close()
        return

    # QLoRA inference
    try:
        from peft import PeftModel
        from transformers import BitsAndBytesConfig
    except ImportError as e:
        raise SystemExit(f"QLoRA play requires peft and bitsandbytes. ({e})") from e

    adapter_dir = Path(meta["adapter_dir"])
    processor = AutoImageProcessor.from_pretrained(vit_id)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    base = ViTModel.from_pretrained(vit_id, quantization_config=bnb_config, device_map="auto")
    vit = PeftModel.from_pretrained(base, str(adapter_dir))
    vit.eval()

    vit_device = next(vit.parameters()).device
    cls_path = Path(meta["classifier"])
    try:
        clf_state = torch_load(cls_path, weights_only=True)
    except Exception:
        clf_state = torch_load(cls_path, weights_only=None)
    embed_dim = vit.config.hidden_size
    classifier = torch.nn.Linear(embed_dim, 2).to(vit_device)
    classifier.load_state_dict(clf_state)
    classifier.eval()

    run_episodes(
        env,
        episodes=args.episodes,
        max_steps=args.max_steps,
        policy_fn=lambda frame: policy_step_qlora(frame, processor, vit, classifier, vit_device),
        window_title="FlappyBird agent (QLoRA)" if window else None,
        seed=args.seed,
    )
    env.close()


if __name__ == "__main__":
    main()
