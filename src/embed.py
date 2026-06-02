#!/usr/bin/env python3
"""
Offline embedding pass: load recorded RGB frames, run a frozen ViT, save [CLS] vectors.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, ViTModel

from common import DEFAULT_VIT_ID, default_data_dir
from model import cls_embedding


@torch.inference_mode()
def embed_episode_file(
    vit: ViTModel,
    processor: AutoImageProcessor,
    npz_path: Path,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(npz_path)
    frames = data["frames"]
    actions = data["actions"]
    n = frames.shape[0]
    embed_dim = vit.config.hidden_size
    out = np.zeros((n, embed_dim), dtype=np.float32)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = frames[start:end]
        pil = [Image.fromarray(batch[i]) for i in range(batch.shape[0])]
        inputs = processor(images=pil, return_tensors="pt").to(device)
        hidden = cls_embedding(vit(**inputs).last_hidden_state).float().cpu().numpy()
        out[start:end] = hidden

    return out, np.asarray(actions, dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description="ViT embeddings for collected frames")
    parser.add_argument("--raw-dir", type=Path, default=None, help="Directory with ep_*.npz from collect.py")
    parser.add_argument("--out-dir", type=Path, default=None, help="Where to write embedding .npz files")
    parser.add_argument("--model", type=str, default=DEFAULT_VIT_ID)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    raw_dir = args.raw_dir or (default_data_dir() / "raw")
    out_dir = args.out_dir or (default_data_dir() / "embed")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    processor = AutoImageProcessor.from_pretrained(args.model)
    vit = ViTModel.from_pretrained(args.model).to(device)
    vit.eval()
    for p in vit.parameters():
        p.requires_grad = False

    npz_files = sorted(raw_dir.glob("ep_*.npz"))
    if not npz_files:
        raise SystemExit(f"No ep_*.npz under {raw_dir}; run collect.py first.")

    manifest_in = raw_dir / "manifest.json"

    for path in tqdm(npz_files, desc="Embedding episodes"):
        emb, act = embed_episode_file(vit, processor, path, device, args.batch_size)
        out_path = out_dir / path.name
        np.savez_compressed(out_path, embeddings=emb, actions=act)

    out_manifest = {
        "vit_model": args.model,
        "embed_dim": vit.config.hidden_size,
        "episodes": [{"file": p.name} for p in sorted(out_dir.glob("ep_*.npz"))],
        "source_manifest": str(manifest_in) if manifest_in.is_file() else None,
    }
    (out_dir / "manifest.json").write_text(json.dumps(out_manifest, indent=2), encoding="utf-8")
    print(f"Wrote embeddings to {out_dir} (dim={vit.config.hidden_size})")


if __name__ == "__main__":
    main()
