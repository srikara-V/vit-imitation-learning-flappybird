#!/usr/bin/env python3
"""
Supervised training:
  head  — frozen ViT embeddings → small MLP (default pipeline).
  qlora — 4-bit ViT + LoRA on attention, trained on raw RGB (optional; needs bitsandbytes).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoImageProcessor, ViTModel

from common import DEFAULT_VIT_ID, default_data_dir, default_offline_ckpt_dir, set_seed
from model import ActionHead, cls_embedding


class EmbeddingDataset(Dataset):
    def __init__(self, embed_dir: Path):
        files = sorted(embed_dir.glob("ep_*.npz"))
        if not files:
            raise FileNotFoundError(f"No ep_*.npz in {embed_dir}")
        self.embeddings: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        for f in files:
            z = np.load(f)
            self.embeddings.append(z["embeddings"])
            self.actions.append(z["actions"])
        self.x = np.concatenate(self.embeddings, axis=0)
        self.y = np.concatenate(self.actions, axis=0)

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.x[i]), torch.tensor(self.y[i], dtype=torch.long)


class FrameDataset(Dataset):
    def __init__(self, raw_dir: Path):
        files = sorted(raw_dir.glob("ep_*.npz"))
        if not files:
            raise FileNotFoundError(f"No ep_*.npz in {raw_dir}")
        self.frames: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        for f in files:
            z = np.load(f)
            self.frames.append(z["frames"])
            self.actions.append(z["actions"])
        self.x = np.concatenate(self.frames, axis=0)
        self.y = np.concatenate(self.actions, axis=0)

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, i: int) -> tuple[Image.Image, torch.Tensor]:
        return Image.fromarray(self.x[i]), torch.tensor(self.y[i], dtype=torch.long)


def train_head(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    ds = EmbeddingDataset(args.embed_dir)
    n = len(ds)
    n_val = max(1, int(n * args.val_frac))
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(args.seed))
    val_idx = set(perm[:n_val].tolist())
    train_idx = [i for i in range(n) if i not in val_idx]

    class Subset(Dataset):
        def __init__(self, base: EmbeddingDataset, indices: list[int]):
            self.base = base
            self.indices = indices

        def __len__(self) -> int:
            return len(self.indices)

        def __getitem__(self, j: int) -> tuple[torch.Tensor, torch.Tensor]:
            return self.base[self.indices[j]]

    train_ds = Subset(ds, train_idx)
    val_ds = Subset(ds, list(val_idx))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    sample_x, _ = ds[0]
    embed_dim = int(sample_x.shape[0])
    head = ActionHead(embed_dim, hidden_dim=args.hidden_dim, dropout=args.dropout).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    wb = None
    if not args.no_wandb:
        import wandb

        wb = wandb.init(project=args.wandb_project, config=vars(args), name=args.wandb_run_name)

    best_val = float("inf")
    ckpt_dir = args.ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        head.train()
        loss_tr = 0.0
        correct = 0
        total = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = head(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_tr += loss.item() * xb.size(0)
            correct += (logits.argmax(-1) == yb).sum().item()
            total += xb.size(0)
        loss_tr /= max(1, total)
        acc_tr = correct / max(1, total)

        head.eval()
        loss_va = 0.0
        c2 = t2 = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                logits = head(xb)
                loss_va += F.cross_entropy(logits, yb).item() * xb.size(0)
                c2 += (logits.argmax(-1) == yb).sum().item()
                t2 += xb.size(0)
        loss_va /= max(1, t2)
        acc_va = c2 / max(1, t2)

        log = {"epoch": epoch, "train/loss": loss_tr, "train/acc": acc_tr, "val/loss": loss_va, "val/acc": acc_va}
        if wb is not None:
            wb.log(log)
        print(f"epoch {epoch+1}/{args.epochs}  train loss {loss_tr:.4f} acc {acc_tr:.3f}  val loss {loss_va:.4f} acc {acc_va:.3f}")

        if loss_va < best_val:
            best_val = loss_va
            payload = {
                "mode": "head",
                "pipeline": "offline",
                "vit_model": args.vit_model,
                "embed_dim": embed_dim,
                "head_state_dict": head.state_dict(),
                "hidden_dim": args.hidden_dim,
                "dropout": args.dropout,
            }
            torch.save(payload, ckpt_dir / "action_head.pt")
            print(f"  saved {ckpt_dir / 'action_head.pt'}")

    meta = {
        "mode": "head",
        "pipeline": "offline",
        "vit_model": args.vit_model,
        "embed_dim": embed_dim,
        "checkpoint": str(ckpt_dir / "action_head.pt"),
    }
    (ckpt_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if wb is not None:
        wb.finish()


def train_qlora(args: argparse.Namespace) -> None:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import BitsAndBytesConfig

    processor = AutoImageProcessor.from_pretrained(args.vit_model)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    vit = ViTModel.from_pretrained(args.vit_model, quantization_config=bnb_config, device_map="auto")
    vit = prepare_model_for_kbit_training(vit)
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=["query", "value"],
    )
    vit = get_peft_model(vit, peft_config)

    ds = FrameDataset(args.raw_dir)
    n = len(ds)
    n_val = max(1, int(n * args.val_frac))
    gen = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(n, generator=gen)
    val_set = set(perm[:n_val].tolist())
    train_indices = [i for i in range(n) if i not in val_set]

    class FrameSubset(Dataset):
        def __init__(self, base: FrameDataset, indices: list[int]):
            self.base = base
            self.indices = indices

        def __len__(self) -> int:
            return len(self.indices)

        def __getitem__(self, j: int) -> tuple[Image.Image, torch.Tensor]:
            return self.base[self.indices[j]]

    train_ds = FrameSubset(ds, train_indices)
    val_ds = FrameSubset(ds, list(val_set))

    def collate(batch):
        imgs, ys = zip(*batch)
        inputs = processor(images=list(imgs), return_tensors="pt")
        return inputs, torch.stack(ys, dim=0)

    train_loader = DataLoader(
        train_ds, batch_size=min(args.batch_size, 8), shuffle=True, num_workers=0, collate_fn=collate
    )
    val_loader = DataLoader(val_ds, batch_size=min(args.batch_size, 8), shuffle=False, num_workers=0, collate_fn=collate)

    embed_dim = vit.config.hidden_size
    vit_device = next(vit.parameters()).device
    classifier = nn.Linear(embed_dim, 2).to(vit_device)
    params = list(vit.parameters()) + list(classifier.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    wb = None
    if not args.no_wandb:
        import wandb

        wb = wandb.init(project=args.wandb_project, config=vars(args), name=args.wandb_run_name or "qlora")

    ckpt_dir = args.ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")

    for epoch in range(args.epochs):
        vit.train()
        classifier.train()
        loss_tr = 0.0
        correct = total = 0
        for inputs, yb in tqdm(train_loader, desc=f"train {epoch+1}"):
            yb = yb.to(vit_device)
            inputs = {k: v.to(vit_device) for k, v in inputs.items()}
            hidden = vit(**inputs).last_hidden_state
            logits = classifier(cls_embedding(hidden))
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_tr += loss.item() * yb.size(0)
            correct += (logits.argmax(-1) == yb).sum().item()
            total += yb.size(0)
        loss_tr /= max(1, total)
        acc_tr = correct / max(1, total)

        vit.eval()
        classifier.eval()
        loss_va = 0.0
        c2 = t2 = 0
        with torch.no_grad():
            for inputs, yb in val_loader:
                yb = yb.to(vit_device)
                inputs = {k: v.to(vit_device) for k, v in inputs.items()}
                hidden = vit(**inputs).last_hidden_state
                logits = classifier(cls_embedding(hidden))
                loss_va += F.cross_entropy(logits, yb).item() * yb.size(0)
                c2 += (logits.argmax(-1) == yb).sum().item()
                t2 += yb.size(0)
        loss_va /= max(1, t2)
        acc_va = c2 / max(1, t2)

        log = {"epoch": epoch, "train/loss": loss_tr, "train/acc": acc_tr, "val/loss": loss_va, "val/acc": acc_va}
        if wb is not None:
            wb.log(log)
        print(f"epoch {epoch+1}/{args.epochs}  train loss {loss_tr:.4f} acc {acc_tr:.3f}  val loss {loss_va:.4f} acc {acc_va:.3f}")

        if loss_va < best_val:
            best_val = loss_va
            vit.save_pretrained(ckpt_dir / "vit_lora_adapter")
            torch.save(classifier.state_dict(), ckpt_dir / "qlora_classifier.pt")
            print(f"  saved adapter to {ckpt_dir / 'vit_lora_adapter'}")

    meta = {
        "mode": "qlora",
        "pipeline": "offline",
        "vit_model": args.vit_model,
        "adapter_dir": str(ckpt_dir / "vit_lora_adapter"),
        "classifier": str(ckpt_dir / "qlora_classifier.pt"),
    }
    (ckpt_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if wb is not None:
        wb.finish()


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train Flappy action model")
    p.add_argument("--mode", choices=("head", "qlora"), default="head")
    p.add_argument("--embed-dir", type=Path, default=None)
    p.add_argument("--raw-dir", type=Path, default=None)
    p.add_argument("--ckpt-dir", type=Path, default=None)
    p.add_argument("--vit-model", type=str, default=DEFAULT_VIT_ID)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--wandb-project", type=str, default="flappy-vit")
    p.add_argument("--wandb-run-name", type=str, default=None)
    p.add_argument("--no-wandb", action="store_true", help="Disable Weights & Biases logging")
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    return p


def main() -> None:
    args = build_argparser().parse_args()
    set_seed(args.seed)
    if args.ckpt_dir is None:
        args.ckpt_dir = default_offline_ckpt_dir()
    if args.mode == "head":
        args.embed_dir = args.embed_dir or (default_data_dir() / "embed")
        args.vit_model = args.vit_model  # stored in checkpoint for play.py
        train_head(args)
    else:
        args.raw_dir = args.raw_dir or (default_data_dir() / "raw")
        try:
            train_qlora(args)
        except ImportError as e:
            raise SystemExit(
                "QLoRA requires `bitsandbytes` and a CUDA GPU. Install bitsandbytes or use --mode head.\n"
                f"Original error: {e}"
            ) from e


if __name__ == "__main__":
    main()
