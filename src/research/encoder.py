"""Frozen ViT encoder for online embedding during rollouts."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, ViTModel

from common import DEFAULT_VIT_ID
from model import cls_embedding


class FrozenViTEncoder:
    def __init__(self, vit_model: str = DEFAULT_VIT_ID, device: str | torch.device = "cpu"):
        self.device = torch.device(device)
        self.processor = AutoImageProcessor.from_pretrained(vit_model)
        self.vit = ViTModel.from_pretrained(vit_model).to(self.device)
        self.vit.eval()
        for p in self.vit.parameters():
            p.requires_grad = False
        self.embed_dim = self.vit.config.hidden_size
        self.vit_model = vit_model

    @torch.inference_mode()
    def embed_frame(self, frame: np.ndarray) -> np.ndarray:
        pil = Image.fromarray(frame)
        inputs = self.processor(images=pil, return_tensors="pt").to(self.device)
        return cls_embedding(self.vit(**inputs).last_hidden_state).squeeze(0).float().cpu().numpy()

    @torch.inference_mode()
    def embed_batch(self, frames: np.ndarray, batch_size: int = 32) -> np.ndarray:
        n = frames.shape[0]
        out = np.zeros((n, self.embed_dim), dtype=np.float32)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = frames[start:end]
            pil = [Image.fromarray(batch[i]) for i in range(batch.shape[0])]
            inputs = self.processor(images=pil, return_tensors="pt").to(self.device)
            hidden = cls_embedding(self.vit(**inputs).last_hidden_state).float().cpu().numpy()
            out[start:end] = hidden
        return out
