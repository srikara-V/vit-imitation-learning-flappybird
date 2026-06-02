# Flappy Bird × ViT (imitation learning)

Behavior cloning on [flappy-bird-gymnasium](https://github.com/markub3327/flappy-bird-gymnasium): record RGB + actions, freeze **ViT-Small**, embed offline, train a small **action head** (cross-entropy: flap vs no-op). Optional **QLoRA** adapts the ViT on pixels.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

QLoRA training and inference additionally need `bitsandbytes` and a CUDA GPU:

```bash
pip install -r requirements-qlora.txt
```

## Pipeline (default: frozen ViT + action head)

```bash
# 1. Record trajectories (scripted heuristic or --mode human)
python src/collect.py --episodes 50

# 2. Offline ViT embeddings
python src/embed.py

# 3. Train the action head
python src/train.py --mode head --no-wandb

# 4. Watch the agent play
python src/play.py --episodes 5
```

Data lands in `data/raw/` and `data/embed/`; checkpoints go to `checkpoints/`.

## QLoRA (optional)

Train end-to-end on pixels instead of precomputed embeddings:

```bash
python src/train.py --mode qlora --no-wandb
python src/play.py
```

## Layout

| Path | Role |
|------|------|
| `src/collect.py` | Record RGB frames + discrete actions |
| `src/embed.py` | Frozen ViT → `[CLS]` vectors |
| `src/train.py` | Action head or QLoRA fine-tuning |
| `src/play.py` | Run a trained checkpoint in the env |
| `src/model.py` | Shared action head + CLS helper |
