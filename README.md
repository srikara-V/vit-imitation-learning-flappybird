# Flappy Bird × ViT (imitation learning)

Behavior cloning on [flappy-bird-gymnasium](https://github.com/markub3327/flappy-bird-gymnasium): freeze **ViT-Small**, train a small **action head** (cross-entropy: flap vs no-op). Two pipelines:

| | **Offline** | **Live** |
|---|-------------|----------|
| Flow | collect → embed → train → play | expert plays + train in one loop |
| Script | `collect.py`, `embed.py`, `train.py` | `live.py` |
| Checkpoints | `checkpoints/offline/` | `checkpoints/live/` |
| Tag | `"pipeline": "offline"` | `"pipeline": "live"` |

Optional **QLoRA** (offline only) adapts the ViT on pixels end-to-end.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

QLoRA training and inference additionally need `bitsandbytes` and a CUDA GPU:

```bash
pip install -r requirements-qlora.txt
```

## Live imitation (online)

Expert demos and gradient updates happen in the same env loop — no `.npz` files, no separate embed pass:

```bash
# Scripted expert, train online, then eval the learned policy
python src/live.py --expert-episodes 20 --eval-episodes 5

# Human expert (Space=flap, Q=quit)
python src/live.py --mode human --expert-episodes 10

# Replay the live checkpoint
python src/play.py --ckpt-dir checkpoints/live
```

Each expert frame is ViT-embedded on the fly and pushed into a replay buffer; the action head gets SGD updates every few steps.

## Offline pipeline (batch)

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

Data lands in `data/raw/` and `data/embed/`; checkpoints go to `checkpoints/offline/`.

## QLoRA (offline, optional)

Train end-to-end on pixels instead of precomputed embeddings:

```bash
python src/train.py --mode qlora --no-wandb
python src/play.py
```

## Layout

| Path | Role |
|------|------|
| `src/live.py` | **Live** imitation: online embed + train while expert plays |
| `src/collect.py` | **Offline** — record RGB frames + discrete actions |
| `src/embed.py` | **Offline** — frozen ViT → `[CLS]` vectors |
| `src/train.py` | **Offline** — action head or QLoRA fine-tuning |
| `src/play.py` | Run a trained checkpoint (`--ckpt-dir` selects offline vs live) |
| `src/model.py` | Shared action head + CLS helper |
