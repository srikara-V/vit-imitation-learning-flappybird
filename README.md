# Flappy Bird × ViT (imitation learning)

Behavior cloning on [flappy-bird-gymnasium](https://github.com/markub3327/flappy-bird-gymnasium): freeze **ViT-Small**, train a small **action head** (cross-entropy: flap vs no-op).

Three tiers:

| Tier | Purpose | Entry |
|------|---------|-------|
| **Tutorial** | Quick offline / live pipelines | `collect.py`, `live.py`, `train.py` |
| **Research** | Rigorous BC + DAgger, multi-seed eval | [`RESEARCH.md`](RESEARCH.md), `src/research/run.py` |

Optional **QLoRA** (tutorial offline only) adapts the ViT on pixels end-to-end.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

QLoRA training and inference additionally need `bitsandbytes` and a CUDA GPU:

```bash
pip install -r requirements-qlora.txt
```

## Research experiments (rigorous)

Episode-level splits, class-weighted BC, DAgger, multi-seed evaluation with 95% CIs. See **[RESEARCH.md](RESEARCH.md)** for methodology.

```bash
# Prepare embeddings (BC only)
python src/collect.py --episodes 100
python src/embed.py

# Behavior cloning with early stopping on val F1
python src/research/run.py --config configs/bc_frozen_vit.yaml

# DAgger (collects expert data online — no pre-embed step)
python src/research/run.py --config configs/dagger_vit.yaml

# Results → experiments/<name>/results.json
python src/play.py --ckpt-dir experiments/bc_frozen_vit --render none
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
| `RESEARCH.md` | Methodology, eval protocol, ablation ideas |
| `configs/*.yaml` | Reproducible experiment configs |
| `src/research/run.py` | **Research** — BC / DAgger experiment runner |
| `src/live.py` | **Tutorial live** — online embed + train |
| `src/collect.py` | **Tutorial offline** — record RGB frames + actions |
| `src/embed.py` | **Tutorial offline** — frozen ViT → `[CLS]` vectors |
| `src/train.py` | **Tutorial offline** — action head or QLoRA |
| `src/play.py` | Run any checkpoint (`--ckpt-dir`) |
| `src/model.py` | Shared action head + CLS helper |
