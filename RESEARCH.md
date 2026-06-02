# Research methodology

Rigorous imitation-learning experiments for Flappy Bird × frozen ViT. This layer sits above the tutorial pipelines (`collect.py`, `live.py`) and enforces practices common in IL papers.

## Algorithms

### Behavior cloning (BC)

Standard supervised learning: map ViT `[CLS]` embeddings → flap / no-flap.

**Rigorous defaults** (`src/research/bc.py`):

- **Episode-level train/val split** — frames from the same trajectory never appear in both splits (the tutorial `train.py` splits frames randomly, which leaks future frames from the same episode into validation).
- **Class-weighted cross-entropy** — compensates for rare flap actions.
- **Label smoothing** (0.05) — reduces overconfident logits on small datasets.
- **Cosine LR schedule** + **gradient clipping** (1.0).
- **Early stopping** on validation **F1** (flap class), not accuracy.
- Metrics logged each epoch: accuracy, precision, recall, F1, flap rates.

References: Pomerleau (1989); Bagnell et al. (2006) on covariate shift limits of BC.

### DAgger

[Dataset Aggregation](https://arxiv.org/abs/1011.0686) (Ross, Gordon, Bagnell, 2011) addresses covariate shift by iteratively:

1. Rolling out the current policy mixed with the expert (`β` linear schedule from 1.0 → 0.1).
2. Labeling **visited states** with the expert action (not the executed action).
3. Aggregating all `(embedding, expert_action)` pairs and retraining BC.

Implementation: `src/research/dagger.py` — online ViT embedding during rollouts, no disk I/O between iterations.

## Evaluation protocol

All research runs end with **multi-seed rollouts** (`src/research/evaluate.py`):

| Stat | Description |
|------|-------------|
| Mean score | Pipes passed per episode |
| Std | Across episodes |
| 95% CI | Normal approximation: mean ± 1.96 × SE |
| Expert baseline | Scripted heuristic under identical seeds |

Results are written to `experiments/<name>/results.json` with per-seed breakdowns.

## Running experiments

Prerequisites: offline data (for BC) or nothing extra (DAgger collects online).

```bash
# 1. Collect + embed (BC only)
python src/collect.py --episodes 100
python src/embed.py

# 2. Rigorous BC experiment
python src/research/run.py --config configs/bc_frozen_vit.yaml

# 3. DAgger experiment (no pre-collected data needed)
python src/research/run.py --config configs/dagger_vit.yaml

# 4. Replay best checkpoint
python src/play.py --ckpt-dir experiments/bc_frozen_vit --render none
```

Outputs per experiment:

```
experiments/<name>/
  config.json          # frozen hyperparameters
  action_head.pt       # best checkpoint (play-compatible)
  train_meta.json
  train_history.json   # BC epoch metrics
  dagger_history.json  # DAgger iteration metrics (if applicable)
  results.json         # multi-seed eval + baseline comparison
```

## Config reference

YAML configs live in `configs/`. Key fields:

| Field | BC | DAgger |
|-------|----|--------|
| `val_frac` | Episode holdout fraction | — |
| `patience` | Early-stop epochs | — |
| `dagger_iterations` | — | Aggregation rounds |
| `dagger_beta_start/end` | — | Expert mixing schedule |
| `eval_seeds` | Multi-seed eval | Same |
| `eval_episodes_per_seed` | Rollouts per seed | Same |

Enable W&B by setting `no_wandb: false` and `wandb_project`.

## Comparison to tutorial pipelines

| Feature | Tutorial (`train.py`) | Research (`research/`) |
|---------|----------------------|--------------------------|
| Train/val split | Frame-level (leaky) | Episode-level |
| IL algorithm | BC only | BC + DAgger |
| Class imbalance | Unweighted | Weighted CE |
| Model selection | Val loss | Val F1 + early stop |
| Evaluation | Single run | Multi-seed + 95% CI + baseline |
| Reproducibility | CLI flags | YAML config + JSON artifacts |

## Suggested ablations

1. BC vs DAgger under fixed demo budget.
2. `val_frac` sensitivity (0.1 / 0.15 / 0.2).
3. ViT frozen vs QLoRA (extend `research/` with pixel-level DAgger).
4. Expert quality: scripted vs human demos.

## Citation skeleton

```bibtex
@misc{flappy-vit-il,
  title  = {Vision Transformer Imitation Learning on Flappy Bird},
  author = {...},
  year   = {2026},
  note   = {BC and DAgger baselines with frozen ViT-Small embeddings}
}
```
