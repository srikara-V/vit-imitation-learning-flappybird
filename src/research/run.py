#!/usr/bin/env python3
"""
Run a rigorous research experiment from a YAML config.

Methods:
  bc     — episode-level train/val BC with class weights, cosine LR, early stopping
  dagger — Dataset Aggregation (Ross et al., 2011) with frozen ViT embeddings

Example:
  python src/research/run.py --config configs/bc_frozen_vit.yaml
  python src/research/run.py --config configs/dagger_vit.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

# Allow imports from src/ when invoked as a script.
_SRC = Path(__file__).resolve().parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from common import set_seed  # noqa: E402
from research.bc import train_bc  # noqa: E402
from research.config import ExperimentConfig  # noqa: E402
from research.dagger import run_dagger  # noqa: E402
from research.evaluate import evaluate_checkpoint, evaluate_expert_baseline  # noqa: E402


def _maybe_wandb(cfg: ExperimentConfig):
    if cfg.no_wandb:
        return None
    import wandb

    name = cfg.wandb_run_name or f"{cfg.method}-{cfg.name}-{cfg.seed}"
    return wandb.init(project=cfg.wandb_project, config=cfg.to_dict(), name=name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rigorous IL experiment runner")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    cfg = ExperimentConfig.from_yaml(args.config).resolve_paths()
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")

    device = torch.device(
        cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    set_seed(cfg.seed)
    wb = _maybe_wandb(cfg)

    print(f"experiment: {cfg.name}  method: {cfg.method}  device: {device}")
    started = datetime.now(timezone.utc).isoformat()

    if cfg.method == "bc":
        result = train_bc(
            embed_dir=Path(cfg.embed_dir),
            out_dir=out_dir,
            vit_model=cfg.vit_model,
            seed=cfg.seed,
            device=device,
            epochs=cfg.epochs,
            batch_size=cfg.batch_size,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            val_frac=cfg.val_frac,
            hidden_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
            label_smoothing=cfg.label_smoothing,
            grad_clip=cfg.grad_clip,
            patience=cfg.patience,
            use_class_weights=cfg.class_weights,
            wandb_run=wb,
            pipeline="research",
            method="bc",
        )
        train_summary = {
            "best_epoch": result.best_epoch,
            "best_val_f1": result.best_val_f1,
            "train_frames": result.train_size,
            "val_frames": result.val_size,
        }
    elif cfg.method == "dagger":
        result = run_dagger(
            out_dir=out_dir,
            vit_model=cfg.vit_model,
            seed=cfg.seed,
            device=device,
            iterations=cfg.dagger_iterations,
            beta_start=cfg.dagger_beta_start,
            beta_end=cfg.dagger_beta_end,
            initial_expert_episodes=cfg.dagger_initial_expert_episodes,
            rollout_episodes=cfg.dagger_rollout_episodes,
            max_steps=cfg.max_steps,
            epochs_per_iter=cfg.epochs_per_iter,
            batch_size=cfg.batch_size,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            hidden_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
            label_smoothing=cfg.label_smoothing,
            grad_clip=cfg.grad_clip,
            use_class_weights=cfg.class_weights,
            wandb_run=wb,
        )
        train_summary = {
            "dagger_iterations": len(result.iterations),
            "final_dataset_size": result.final_dataset_size,
        }
    else:
        raise SystemExit(f"Unknown method: {cfg.method}")

    eval_reports = {}
    if not args.skip_eval:
        print("\n=== multi-seed evaluation ===")
        if cfg.eval_baseline:
            print("expert baseline:")
            baseline = evaluate_expert_baseline(
                eval_seeds=cfg.eval_seeds,
                n_episodes=cfg.eval_episodes_per_seed,
                max_steps=cfg.max_steps,
            )
            eval_reports["expert_baseline"] = baseline.to_dict()
            print(
                f"  aggregate: {baseline.aggregate.mean_score:.1f} "
                f"[{baseline.aggregate.ci95_low:.1f}, {baseline.aggregate.ci95_high:.1f}]"
            )

        print(f"learned policy ({cfg.method}):")
        learned = evaluate_checkpoint(
            out_dir,
            eval_seeds=cfg.eval_seeds,
            n_episodes=cfg.eval_episodes_per_seed,
            max_steps=cfg.max_steps,
            device=device,
        )
        eval_reports["learned"] = learned.to_dict()

    report = {
        "name": cfg.name,
        "method": cfg.method,
        "seed": cfg.seed,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "train": train_summary,
        "evaluation": eval_reports,
        "out_dir": str(out_dir),
    }
    report_path = out_dir / "results.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {report_path}")

    if wb is not None:
        if eval_reports.get("learned"):
            agg = eval_reports["learned"]["aggregate"]
            wb.summary["eval/mean_score"] = agg["mean_score"]
            wb.summary["eval/ci95_low"] = agg["ci95_low"]
            wb.summary["eval/ci95_high"] = agg["ci95_high"]
        wb.finish()


if __name__ == "__main__":
    main()
