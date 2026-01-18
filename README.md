# Flappy Bird × ViT (imitation learning)

Behavior cloning on [flappy-bird-gymnasium](https://github.com/markub3327/flappy-bird-gymnasium): record RGB + actions, freeze **ViT-Small**, embed offline, train a small **action head** (cross-entropy: flap vs no-op). Optional **QLoRA** adapts the ViT on pixels.

## Setup (use the `env` virtual environment)

From the **repository root** (this folder):

**Windows (PowerShell)**

```powershell
.\env\Scripts\Activate.ps1
pip install -U pip
pip install -r requirements.txt
```

**Windows (cmd)**

```bat
env\Scripts\activate.bat
pip install -U pip
pip install -r requirements.txt
```

Log in to Weights & Biases if you use default logging: `wandb login`. Use `--no-wandb` on `train.py` to skip it.

**QLoRA** needs CUDA and `bitsandbytes` (often awkward on Windows). If that fails, use the default **head** pipeline only.

Run all commands below from the **repo root**. Scripts live in `src/`; Python resolves `common` / `model` because the script directory is on `sys.path`.

## Pipeline

| Step | Command | Role |
|------|---------|------|
| 1 | `python src/collect.py` | Episodes → `data/raw/ep_*.npz` (`frames`, `actions`). |
| 2 | `python src/embed.py` | Frozen ViT → `data/embed/`. |
| 3 | `python src/train.py` | **head**: embedding → MLP. **qlora**: 4-bit ViT + LoRA + linear. |
| 4 | `python src/play.py` | Frame → ViT → action. |

### Quick run (scripted expert)

```powershell
python src/collect.py --episodes 40 --mode scripted
python src/embed.py
python src/train.py --epochs 25 --no-wandb
python src/play.py --render none --episodes 3
```

(`collect.py` defaults to `data/raw`, `embed.py` to `data/raw` → `data/embed`, `train.py` checkpoints to `checkpoints/`. Override with `--out`, `--raw-dir`, `--out-dir`, `--embed-dir`, `--ckpt-dir` as needed.)

`--render human` opens an OpenCV window (slower).

### Human demos

```powershell
python src/collect.py --mode human --episodes 10 --out data/raw_human
```

Then point `embed.py` / `train.py` at that folder.

### QLoRA (optional)

```powershell
python src/train.py --mode qlora --raw-dir data/raw --epochs 5 --batch-size 4
python src/play.py
```

## Layout

```
├── env/                 # virtual environment (gitignored)
├── data/                # gitignored — raw + embeddings
├── checkpoints/         # gitignored — trained weights
├── requirements.txt
├── README.md
└── src/
    ├── collect.py
    ├── embed.py
    ├── train.py
    ├── play.py
    ├── model.py
    └── common.py
```

## Notes

- Default ViT: `WinKawaks/vit-small-patch16-224`. Embeddings use the **[CLS]** token.
- **Expert data**: default **scripted** policy on 12-d state; **human** = keyboard (Space / Q).

## License

Example code as-is for learning. Respect licenses of dependencies and the Hugging Face model card.
