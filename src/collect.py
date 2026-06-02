#!/usr/bin/env python3
"""
Record Flappy Bird trajectories: RGB frames + discrete actions (0=no-op, 1=flap).

Default source is a lightweight scripted policy on the 12-d state features.
Use --mode human for keyboard control (Space = flap); requires a GUI and OpenCV.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import default_data_dir, make_flappy_env, rgb_frame


def scripted_action(obs: np.ndarray) -> int:
    """
    Heuristic expert: flap when the bird sits below the next gap center while the
    next pipe is approaching, or when falling quickly near a pipe.
    obs layout (normalized): 3 pipes x (x, top_y, bottom_y) + player y, vy, rot.
    """
    next_x = float(obs[3])
    top = float(obs[4])
    bottom = float(obs[5])
    py = float(obs[9])
    vy = float(obs[10])
    gap_mid = 0.5 * (top + bottom)

    if next_x < 0.35 and py > gap_mid + 0.02:
        return 1
    if next_x < 0.5 and vy > 0.35 and py > gap_mid - 0.05:
        return 1
    if py > 0.82:
        return 1
    return 0


def human_action(frame: np.ndarray, env_dt_ms: int) -> int:
    import cv2

    cv2.imshow("FlappyBird (Space=flap, Q=quit)", frame[:, :, ::-1])
    key = cv2.waitKey(max(1, env_dt_ms)) & 0xFF
    if key in (ord("q"), ord("Q"), 27):
        raise KeyboardInterrupt
    return 1 if key in (ord(" "),) else 0


def run_episode(
    env,
    mode: str,
    max_steps: int,
) -> tuple[list[np.ndarray], list[int]]:
    frames: list[np.ndarray] = []
    actions: list[int] = []

    obs, _ = env.reset()
    frame = np.asarray(rgb_frame(env), dtype=np.uint8)

    for _ in range(max_steps):
        if mode == "human":
            action = human_action(frame, env_dt_ms=15)
        else:
            action = scripted_action(obs)

        frames.append(frame.copy())
        actions.append(int(action))

        obs, _reward, terminated, truncated, _info = env.step(action)
        frame = np.asarray(rgb_frame(env), dtype=np.uint8)
        if terminated or truncated:
            break

    return frames, actions


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Flappy Bird (frames + actions)")
    parser.add_argument("--out", type=Path, default=None, help="Output directory for .npz episodes")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=10_000)
    parser.add_argument(
        "--mode",
        choices=("scripted", "human"),
        default="scripted",
        help="scripted=reproducible heuristic; human=keyboard (Space/Q)",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out_dir = args.out or (default_data_dir() / "raw")
    out_dir.mkdir(parents=True, exist_ok=True)

    env = make_flappy_env(render_mode="rgb_array", use_lidar=False)

    manifest: list[dict] = []
    total_frames = 0
    total_flaps = 0
    for ep in range(args.episodes):
        env.reset(seed=args.seed + ep)
        frames, actions = run_episode(env, args.mode, args.max_steps)
        if not frames:
            continue
        total_frames += len(frames)
        total_flaps += int(np.sum(actions))
        fpath = out_dir / f"ep_{ep:05d}.npz"
        np.savez_compressed(
            fpath,
            frames=np.stack(frames, axis=0),
            actions=np.asarray(actions, dtype=np.int64),
        )
        manifest.append(
            {
                "file": fpath.name,
                "length": len(frames),
                "mode": args.mode,
            }
        )
        print(f"saved {fpath.name} ({len(frames)} steps)")

    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump({"episodes": manifest, "seed": args.seed}, f, indent=2)

    if manifest:
        flap_frac = total_flaps / max(1, total_frames)
        print(
            f"done: {len(manifest)} episodes, {total_frames} frames, "
            f"flap rate {100 * flap_frac:.1f}%"
        )

    env.close()
    if args.mode == "human":
        try:
            import cv2

            cv2.destroyAllWindows()
        except Exception:
            pass


if __name__ == "__main__":
    main()
