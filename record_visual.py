"""Record one episode of an existing PPO model using the visual-only rocket skin."""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO

from rocket_visuals import RocketVisualWrapper

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="models/baseline_ppo.zip",
        help="Path to an existing PPO .zip model, relative to this project folder or absolute.",
    )
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output", default="videos/visual_rocket")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}\n"
            "Pass the path to an existing model with --model."
        )

    output_dir = Path(args.output)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    model = PPO.load(str(model_path), device="cpu")
    base_env = gym.make("LunarLander-v3", render_mode="rgb_array")
    env = RocketVisualWrapper(base_env, show_hud=True, space_background=True)
    env = gym.wrappers.RecordVideo(
        env,
        video_folder=str(output_dir),
        episode_trigger=lambda episode_id: episode_id == 0,
        name_prefix="lunar_explorer_ai_landing",
        disable_logger=True,
    )

    total_reward = 0.0
    try:
        observation, _ = env.reset(seed=args.seed)
        terminated = truncated = False
        while not (terminated or truncated):
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
    finally:
        env.close()

    print(f"Episode reward (original LunarLander reward): {total_reward:.2f}")
    print(f"Video saved in: {output_dir}")


if __name__ == "__main__":
    main()
