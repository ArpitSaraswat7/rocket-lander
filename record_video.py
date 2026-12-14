"""Record one episode of a trained model as an MP4 video."""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO

ENV_ID = "LunarLander-v3"
ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment",
        choices=["baseline", "time_penalty", "reward_hack", "progress"],
        default="baseline",
    )
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    model_path = ROOT / "models" / f"{args.experiment}_ppo.zip"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Train it first.")

    video_dir = ROOT / "videos" / args.experiment
    video_dir.mkdir(parents=True, exist_ok=True)

    model = PPO.load(str(model_path), device="cpu")
    env = gym.make(ENV_ID, render_mode="rgb_array")
    env = RecordVideo(
        env,
        video_folder=str(video_dir),
        episode_trigger=lambda episode_id: episode_id == 0,
        name_prefix=f"{args.experiment}_seed_{args.seed}",
        disable_logger=True,
    )

    total_reward = 0.0
    try:
        observation, info = env.reset(seed=args.seed)
        terminated = False
        truncated = False
        while not (terminated or truncated):
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
    finally:
        env.close()

    print(f"Episode reward in original environment: {total_reward:.2f}")
    print(f"Video saved under: {video_dir}")


if __name__ == "__main__":
    main()
