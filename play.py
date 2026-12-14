"""Play a trained model live in a Lunar Lander window."""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO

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

    model = PPO.load(str(model_path), device="cpu")
    env = gym.make("LunarLander-v3", render_mode="human")
    try:
        observation, info = env.reset(seed=args.seed)
        terminated = False
        truncated = False
        total_reward = 0.0
        while not (terminated or truncated):
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
        print(f"Episode reward in original environment: {total_reward:.2f}")
    except KeyboardInterrupt:
        print("Stopped by user.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
