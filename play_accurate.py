"""Watch the best accuracy-training model in a live Gymnasium window."""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO

from rocket_physics import make_rocket_env

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rocket-shape", action="store_true")
    parser.add_argument("--wind", action="store_true")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    profile = "rocket_shape" if args.rocket_shape else "accurate"
    if args.wind:
        profile += "_wind"
    model_path = ROOT / "models" / profile / "best_model.zip"
    if not model_path.exists():
        raise FileNotFoundError(f"Train and evaluate first. Missing: {model_path}")

    model = PPO.load(str(model_path), device="cpu")
    if args.rocket_shape:
        env = make_rocket_env(render_mode="human", enable_wind=args.wind)
    else:
        env = gym.make("LunarLander-v3", render_mode="human", enable_wind=args.wind)

    try:
        obs, _ = env.reset(seed=args.seed)
        total_reward = 0.0
        terminated = truncated = False
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
        print(f"Episode reward: {total_reward:.2f}")
        print(f"Final observation: {obs}")
    except KeyboardInterrupt:
        print("Stopped by user.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
