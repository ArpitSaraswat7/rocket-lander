"""Evaluate the best saved accuracy-training checkpoint on fresh episodes."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

from rocket_physics import make_rocket_env

ROOT = Path(__file__).resolve().parent
ENV_ID = "LunarLander-v3"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1_000)
    parser.add_argument("--rocket-shape", action="store_true")
    parser.add_argument("--wind", action="store_true")
    args = parser.parse_args()

    profile = "rocket_shape" if args.rocket_shape else "accurate"
    if args.wind:
        profile += "_wind"

    model_path = ROOT / "models" / profile / "best_model.zip"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Best model not found: {model_path}. Run train_accurate.py first; "
            "EvalCallback creates best_model.zip after the first evaluation."
        )

    model = PPO.load(str(model_path), device="cpu")
    if args.rocket_shape:
        env = make_rocket_env(enable_wind=args.wind)
    else:
        env = gym.make(ENV_ID, enable_wind=args.wind)

    rows: list[dict[str, int | float | bool]] = []
    scores: list[float] = []
    touchdown_count = 0
    try:
        for episode in range(args.episodes):
            obs, _ = env.reset(seed=args.seed + episode)
            total_reward = 0.0
            terminated = False
            truncated = False

            while not (terminated or truncated):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(action)
                total_reward += float(reward)

            # Extra project metric, NOT Gymnasium's official 200-point criterion.
            # Observation velocity values are environment-scaled state values.
            both_legs = bool(obs[6] >= 0.5 and obs[7] >= 0.5)
            centered = bool(abs(float(obs[0])) <= 0.20)
            upright = bool(abs(float(obs[4])) <= 0.15)
            slow = bool(np.linalg.norm(obs[2:4]) <= 0.20)
            stable_touchdown = bool(
                terminated and not truncated and both_legs and centered and upright and slow
            )
            solved_200 = total_reward >= 200.0
            scores.append(total_reward)
            touchdown_count += int(stable_touchdown)

            rows.append(
                {
                    "episode": episode + 1,
                    "reward": round(total_reward, 3),
                    "solved_reward_ge_200": solved_200,
                    "stable_touchdown_project_metric": stable_touchdown,
                    "both_legs": both_legs,
                    "centered": centered,
                    "upright": upright,
                    "slow": slow,
                }
            )
            print(
                f"Episode {episode + 1:02d}: reward={total_reward:8.2f} "
                f"| >=200={'YES' if solved_200 else 'no'} "
                f"| stable touchdown={'YES' if stable_touchdown else 'no'}"
            )

        print("\n===== EVALUATION SUMMARY =====")
        print(f"Episodes: {args.episodes}")
        print(f"Mean reward: {float(np.mean(scores)):.2f}")
        print(f"Median reward: {float(np.median(scores)):.2f}")
        print(f"Std deviation: {float(np.std(scores)):.2f}")
        print(f"Reward >= 200: {sum(x >= 200 for x in scores)}/{args.episodes}")
        print(f"Stable touchdowns (project metric): {touchdown_count}/{args.episodes}")

        results_dir = ROOT / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        csv_path = results_dir / f"{profile}_evaluation.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Episode data saved to: {csv_path}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
