"""Evaluate a saved policy on the ORIGINAL LunarLander reward over 10 episodes."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import gymnasium as gym
import numpy as np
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
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args()

    model_path = ROOT / "models" / f"{args.experiment}_ppo.zip"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Train it first.")

    model = PPO.load(str(model_path), device="cpu")
    env = gym.make(ENV_ID)  # Intentionally no custom reward wrapper during evaluation.
    scores: list[float] = []
    rows: list[dict[str, float | int | bool]] = []

    try:
        for episode in range(args.episodes):
            observation, info = env.reset(seed=args.seed + episode)
            total_reward = 0.0
            terminated = False
            truncated = False

            while not (terminated or truncated):
                action, _ = model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)

            solved = total_reward >= 200.0
            scores.append(total_reward)
            rows.append(
                {
                    "episode": episode + 1,
                    "original_environment_reward": round(total_reward, 3),
                    "solved_200_or_more": solved,
                }
            )
            print(
                f"Episode {episode + 1:02d}: score={total_reward:8.2f} "
                f"| solved (>=200): {'YES' if solved else 'no'}"
            )

        mean_score = float(np.mean(scores))
        std_score = float(np.std(scores))
        solved_count = sum(score >= 200.0 for score in scores)
        print("\n===== EVALUATION SUMMARY (original reward) =====")
        print(f"Episodes: {args.episodes}")
        print(f"Mean score: {mean_score:.2f}")
        print(f"Standard deviation: {std_score:.2f}")
        print(f"Episodes scoring >= 200: {solved_count}/{args.episodes}")

        results_dir = ROOT / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        output_path = results_dir / f"{args.experiment}_evaluation.csv"
        with output_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved episode results: {output_path}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
