"""Watch an existing LunarLander PPO model with the visual-only lunar skin."""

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
    parser.add_argument("--no-hud", action="store_true")
    parser.add_argument("--plain-background", action="store_true")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}\n"
            "Pass the path to an existing model with --model."
        )

    model = PPO.load(str(model_path), device="cpu")
    base_env = gym.make("LunarLander-v3", render_mode="rgb_array")
    env = RocketVisualWrapper(
        base_env,
        show_hud=not args.no_hud,
        space_background=not args.plain_background,
    )
    env = gym.wrappers.HumanRendering(env)

    try:
        observation, _ = env.reset(seed=args.seed)
        total_reward = 0.0
        terminated = truncated = False
        while not (terminated or truncated):
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
        print(f"Episode reward (original LunarLander reward): {total_reward:.2f}")
    except KeyboardInterrupt:
        print("Stopped by user.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
