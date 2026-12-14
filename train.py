"""Train PPO on LunarLander-v3 with different reward experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from reward_wrappers import ProgressRewardWrapper, RewardHackingWrapper, TimePenaltyWrapper

ENV_ID = "LunarLander-v3"
ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
LOG_DIR = ROOT / "logs"


def build_env(experiment: str) -> gym.Env:
    env = gym.make(ENV_ID)

    if experiment == "time_penalty":
        env = TimePenaltyWrapper(env, step_cost=0.02)
    elif experiment == "reward_hack":
        env = RewardHackingWrapper(env, bonus=1.0)
    elif experiment == "progress":
        env = ProgressRewardWrapper(env, gamma=0.99, step_cost=0.02)
    elif experiment != "baseline":
        env.close()
        raise ValueError(f"Unknown experiment: {experiment}")

    return Monitor(env)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO on LunarLander-v3")
    parser.add_argument(
        "--experiment",
        choices=["baseline", "time_penalty", "reward_hack", "progress"],
        default="baseline",
        help="Which reward design to train with.",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=200_000,
        help="Number of environment steps (frames) to train for.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue training from an existing model for this experiment.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / f"{args.experiment}_ppo"
    log_path = LOG_DIR / args.experiment
    log_path.mkdir(parents=True, exist_ok=True)

    env = build_env(args.experiment)
    try:
        env.reset(seed=args.seed)
        env.action_space.seed(args.seed)

        if args.resume:
            if not model_path.with_suffix(".zip").exists():
                raise FileNotFoundError(
                    f"No saved model found at {model_path.with_suffix('.zip')}. "
                    "Run training once without --resume first."
                )
            model = PPO.load(str(model_path), env=env, device="cpu")
            model.tensorboard_log = str(log_path)
            print(f"Continuing {args.experiment} from {model_path}.zip")
        else:
            model = PPO(
                policy="MlpPolicy",
                env=env,
                learning_rate=3e-4,
                n_steps=2048,
                batch_size=64,
                gamma=0.99,
                policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]}},
                verbose=1,
                tensorboard_log=str(log_path),
                seed=args.seed,
                device="cpu",
            )

        print(f"Experiment: {args.experiment}")
        print(f"Training timesteps: {args.timesteps:,}")
        print("Device: CPU")
        model.learn(
            total_timesteps=args.timesteps,
            tb_log_name=args.experiment,
            reset_num_timesteps=not args.resume,
        )
        model.save(str(model_path))
        print(f"\nSaved model: {model_path}.zip")
        print("Next: evaluate it with `python evaluate.py --experiment " + args.experiment + "`")
    finally:
        env.close()


if __name__ == "__main__":
    main()
