

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

from rocket_physics import make_rocket_env

ROOT = Path(__file__).resolve().parent
ENV_ID = "LunarLander-v3"
N_ENVS = 4  # conservative starting point for a laptop


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a more carefully evaluated Lunar Lander PPO agent")
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rocket-shape", action="store_true", help="Train with the custom rocket-shaped hull")
    parser.add_argument("--wind", action="store_true", help="Train with Gymnasium's wind and turbulence enabled")
    parser.add_argument("--resume", action="store_true", help="Continue from this profile's best_model.zip")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    profile = "rocket_shape" if args.rocket_shape else "accurate"
    if args.wind:
        profile += "_wind"

    model_dir = ROOT / "models" / profile
    checkpoint_dir = model_dir / "checkpoints"
    log_dir = ROOT / "logs" / profile
    eval_log_dir = log_dir / "evaluations"
    for directory in (model_dir, checkpoint_dir, log_dir, eval_log_dir):
        directory.mkdir(parents=True, exist_ok=True)

    # make_vec_env gives the training agent 4 independent environments.
    # They use the same dynamics/reward definition but different random seeds.
    env_factory = make_rocket_env if args.rocket_shape else ENV_ID
    env_kwargs = {"enable_wind": args.wind}
    train_env = make_vec_env(
        env_factory,
        n_envs=N_ENVS,
        seed=args.seed,
        env_kwargs=env_kwargs,
    )

    # Separate, unwrapped evaluation environment: score the real Gymnasium reward.
    if args.rocket_shape:
        eval_base = make_rocket_env(enable_wind=args.wind)
    else:
        eval_base = gym.make(ENV_ID, enable_wind=args.wind)
    eval_env = Monitor(eval_base)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(model_dir),
        log_path=str(eval_log_dir),
        eval_freq=max(25_000 // N_ENVS, 1),
        n_eval_episodes=10,
        deterministic=True,
        render=False,
        verbose=1,
    )
    checkpoint_callback = CheckpointCallback(
        save_freq=max(100_000 // N_ENVS, 1),
        save_path=str(checkpoint_dir),
        name_prefix="ppo_lander",
        verbose=1,
    )
    callbacks = CallbackList([eval_callback, checkpoint_callback])

    try:
        if args.resume:
            resume_path = model_dir / "best_model.zip"
            if not resume_path.exists():
                raise FileNotFoundError(
                    f"Cannot resume: {resume_path} does not exist. Train this profile once first."
                )
            model = PPO.load(str(resume_path), env=train_env, device="cpu")
            model.tensorboard_log = str(log_dir)
            print(f"Resuming from {resume_path}")
        else:
            model = PPO(
                "MlpPolicy",
                train_env,
                learning_rate=3e-4,
                n_steps=1024,
                batch_size=64,
                n_epochs=4,
                gamma=0.999,
                gae_lambda=0.98,
                ent_coef=0.01,
                policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]}},
                verbose=1,
                tensorboard_log=str(log_dir),
                seed=args.seed,
                device="cpu",
            )

        print(f"Profile: {profile}")
        print(f"Training timesteps requested: {args.timesteps:,}")
        print(f"Vectorized environments: {N_ENVS}")
        model.learn(
            total_timesteps=args.timesteps,
            callback=callbacks,
            tb_log_name=profile,
            reset_num_timesteps=not args.resume,
        )
        final_path = model_dir / "final_model"
        model.save(str(final_path))
        print(f"Final model saved to: {final_path}.zip")
        print(f"Best evaluated model (when available): {model_dir / 'best_model.zip'}")
    finally:
        train_env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
