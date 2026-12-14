"""Check that Gymnasium, Box2D and Stable-Baselines3 are installed correctly."""

import gymnasium as gym
import stable_baselines3
import torch
from stable_baselines3 import PPO

ENV_ID = "LunarLander-v3"


def main() -> None:
    print(f"Gymnasium: {gym.__version__}")
    print(f"Stable-Baselines3: {stable_baselines3.__version__}")
    print(f"PyTorch: {torch.__version__}")
    print(f"PyTorch device available: {'CUDA' if torch.cuda.is_available() else 'CPU'}")

    env = gym.make(ENV_ID)
    try:
        observation, info = env.reset(seed=42)
        print(f"Environment: {ENV_ID}")
        print(f"Observation shape: {observation.shape}")
        print(f"Action space: {env.action_space}")
        print(f"First observation: {observation}")

        action = env.action_space.sample()
        next_observation, reward, terminated, truncated, info = env.step(action)
        print(f"One test step: reward={reward:.3f}, action={action}")
        print(f"Next observation shape: {next_observation.shape}")
        print(f"Episode ended: {terminated or truncated}")

        assert observation.shape == (8,), "Expected 8 observations from LunarLander-v3."
        assert env.action_space.n == 4, "Expected 4 discrete actions."
        assert isinstance(PPO, type), "Could not import PPO correctly."
        print("\nSUCCESS: Gymnasium + Box2D + Stable-Baselines3 are working.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
