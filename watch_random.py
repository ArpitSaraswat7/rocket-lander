"""Watch an untrained agent take random actions in LunarLander-v3."""

import gymnasium as gym

ENV_ID = "LunarLander-v3"


def main() -> None:
    env = gym.make(ENV_ID, render_mode="human")
    try:
        observation, info = env.reset(seed=42)
        episode = 1
        total_reward = 0.0
        print("Random agent started. Close the game window to stop it.")

        while episode <= 3:
            action = env.action_space.sample()
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)

            if terminated or truncated:
                print(f"Episode {episode}: reward={total_reward:.2f}")
                episode += 1
                total_reward = 0.0
                if episode <= 3:
                    observation, info = env.reset()
    except KeyboardInterrupt:
        print("Stopped by user.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
