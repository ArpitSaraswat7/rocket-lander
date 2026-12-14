"""Custom reward functions used in the reward-shaping experiments."""

from __future__ import annotations

import numpy as np
import gymnasium as gym


class TimePenaltyWrapper(gym.Wrapper):
    """Subtract a small fixed amount each frame to discourage unnecessary delay."""

    def __init__(self, env: gym.Env, step_cost: float = 0.02) -> None:
        super().__init__(env)
        self.step_cost = float(step_cost)

    def step(self, action):
        observation, base_reward, terminated, truncated, info = self.env.step(action)
        penalty = self.step_cost
        reward = float(base_reward) - penalty
        info = dict(info)
        info["base_reward"] = float(base_reward)
        info["time_penalty"] = -penalty
        info["custom_reward"] = reward
        return observation, reward, terminated, truncated, info


class RewardHackingWrapper(gym.Wrapper):
    """Deliberately flawed rule: reward +1 while the lander is upright and slow.

    This can make hovering more profitable than completing the landing task.
    It is intentionally included as an experiment, not as a recommended reward.
    """

    def __init__(
        self,
        env: gym.Env,
        upright_limit: float = 0.15,
        speed_limit: float = 0.5,
        bonus: float = 1.0,
    ) -> None:
        super().__init__(env)
        self.upright_limit = float(upright_limit)
        self.speed_limit = float(speed_limit)
        self.bonus = float(bonus)

    def step(self, action):
        observation, base_reward, terminated, truncated, info = self.env.step(action)
        angle = abs(float(observation[4]))
        speed = float(np.linalg.norm(observation[2:4]))
        bonus = self.bonus if angle < self.upright_limit and speed < self.speed_limit else 0.0
        reward = float(base_reward) + bonus

        info = dict(info)
        info["base_reward"] = float(base_reward)
        info["upright_slow_bonus"] = bonus
        info["custom_reward"] = reward
        return observation, reward, terminated, truncated, info


class ProgressRewardWrapper(gym.Wrapper):
    """Progress-based shaping plus a small per-frame cost.

    The potential rewards improvement between consecutive states instead of
    paying repeatedly for merely remaining in a desirable state. The potential
    is reset at the start of every episode and treated as zero at episode end.
    """

    def __init__(
        self,
        env: gym.Env,
        gamma: float = 0.99,
        step_cost: float = 0.02,
    ) -> None:
        super().__init__(env)
        self.gamma = float(gamma)
        self.step_cost = float(step_cost)
        self.previous_potential = 0.0

    @staticmethod
    def potential(observation: np.ndarray) -> float:
        x, y, vx, vy, angle, angular_velocity, left_leg, right_leg = observation

        distance_to_pad = float(np.hypot(x, y))
        speed = float(np.hypot(vx, vy))
        tilt = abs(float(angle))
        spin = abs(float(angular_velocity))
        grounded_legs = float(left_leg + right_leg)

        # Small, interpretable terms: distance, movement, tilt, spin and leg contact.
        return float(
            -0.8 * distance_to_pad
            -0.5 * speed
            -0.7 * tilt
            -0.1 * spin
            +0.5 * grounded_legs
        )

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.previous_potential = self.potential(observation)
        return observation, info

    def step(self, action):
        observation, base_reward, terminated, truncated, info = self.env.step(action)

        # A terminal state's potential is set to zero, as in potential-based shaping.
        next_potential = 0.0 if (terminated or truncated) else self.potential(observation)
        progress_bonus = self.gamma * next_potential - self.previous_potential
        self.previous_potential = next_potential

        time_penalty = self.step_cost
        reward = float(base_reward) + progress_bonus - time_penalty

        info = dict(info)
        info["base_reward"] = float(base_reward)
        info["progress_bonus"] = float(progress_bonus)
        info["time_penalty"] = -time_penalty
        info["custom_reward"] = reward
        return observation, reward, terminated, truncated, info
