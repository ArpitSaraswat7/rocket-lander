"""Check that the visual wrapper leaves LunarLander transitions unchanged.

Run from the project root with the project's virtual environment activated:
    python verify_visual_only.py

This compares a stock environment and the custom-skin environment using the
same seed and action sequence. It also calls render() on both at every step.
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym

from rocket_visuals import RocketVisualWrapper


def main() -> None:
    seed = 41
    rng = np.random.default_rng(2026)

    plain = gym.make("LunarLander-v3", render_mode="rgb_array")
    skinned_base = gym.make("LunarLander-v3", render_mode="rgb_array")
    skinned = RocketVisualWrapper(skinned_base)

    try:
        obs_plain, _ = plain.reset(seed=seed)
        obs_skinned, _ = skinned.reset(seed=seed)
        np.testing.assert_allclose(obs_plain, obs_skinned, rtol=0, atol=0)

        for step_number in range(250):
            action = int(rng.integers(0, plain.action_space.n))

            plain_result = plain.step(action)
            skinned_result = skinned.step(action)

            obs_a, reward_a, terminated_a, truncated_a, _ = plain_result
            obs_b, reward_b, terminated_b, truncated_b, _ = skinned_result

            np.testing.assert_allclose(obs_a, obs_b, rtol=0, atol=0)
            if reward_a != reward_b:
                raise AssertionError(f"Reward differs at step {step_number}")
            if (terminated_a, truncated_a) != (terminated_b, truncated_b):
                raise AssertionError(f"Episode flags differ at step {step_number}")

            # Render both environments so the check also covers the custom
            # render path, not only the wrapper's step forwarding.
            plain_frame = plain.render()
            skin_frame = skinned.render()
            if plain_frame.shape != skin_frame.shape:
                raise AssertionError("Rendered frame dimensions differ")

            if terminated_a or truncated_a:
                break

        print("PASS: observations, rewards and episode flags are unchanged.")
        print("PASS: the visual wrapper only changes the rendered appearance.")
        print("No model retraining is required for this visual-only redesign.")
    finally:
        plain.close()
        skinned.close()


if __name__ == "__main__":
    main()
