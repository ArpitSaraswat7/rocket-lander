

from __future__ import annotations

import gymnasium as gym


def configure_rocket_shape() -> None:
    from gymnasium.envs.box2d import lunar_lander

    lunar_lander.LANDER_POLY = [
        (-8, -24),
        (-8, 12),
        (0, 24),
        (8, 12),
        (8, -24),
    ]

    lunar_lander.MAIN_ENGINE_Y_LOCATION = 18


def make_rocket_env(
    render_mode: str | None = None,
    enable_wind: bool = False,
    wind_power: float = 15.0,
    turbulence_power: float = 1.5,
) -> gym.Env:
    """Create LunarLander-v3 with the optional rocket-shaped hull."""
    configure_rocket_shape()
    return gym.make(
        "LunarLander-v3",
        render_mode=render_mode,
        enable_wind=enable_wind,
        wind_power=wind_power,
        turbulence_power=turbulence_power,
    )
