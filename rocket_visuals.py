"""Visual-only lunar lander skin for Gymnasium LunarLander-v3.

This wrapper changes only the returned RGB frame. It temporarily hides the
built-in lander/leg drawings, then draws a more polished lunar lander at the
same Box2D body's position and angle. Collision fixtures, joints, mass,
forces, observations, rewards, and the action space are untouched.
"""

from __future__ import annotations

import math
import random
from typing import Any

import gymnasium as gym
import numpy as np


class RocketVisualWrapper(gym.Wrapper):
    """Replace only the visual rendering of LunarLander-v3 with a custom skin.

    Wrap an environment created with ``render_mode="rgb_array"``.
    It can then be displayed with ``gym.wrappers.HumanRendering`` or recorded
    with ``gym.wrappers.RecordVideo``.
    """

    def __init__(self, env: gym.Env, *, show_hud: bool = True, space_background: bool = True):
        super().__init__(env)
        if getattr(env, "render_mode", None) != "rgb_array":
            raise ValueError(
                "RocketVisualWrapper needs an environment created with "
                "render_mode='rgb_array'."
            )
        self.show_hud = show_hud
        self.space_background = space_background
        self.last_action: int | None = None

    def reset(self, **kwargs: Any):
        self.last_action = None
        result = self.env.reset(**kwargs)
        self.unwrapped.last_action_visual = None
        return result

    def step(self, action: Any):
        # LunarLander-v3 in this project uses Discrete(4).
        try:
            self.last_action = int(np.asarray(action).item())
        except (TypeError, ValueError):
            self.last_action = None
        # This attribute is read only by the decorative renderer below.
        self.unwrapped.last_action_visual = self.last_action
        return self.env.step(action)

    def render(self) -> np.ndarray:
        base = self.unwrapped
        original_drawlist = getattr(base, "drawlist", None)
        if original_drawlist is None:
            raise RuntimeError(
                "The base environment does not expose LunarLander's drawlist. "
                "Check that this wrapper is being used with LunarLander-v3."
            )

        # This changes only what the renderer draws for this one frame.
        # Physics bodies and fixtures remain in the Box2D world untouched.
        base.drawlist = []
        try:
            frame = self.env.render()
        finally:
            base.drawlist = original_drawlist

        if frame is None:
            raise RuntimeError("The base RGB renderer returned no frame.")

        return self._compose_frame(np.asarray(frame).copy(), base)

    def _compose_frame(self, frame: np.ndarray, base: Any) -> np.ndarray:
        try:
            import pygame
        except ImportError as exc:  # pragma: no cover - depends on local install
            raise ImportError(
                "Pygame is required. Install it with: pip install pygame"
            ) from exc

        height, width = frame.shape[:2]
        if self.space_background:
            self._restyle_background(frame)

        # Gymnasium's pygame surface uses (width, height, channels).
        surface = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
        pygame.font.init()

        if self.space_background:
            self._draw_stars(surface, width, height)
            self._draw_distant_moon(pygame, surface, width, height)

        lander = base.lander
        self._draw_lander(pygame, surface, base, lander)
        if self.show_hud:
            self._draw_hud(pygame, surface, base, width, height)

        # Convert pygame's (width, height, channels) surface back to RGB frame.
        return np.transpose(pygame.surfarray.array3d(surface), (1, 0, 2)).copy()

    @staticmethod
    def _restyle_background(frame: np.ndarray) -> None:
        """Recolour only the original near-white sky and pure-black terrain."""
        height, width = frame.shape[:2]
        sky_mask = np.all(frame >= 245, axis=2)
        ground_mask = np.all(frame <= 8, axis=2)

        top = np.array([7, 13, 29], dtype=np.float32)
        horizon = np.array([22, 34, 55], dtype=np.float32)
        ground_top = np.array([39, 47, 61], dtype=np.float32)
        ground_bottom = np.array([17, 23, 36], dtype=np.float32)

        for y in range(height):
            t = y / max(1, height - 1)
            sky_colour = (top * (1.0 - t) + horizon * t).astype(np.uint8)
            ground_colour = (ground_top * (1.0 - t) + ground_bottom * t).astype(np.uint8)
            frame[y, sky_mask[y]] = sky_colour
            frame[y, ground_mask[y]] = ground_colour

    @staticmethod
    def _draw_stars(surface: Any, width: int, height: int) -> None:
        import pygame

        rng = random.Random(23)  # fixed layout: no flicker between frames
        for _ in range(95):
            x = rng.randrange(5, max(6, width - 5))
            y = rng.randrange(5, max(6, int(height * 0.72)))
            radius = 1 if rng.random() < 0.88 else 2
            shade = rng.choice([(125, 150, 190), (160, 180, 215), (210, 220, 240)])
            pygame.draw.circle(surface, shade, (x, y), radius)

    @staticmethod
    def _draw_distant_moon(pygame: Any, surface: Any, width: int, height: int) -> None:
        cx, cy = int(width * 0.84), int(height * 0.19)
        radius = max(13, int(height * 0.045))
        pygame.draw.circle(surface, (74, 96, 128), (cx, cy), radius + 2)
        pygame.draw.circle(surface, (160, 178, 199), (cx, cy), radius)
        pygame.draw.circle(surface, (132, 151, 175), (cx - 5, cy - 3), max(2, radius // 5))
        pygame.draw.circle(surface, (139, 158, 181), (cx + 6, cy + 5), max(2, radius // 7))
        pygame.draw.circle(surface, (179, 194, 211), (cx + 2, cy - 7), max(1, radius // 9))

    @staticmethod
    def _draw_lander(pygame: Any, surface: Any, base: Any, lander: Any) -> None:
        """Draw a polished lunar lander while following the real Box2D pose.

        The illustrated hull stays inside the stock lander collision outline.
        The two visible landing struts are drawn from the actual Box2D leg
        bodies, so their visual movement follows the original hinges.
        """
        import pygame.gfxdraw

        # SCALE is a module constant in Gymnasium's LunarLander implementation,
        # not an attribute on the environment instance.
        from gymnasium.envs.box2d.lunar_lander import SCALE

        scale = float(SCALE)
        screen_h = surface.get_height()
        centre_x = float(lander.position.x) * scale
        centre_y = screen_h - float(lander.position.y) * scale
        angle = float(lander.angle)
        cos_a, sin_a = math.cos(angle), math.sin(angle)

        def point(local_x: float, local_y: float) -> tuple[int, int]:
            """Convert local lander coordinates (in screen pixels) to screen."""
            px = centre_x + cos_a * local_x - sin_a * local_y
            py = centre_y - (sin_a * local_x + cos_a * local_y)
            return int(round(px)), int(round(py))

        def polygon(
            points: list[tuple[float, float]],
            fill: tuple[int, int, int],
            outline: tuple[int, int, int] | None = None,
        ) -> None:
            pts = [point(x, y) for x, y in points]
            pygame.draw.polygon(surface, fill, pts)
            if outline:
                pygame.draw.polygon(surface, outline, pts, width=2)
                pygame.gfxdraw.aapolygon(surface, pts, outline)

        def line(
            a: tuple[float, float],
            b: tuple[float, float],
            colour: tuple[int, int, int],
            width: int = 2,
        ) -> None:
            pygame.draw.line(surface, colour, point(*a), point(*b), width)

        def circle(
            local_x: float,
            local_y: float,
            radius: int,
            colour: tuple[int, int, int],
        ) -> None:
            pygame.draw.circle(surface, colour, point(local_x, local_y), radius)

        # Draw the active engine plume behind the vehicle. This is artwork only;
        # LunarLander's untouched step() method still applies all actual forces.
        action = getattr(base, "last_action_visual", None)
        if action == 2:
            polygon(
                [(-4, -15), (4, -15), (7, -23), (4, -30), (0, -36), (-4, -30), (-7, -23)],
                (237, 112, 48),
            )
            polygon(
                [(-2, -17), (2, -17), (4, -24), (0, -32), (-4, -24)],
                (255, 207, 126),
            )
        elif action in (1, 3):
            side = -1 if action == 1 else 1
            polygon(
                [(side * 15, 1), (side * 23, 4), (side * 28, 1), (side * 23, -2)],
                (90, 176, 218),
            )

        # Draw the real two Box2D landing-leg bodies, transformed to screen
        # coordinates. No extra physical legs or collision shapes are created.
        for leg in getattr(base, "legs", []):
            if not leg.fixtures:
                continue
            shape = leg.fixtures[0].shape
            world_vertices = [leg.transform * vertex for vertex in shape.vertices]
            leg_points = [
                (int(round(v.x * scale)), int(round(screen_h - v.y * scale)))
                for v in world_vertices
            ]
            pygame.draw.polygon(surface, (36, 48, 63), leg_points)
            pygame.draw.polygon(surface, (177, 192, 207), leg_points, width=2)
            pygame.gfxdraw.aapolygon(surface, leg_points, (177, 192, 207))

            # Highlight the strut axis and reinforce the bottom edge as a pad.
            top_pair = sorted(leg_points, key=lambda p: p[1])[:2]
            bottom_pair = sorted(leg_points, key=lambda p: p[1], reverse=True)[:2]
            top_mid = (
                (top_pair[0][0] + top_pair[1][0]) // 2,
                (top_pair[0][1] + top_pair[1][1]) // 2,
            )
            bottom_mid = (
                (bottom_pair[0][0] + bottom_pair[1][0]) // 2,
                (bottom_pair[0][1] + bottom_pair[1][1]) // 2,
            )
            pygame.draw.line(surface, (225, 232, 238), top_mid, bottom_mid, 1)
            pygame.draw.line(surface, (28, 38, 51), bottom_pair[0], bottom_pair[1], 7)
            pygame.draw.line(surface, (196, 207, 217), bottom_pair[0], bottom_pair[1], 4)
            pygame.draw.circle(surface, (225, 181, 91), top_mid, 3)

        # Outer hull follows the exact stock collision polygon. The decorative
        # colours and panel details are inset; the simulation geometry is not.
        collision_shape = lander.fixtures[0].shape
        hull_local = [
            (float(x) * scale, float(y) * scale)
            for x, y in collision_shape.vertices
        ]
        hull_points = [point(x, y) for x, y in hull_local]
        pygame.draw.polygon(surface, (178, 191, 203), hull_points)
        pygame.draw.polygon(surface, (31, 45, 62), hull_points, width=2)
        pygame.gfxdraw.aapolygon(surface, hull_points, (31, 45, 62))

        # Gold thermal-protection blanket around the lower descent module.
        polygon(
            [(-14, -8), (-13, 1), (-10, 5), (10, 5), (13, 1), (14, -8)],
            (185, 139, 65),
            (94, 71, 42),
        )
        polygon([(-10, -7), (-8, 3), (-3, 4), (-3, -7)], (225, 190, 119))
        polygon([(3, -7), (3, 4), (8, 3), (10, -7)], (207, 164, 91))
        for y in (-5, -1, 3):
            line((-11, y), (11, y), (126, 92, 53), 1)

        # Central titanium cabin and blue observation window.
        polygon(
            [(-11, 4), (-10, 12), (-6, 16), (0, 17), (6, 16), (10, 12), (11, 4)],
            (206, 218, 228),
            (53, 70, 88),
        )
        polygon(
            [(-7, 8), (-6, 13), (0, 15), (6, 13), (7, 8)],
            (29, 70, 101),
            (220, 233, 242),
        )
        line((-4, 12), (1, 14), (116, 196, 225), 2)
        line((0, 8), (0, 15), (102, 143, 172), 1)

        # Side equipment housings, sensor ports and structural markings.
        polygon([(-15, -1), (-17, 1), (-16, 7), (-12, 7), (-11, 2)], (91, 111, 132), (37, 51, 68))
        polygon([(15, -1), (17, 1), (16, 7), (12, 7), (11, 2)], (91, 111, 132), (37, 51, 68))
        polygon([(-15, 2), (-12, 2), (-12, 5), (-15, 5)], (56, 139, 180))
        polygon([(15, 2), (12, 2), (12, 5), (15, 5)], (56, 139, 180))
        for x in (-9, 9):
            circle(x, -3, 2, (37, 49, 63))
            circle(x, -3, 1, (238, 184, 86))

        # Engine bell below the collision hull; visual only.
        polygon([(-6, -9), (6, -9), (5, -14), (3, -19), (-3, -19), (-5, -14)], (65, 78, 93), (25, 34, 47))
        polygon([(-3, -14), (3, -14), (2, -18), (-2, -18)], (24, 33, 44), (143, 158, 172))
        line((-6, -10), (6, -10), (226, 187, 111), 2)

        # Short antenna and beacon above the physical hull.
        line((0, 16), (0, 23), (189, 202, 214), 2)
        line((-4, 21), (4, 21), (189, 202, 214), 1)
        circle(0, 24, 2, (239, 185, 82))

    def _draw_hud(self, pygame: Any, surface: Any, base: Any, width: int, height: int) -> None:
        lander = base.lander
        font = pygame.font.Font(None, 20)
        small = pygame.font.Font(None, 15)
        title = pygame.font.Font(None, 25)

        panel = pygame.Surface((width - 28, 48), pygame.SRCALPHA)
        pygame.draw.rect(panel, (5, 12, 27, 205), panel.get_rect(), border_radius=9)
        pygame.draw.rect(panel, (75, 111, 150, 190), panel.get_rect(), width=1, border_radius=9)
        surface.blit(panel, (14, 12))

        surface.blit(title.render("LUNAR EXPLORER", True, (235, 243, 250)), (25, 18))
        surface.blit(small.render("AUTONOMOUS LANDING  /  PPO CONTROL", True, (130, 177, 211)), (27, 43))

        vx = float(lander.linearVelocity.x)
        vy = float(lander.linearVelocity.y)
        angle = math.degrees(float(lander.angle))
        altitude = max(0.0, float(lander.position.y) - float(base.helipad_y))
        telemetry = f"ALT {altitude:4.1f}   VX {vx:+4.1f}   VY {vy:+4.1f}   TILT {angle:+4.0f}°"
        text = font.render(telemetry, True, (208, 222, 237))
        surface.blit(text, (width - text.get_width() - 27, 29))

        footer = small.render("VISUAL SKIN ONLY  •  ORIGINAL BOX2D PHYSICS", True, (155, 178, 203))
        surface.blit(footer, (18, height - footer.get_height() - 12))

