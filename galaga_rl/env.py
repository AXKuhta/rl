"""Gymnasium RL environment for the 1981 Namco Galaga arcade ROM (via FBNeo)."""

from __future__ import annotations

import gc
import gzip
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import stable_retro as retro
from gymnasium import spaces

from galaga_rl.ram import GalagaRAMState, compute_score_delta, decode_ram_state

NATIVE_HEIGHT = 288
NATIVE_WIDTH = 224
NATIVE_SHAPE = (NATIVE_HEIGHT, NATIVE_WIDTH, 3)

ACTION_MEANINGS: tuple[str, ...] = (
    "NOOP",
    "FIRE",
    "RIGHT",
    "LEFT",
    "RIGHTFIRE",
    "LEFTFIRE",
)

# Maps discrete action ID -> tuple of FBNeo button names pressed
_ACTION_BUTTONS: tuple[tuple[str, ...], ...] = (
    (),
    ("B",),
    ("RIGHT",),
    ("LEFT",),
    ("RIGHT", "B"),
    ("LEFT", "B"),
)

# Maps each discrete action to its non-FIRE counterpart (used when fire_pulse=True)
_NO_FIRE_ACTION: tuple[int, ...] = (0, 0, 2, 3, 2, 3)

DEFAULT_ROM_PATH = Path(__file__).resolve().parent.parent / "galaga.zip"
DEFAULT_STATE_PATH = Path(__file__).resolve().parent / "states" / "stage1.state"


class GalagaArcadeEnv(gym.Env[np.ndarray, int]):
    """Authentic 1981 Namco Galaga (rev. B) arcade RL environment.

    Runs the real arcade ROM (`galaga.zip`) in-process using FinalBurn Neo
    (via `stable-retro`'s bundled libretro core) with:
      - Native upright RGB pixel observations: shape `(288, 224, 3)`, `uint8`
      - 6-action discrete arcade controls: NOOP, FIRE, RIGHT, LEFT, RIGHTFIRE, LEFTFIRE
      - Score-delta reward (`score[t] - score[t-1]`, handling the 1,000,000 rollover)
      - Sub-millisecond deterministic resets straight into Stage 1 gameplay

    Note on firing mechanics:
      1981 Galaga hardware (Namco 51XX I/O) is edge-triggered on the FIRE button:
      holding FIRE continuously across frames only fires once until released for
      at least 1 frame. By default (`fire_pulse=False`), this authentic cabinet
      behavior is preserved. If you use `frameskip >= 2` and want consecutive
      `FIRE` actions to automatically trigger fresh shots (still bounded by
      Galaga's 2-missile-on-screen cap), pass `fire_pulse=True`.

    Note on multiprocessing:
      `stable-retro` enforces at most one emulator instance per OS process.
      For parallel rollouts, use `galaga_rl.make_vec_env(...)` (backed by
      `gymnasium.vector.AsyncVectorEnv`).
    """

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 60,
    }

    def __init__(
        self,
        rom_path: str | Path | None = None,
        state_path: str | Path | None = None,
        frameskip: int | tuple[int, int] = 1,
        repeat_action_probability: float = 0.0,
        noop_max: int = 0,
        fire_pulse: bool = False,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()

        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode={render_mode!r}; expected one of {self.metadata['render_modes']}"
            )
        if not 0.0 <= repeat_action_probability < 1.0:
            raise ValueError(
                f"repeat_action_probability must be in [0, 1), got {repeat_action_probability}"
            )
        if noop_max < 0:
            raise ValueError(f"noop_max must be >= 0, got {noop_max}")
        self._validate_frameskip(frameskip)

        self.rom_path = Path(rom_path) if rom_path is not None else DEFAULT_ROM_PATH
        self.state_path = Path(state_path) if state_path is not None else DEFAULT_STATE_PATH
        if not self.rom_path.is_file():
            raise FileNotFoundError(f"Galaga arcade ROM not found: {self.rom_path}; grab it from wowroms")
        if not self.state_path.is_file():
            raise FileNotFoundError(
                f"Stage 1 savestate not found: {self.state_path}. "
                "Generate it with `python3 scripts/create_state.py`."
            )

        self.frameskip = frameskip
        self.repeat_action_probability = float(repeat_action_probability)
        self.noop_max = int(noop_max)
        self.fire_pulse = bool(fire_pulse)
        self.render_mode = render_mode

        with gzip.open(self.state_path, "rb") as fh:
            self._initial_state: bytes = fh.read()

        # Prebuild FBNeo button masks for our 6 discrete actions
        fbneo_buttons: list[str] = retro.get_system_info("FBNeo")["buttons"]
        self._num_buttons = len(fbneo_buttons)
        self._action_masks: tuple[np.ndarray, ...] = tuple(
            self._build_mask(fbneo_buttons, btn_names) for btn_names in _ACTION_BUTTONS
        )
        self._noop_mask = self._action_masks[0]

        # stable-retro allows only one RetroEmulator per OS process
        gc.collect()
        self._em: retro.RetroEmulator | None = retro.RetroEmulator(str(self.rom_path))
        self._data = retro.data.GameData()
        self._em.configure_data(self._data)
        self._em.step()

        self.action_space = spaces.Discrete(len(ACTION_MEANINGS))
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=NATIVE_SHAPE,
            dtype=np.uint8,
        )

        self._viewer: Any = None
        self._last_obs: np.ndarray | None = None
        self._last_action: int = 0
        self._prev_raw_score: int = 0
        self._total_score: int = 0
        self._episode_frames: int = 0
        self._terminated: bool = False
        self._needs_reset: bool = True

    @staticmethod
    def _validate_frameskip(frameskip: int | tuple[int, int]) -> None:
        if isinstance(frameskip, int):
            if frameskip < 1:
                raise ValueError(f"frameskip must be >= 1, got {frameskip}")
        elif isinstance(frameskip, tuple) and len(frameskip) == 2:
            low, high = frameskip
            if not (isinstance(low, int) and isinstance(high, int)) or low < 1 or high <= low:
                raise ValueError(
                    f"frameskip tuple (low, high) must satisfy 1 <= low < high, got {frameskip}"
                )
        else:
            raise TypeError(
                f"frameskip must be an int or (low, high) tuple, got {type(frameskip).__name__}"
            )

    @staticmethod
    def _build_mask(fbneo_buttons: list[str], pressed: tuple[str, ...]) -> np.ndarray:
        mask = np.zeros(len(fbneo_buttons), dtype=np.uint8)
        for name in pressed:
            mask[fbneo_buttons.index(name)] = 1
        return mask

    def get_action_meanings(self) -> list[str]:
        """Return human-readable names for each discrete action ID."""
        return list(ACTION_MEANINGS)

    def _get_ram_view(self) -> np.ndarray:
        self._data.update_ram()
        return np.frombuffer(self._data.memory.blocks[0], dtype=np.uint8)

    def _get_ram_state(self) -> GalagaRAMState:
        return decode_ram_state(self._get_ram_view())

    def _get_upright_frame(self) -> np.ndarray:
        """Return native 288x224x3 upright RGB frame.

        FBNeo outputs Galaga's raw framebuffer as (224, 288, 3) rotated 90 deg CCW
        (whereas stable_retro's default RetroEnv._apply_rotation rotates 90 deg CCW
        again, producing an upside-down image). Rotating 90 deg CW restores the
        authentic upright cabinet orientation.
        """
        assert self._em is not None
        raw = self._em.get_screen()
        return np.ascontiguousarray(raw.swapaxes(0, 1)[:, ::-1, :])

    def _sample_frameskip(self) -> int:
        if isinstance(self.frameskip, int):
            return self.frameskip
        low, high = self.frameskip
        return int(self.np_random.integers(low, high))

    def _make_info(self, state: GalagaRAMState, score_delta: int) -> dict[str, Any]:
        return {
            "score": self._total_score,
            "raw_score": state.raw_score,
            "score_delta": score_delta,
            "lives": state.lives,
            "stage": state.stage,
            "hits": state.hits,
            "shots": state.shots,
            "frame": self._episode_frames,
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if self._em is None:
            raise RuntimeError("Environment has been closed.")

        self._em.set_state(self._initial_state)
        self._em.set_button_mask(self._noop_mask, 0)
        # 1 step refreshes FBNeo's framebuffer and advances from frame 442 -> 443
        self._em.step()

        self._episode_frames = 0
        self._last_action = 0
        self._terminated = False
        self._needs_reset = False

        if self.noop_max > 0:
            noops = int(self.np_random.integers(0, self.noop_max + 1))
            for _ in range(noops):
                self._em.set_button_mask(self._noop_mask, 0)
                self._em.step()
                self._episode_frames += 1

        ram_state = self._get_ram_state()
        self._prev_raw_score = ram_state.raw_score
        self._total_score = ram_state.raw_score

        obs = self._get_upright_frame()
        self._last_obs = obs
        if self.render_mode == "human":
            self.render()

        return obs, self._make_info(ram_state, score_delta=0)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._em is None:
            raise RuntimeError("Environment has been closed.")
        if self._needs_reset:
            raise RuntimeError("Call env.reset() before calling env.step().")

        act = int(action)
        if not 0 <= act < len(ACTION_MEANINGS):
            raise ValueError(f"Invalid action {action!r}; must be in 0..{len(ACTION_MEANINGS) - 1}")

        # Optional sticky actions (Machado et al. / ALE v5)
        if (
            self.repeat_action_probability > 0.0
            and self.np_random.random() < self.repeat_action_probability
        ):
            act = self._last_action
        self._last_action = act

        num_frames = self._sample_frameskip()
        primary_mask = self._action_masks[act]
        release_mask = self._action_masks[_NO_FIRE_ACTION[act]]
        use_pulse = self.fire_pulse and num_frames >= 2 and act != _NO_FIRE_ACTION[act]

        step_score_delta = 0
        ram_state: GalagaRAMState | None = None

        for i in range(num_frames):
            mask = release_mask if (use_pulse and i == num_frames - 1) else primary_mask
            self._em.set_button_mask(mask, 0)
            self._em.step()
            self._episode_frames += 1

            ram_state = self._get_ram_state()
            delta = compute_score_delta(self._prev_raw_score, ram_state.raw_score)
            self._prev_raw_score = ram_state.raw_score
            self._total_score += delta
            step_score_delta += delta

            if ram_state.is_game_over:
                self._terminated = True
                break

        assert ram_state is not None
        obs = self._get_upright_frame()
        self._last_obs = obs

        if self.render_mode == "human":
            self.render()

        reward = float(step_score_delta)
        info = self._make_info(ram_state, score_delta=step_score_delta)
        return obs, reward, self._terminated, False, info

    def render(self) -> np.ndarray | None:
        if self.render_mode is None:
            return None
        img = self._last_obs if self._last_obs is not None else self._get_upright_frame()
        if self.render_mode == "rgb_array":
            return img.copy()
        if self.render_mode == "human":
            if self._viewer is None:
                from stable_retro.rendering import SimpleImageViewer

                self._viewer = SimpleImageViewer()
            self._viewer.imshow(img, rotation=0)
            return None
        return None

    def close(self) -> None:
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._em is not None:
            del self._em
            self._em = None
            gc.collect()
