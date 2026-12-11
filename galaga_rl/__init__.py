"""Galaga (1981 Namco Arcade ROM) Gymnasium environment package."""

from __future__ import annotations

from functools import partial
from typing import Any

import gymnasium as gym
from gymnasium.vector import AsyncVectorEnv

from galaga_rl.env import (
    ACTION_MEANINGS,
    NATIVE_HEIGHT,
    NATIVE_SHAPE,
    NATIVE_WIDTH,
    GalagaArcadeEnv,
)
from galaga_rl.ram import GalagaRAMState, compute_score_delta, decode_ram_state

ENV_ID = "GalagaArcade-v0"

if ENV_ID not in gym.envs.registry:
    gym.register(
        id=ENV_ID,
        entry_point="galaga_rl.env:GalagaArcadeEnv",
    )


def make_env(**kwargs: Any) -> GalagaArcadeEnv:
    """Create a single GalagaArcadeEnv instance."""
    return GalagaArcadeEnv(**kwargs)


def make_vec_env(
    num_envs: int,
    *,
    context: str = "spawn",
    **env_kwargs: Any,
) -> AsyncVectorEnv:
    """Create a multi-process AsyncVectorEnv of GalagaArcadeEnv instances.

    Uses process isolation (`AsyncVectorEnv`) because `stable-retro` permits
    only one FBNeo emulator instance per OS process.
    """
    if num_envs < 1:
        raise ValueError(f"num_envs must be >= 1, got {num_envs}")

    env_fns = [partial(GalagaArcadeEnv, **env_kwargs) for _ in range(num_envs)]
    return AsyncVectorEnv(env_fns, context=context)


__all__ = [
    "ACTION_MEANINGS",
    "ENV_ID",
    "GalagaArcadeEnv",
    "GalagaRAMState",
    "NATIVE_HEIGHT",
    "NATIVE_SHAPE",
    "NATIVE_WIDTH",
    "compute_score_delta",
    "decode_ram_state",
    "make_env",
    "make_vec_env",
]
