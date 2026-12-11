"""Verified Z80 RAM map and state decoders for 1981 Namco Galaga (rev. B) under FBNeo.

FBNeo exposes Galaga's 5,120-byte (0x1400) RAM block contiguously at offset 0x0000:
    0x0000 - 0x07FF  ->  Z80 0x8000 - 0x87FF  Video RAM (tilemap 0x8000-0x83FF, color 0x8400-0x87FF)
    0x0800 - 0x0BFF  ->  Z80 0x8800 - 0x8BFF  Shared Work RAM 1 + sprite attrs (0x8B80-0x8BFF)
    0x0C00 - 0x0FFF  ->  Z80 0x9000 - 0x93FF  Shared Work RAM 2 + sprite coords (0x9380-0x93FF)
    0x1000 - 0x13FF  ->  Z80 0x9800 - 0x9BFF  Shared Work RAM 3 + player state (ds_plyr_actv)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# FBNeo contiguous RAM offsets (verified empirically + against gg1_1b..gg1_4b Z80 ROMs)
RAM_SIZE = 0x1400  # 5120 bytes

# 1UP score is stored directly in top-row tilemap VRAM at Z80 0x83F8..0x83FD
# as 6 unpacked decimal digits (least-significant digit first; 0x24 = blank space).
SCORE_P1_OFFSET = 0x03F8
SCORE_P1_DIGITS = 6
SCORE_ROLLOVER = 1_000_000
BLANK_TILE = 0x24

# High score at Z80 0x83ED..0x83F2 (6 unpacked decimal digits, LSD first)
HIGH_SCORE_OFFSET = 0x03ED
HIGH_SCORE_DIGITS = 6

# Main game mode flag at Z80 0x9201 (offset 0x0E01): 1 = attract, 3 = in-game
GAME_MODE_OFFSET = 0x0E01
GAME_MODE_PLAYING = 3

# Active player struct (ds_plyr_actv) starting at Z80 0x9820 (offset 0x1020)
# Reserve ships: 2 = 3 lives total, 1 = 2 lives, 0 = last life, 0xFF (255) = Game Over
RESERVE_SHIPS_OFFSET = 0x1020
GAME_OVER_SENTINEL = 0xFF

STAGE_OFFSET = 0x1021        # Z80 0x9821: current stage number (1-indexed)
HITS_OFFSET = 0x1044         # Z80 0x9844..0x9845: 16-bit LE total hits
SHOTS_OFFSET = 0x1046        # Z80 0x9846..0x9847: 16-bit LE total shots fired


@dataclass(frozen=True)
class GalagaRAMState:
    """Decoded gameplay state extracted from Galaga's Z80 RAM."""

    raw_score: int
    lives: int
    reserve_ships: int
    stage: int
    hits: int
    shots: int
    game_mode: int

    @property
    def is_game_over(self) -> bool:
        return self.lives == 0 or self.game_mode != GAME_MODE_PLAYING


def decode_unpacked_score(ram: np.ndarray, offset: int, num_digits: int = 6) -> int:
    """Decode Namco tilemap score digits (LSD-first, 0x00..0x09 or 0x24 space)."""
    value = 0
    multiplier = 1
    for i in range(num_digits):
        tile = int(ram[offset + i])
        if 0 <= tile <= 9:
            value += tile * multiplier
        elif tile != BLANK_TILE:
            raise ValueError(
                f"Unexpected tile byte 0x{tile:02x} in score at offset 0x{offset + i:04x}"
            )
        multiplier *= 10
    return value


def decode_ram_state(ram: np.ndarray) -> GalagaRAMState:
    """Decode key gameplay variables from FBNeo's 5,120-byte Galaga RAM snapshot."""
    if ram.shape[0] < RAM_SIZE:
        raise ValueError(f"Expected at least {RAM_SIZE} bytes of RAM, got {ram.shape[0]}")

    raw_score = decode_unpacked_score(ram, SCORE_P1_OFFSET, SCORE_P1_DIGITS)
    reserve_raw = int(ram[RESERVE_SHIPS_OFFSET])
    if reserve_raw == GAME_OVER_SENTINEL:
        lives = 0
        reserve_ships = -1
    else:
        lives = reserve_raw + 1
        reserve_ships = reserve_raw

    stage = int(ram[STAGE_OFFSET])
    hits = int(ram[HITS_OFFSET]) | (int(ram[HITS_OFFSET + 1]) << 8)
    shots = int(ram[SHOTS_OFFSET]) | (int(ram[SHOTS_OFFSET + 1]) << 8)
    game_mode = int(ram[GAME_MODE_OFFSET])

    return GalagaRAMState(
        raw_score=raw_score,
        lives=lives,
        reserve_ships=reserve_ships,
        stage=stage,
        hits=hits,
        shots=shots,
        game_mode=game_mode,
    )


def compute_score_delta(prev_raw_score: int, curr_raw_score: int) -> int:
    """Compute score delta between two steps, handling the 1,000,000-point rollover.

    In 1981 arcade Galaga, scores are 6 digits (0..999,990) and roll over to 0
    at 1,000,000 points. The maximum legitimate single-step score gain in Galaga
    (even with multi-frame skipping across a Challenging Stage perfect bonus) is
    well under 100,000 points.
    """
    if curr_raw_score >= prev_raw_score:
        return curr_raw_score - prev_raw_score
    # Handle genuine 6-digit rollover (e.g., 999,500 -> 1,500 => +2,000)
    if prev_raw_score >= 900_000 and curr_raw_score < 100_000:
        return (curr_raw_score + SCORE_ROLLOVER) - prev_raw_score
    return 0
