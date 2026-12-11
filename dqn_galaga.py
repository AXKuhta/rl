#!/usr/bin/env python3
"""CleanRL-style single-file DQN for 1981 Namco Galaga (GalagaArcade-v0).

Trains a convolutional Q-network directly on native-resolution upright RGB frames
`(288, 224, 3)` from the authentic 1981 Galaga arcade ROM via FBNeo, with:
  - Frame-deduplicated circular FrameStackReplayBuffer (~8x lower RAM than storing
    stacked obs + next_obs separately; respects episode boundaries and ring wrap)
  - 4-layer strided CNN tailored for native 288x224 pixels
  - Double DQN + optional Dueling head + Huber loss + grad clipping
  - TensorBoard logging (true unclipped arcade score, stage, accuracy, TD loss, Q, SPS)
  - Checkpoint saving/resuming and standalone evaluation + MP4 video recording

Example usage:
  python3 dqn_galaga.py --total-timesteps 500000
  python3 dqn_galaga.py --total-timesteps 500000 --target-network-frequency 2000 --dueling
  python3 dqn_galaga.py --eval-only --checkpoint runs/<run>/checkpoints/best.pt --eval-episodes 5 --video-path eval.mp4
"""

from __future__ import annotations

import argparse
import random
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from galaga_rl import NATIVE_HEIGHT, NATIVE_WIDTH, GalagaArcadeEnv

EXP_NAME = "dqn_galaga_dueling"
SEED = 1
RUNS_DIR = Path("runs")

FRAMESKIP = 4
FIRE_PULSE = True
NOOP_MAX = 30
MAX_EPISODE_STEPS = 27_000  # ~30 minutes of game time at frameskip=4

FRAME_STACK = 4
FRAME_SHAPE_CHW = (3, NATIVE_HEIGHT, NATIVE_WIDTH)

LEARNING_RATE = 1e-4
BUFFER_SIZE = 30_000  # ~5.4 GiB for native 288x224 RGB uint8 (1 frame/slot)
GAMMA = 0.99
BATCH_SIZE = 32
START_E = 1.0
END_E = 0.01
EXPLORATION_FRACTION = 0.20
LEARNING_STARTS = 10_000
TRAIN_FREQUENCY = 4

EVAL_FREQUENCY = 50_000
EVAL_EPSILON = 0.01
SAVE_FREQUENCY = 50_000


@dataclass
class Args:
    total_timesteps: int = 500_000
    target_network_frequency: int = 1_000
    dueling: bool = False
    eval_episodes: int = 3
    eval_only: bool = False
    checkpoint: str | None = None
    video_path: str | None = None


def parse_args(argv=None):
    defaults = Args()
    p = argparse.ArgumentParser(
        description="DQN for 1981 Galaga",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--total-timesteps", type=int, default=defaults.total_timesteps)
    p.add_argument("--target-network-frequency", type=int, default=defaults.target_network_frequency)
    p.add_argument("--dueling", action=argparse.BooleanOptionalAction, default=defaults.dueling)
    p.add_argument("--eval-episodes", type=int, default=defaults.eval_episodes)
    p.add_argument("--eval-only", action="store_true", default=defaults.eval_only)
    p.add_argument("--checkpoint", type=str, default=defaults.checkpoint)
    p.add_argument("--video-path", type=str, default=defaults.video_path)
    ns = p.parse_args(argv)
    return Args(**vars(ns))


def preprocess_frame(frame_rgb):
    """Convert an upright `(288, 224, 3)` uint8 RGB frame to `(3, 288, 224)` uint8."""
    return np.ascontiguousarray(frame_rgb.transpose(2, 0, 1), dtype=np.uint8)


def linear_schedule(start_e, end_e, duration, t):
    if duration <= 0:
        return end_e
    slope = (end_e - start_e) / duration
    return max(slope * t + start_e, end_e)


class FrameStackReplayBuffer:
    """Memory-efficient circular replay buffer that stores each frame once in CHW uint8.

    Instead of storing stacked `obs` and `next_obs` separately (which would cost
    `2 * frame_stack` = 8x as much RAM), each raw frame is stored once in a ring
    buffer and stacked on-the-fly during sampling while strictly respecting:
      1. Episode boundaries (`is_start` pads earlier stack slots with the initial frame).
      2. Ring overwrite boundaries (transitions referencing overwritten slots are invalidated).
    """

    def __init__(self, capacity, frame_shape_chw, frame_stack=4):
        if capacity <= frame_stack + 2:
            raise ValueError(f"capacity ({capacity}) must be > frame_stack + 2 ({frame_stack + 2})")
        if frame_stack < 1:
            raise ValueError(f"frame_stack must be >= 1, got {frame_stack}")

        self.capacity = int(capacity)
        self.frame_shape_chw = frame_shape_chw
        self.frame_stack = int(frame_stack)
        c, h, w = frame_shape_chw

        self.frames = np.empty((self.capacity, c, h, w), dtype=np.uint8)
        self.is_start = np.zeros(self.capacity, dtype=bool)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=bool)
        self.valid = np.zeros(self.capacity, dtype=bool)

        self._pos = 0
        self._num_frames = 0
        self._last_frame_idx = None
        self._num_valid = 0

    @property
    def nbytes(self):
        return (
            self.frames.nbytes
            + self.is_start.nbytes
            + self.actions.nbytes
            + self.rewards.nbytes
            + self.dones.nbytes
            + self.valid.nbytes
        )

    def __len__(self):
        return self._num_valid

    def _invalidate(self, slot):
        if self.valid[slot]:
            self.valid[slot] = False
            self._num_valid -= 1

    def start_episode(self, obs_chw):
        """Insert the initial frame of a new episode (from `env.reset()`)."""
        w = self._pos
        cap = self.capacity
        # Overwriting slot `w` invalidates transitions whose obs or next_obs stack touches `w`
        self._invalidate((w - 1) % cap)
        for k in range(self.frame_stack):
            self._invalidate((w + k) % cap)

        self.frames[w] = obs_chw
        self.is_start[w] = True
        self._last_frame_idx = w
        self._pos = (w + 1) % cap
        self._num_frames = min(cap, self._num_frames + 1)

    def add_transition(self, action, reward, next_obs_chw, done):
        """Record a transition from the previous stored frame to `next_obs_chw`."""
        if self._last_frame_idx is None:
            raise RuntimeError("Call start_episode(obs) before add_transition().")

        src = self._last_frame_idx
        dst = self._pos
        cap = self.capacity

        # Invalidate old transitions whose stacks overlap the overwritten `dst` slot
        for k in range(self.frame_stack):
            self._invalidate((dst + k) % cap)

        self.frames[dst] = next_obs_chw
        self.is_start[dst] = False

        self.actions[src] = action
        self.rewards[src] = reward
        self.dones[src] = done
        if not self.valid[src]:
            self.valid[src] = True
            self._num_valid += 1

        self._last_frame_idx = dst
        self._pos = (dst + 1) % cap
        self._num_frames = min(cap, self._num_frames + 1)

    def _gather_stacks(self, end_indices):
        """Reconstruct `(B, frame_stack * C, H, W)` uint8 stacks ending at `end_indices`."""
        cap = self.capacity
        s = self.frame_stack
        offsets = np.arange(s - 1, -1, -1, dtype=np.int64)
        idx = (end_indices[:, None] - offsets[None, :]) % cap

        # Pad frames prior to an episode start with that episode's initial frame
        clamped = np.zeros(len(end_indices), dtype=bool)
        for col in range(s - 1, 0, -1):
            clamped |= self.is_start[idx[:, col]]
            idx[clamped, col - 1] = idx[clamped, col]

        c, h, w = self.frame_shape_chw
        return self.frames[idx].reshape(len(end_indices), s * c, h, w)

    def _sample_valid_indices(self, batch_size, rng):
        if self._num_valid == 0:
            raise RuntimeError("Cannot sample from an empty replay buffer.")

        # Rejection sampling is O(batch_size) because >99% of filled slots are valid
        high = self._num_frames
        out = np.empty(batch_size, dtype=np.int64)
        filled = 0
        for _ in range(16):
            need = batch_size - filled
            candidates = rng.integers(0, high, size=max(need * 2, 16))
            good = candidates[self.valid[candidates]]
            take = min(need, len(good))
            if take > 0:
                out[filled : filled + take] = good[:take]
                filled += take
                if filled == batch_size:
                    return out

        # Fallback if valid density is unusually sparse
        valid_pool = np.flatnonzero(self.valid[:high])
        out[filled:] = rng.choice(valid_pool, size=batch_size - filled, replace=True)
        return out

    def sample(self, batch_size, rng, device):
        """Sample a minibatch of `(obs, actions, rewards, next_obs, dones)` on `device`."""
        src = self._sample_valid_indices(batch_size, rng)
        dst = (src + 1) % self.capacity

        obs_np = self._gather_stacks(src)
        next_obs_np = self._gather_stacks(dst)

        obs = torch.from_numpy(obs_np).to(device, non_blocking=True)
        next_obs = torch.from_numpy(next_obs_np).to(device, non_blocking=True)
        actions = torch.from_numpy(self.actions[src]).to(device, non_blocking=True)
        rewards = torch.from_numpy(self.rewards[src]).to(device, non_blocking=True)
        dones = torch.from_numpy(self.dones[src].astype(np.float32)).to(device, non_blocking=True)
        return obs, actions, rewards, next_obs, dones


class QNetwork(nn.Module):
    """Convolutional Q-network for native 288x224 RGB frame stacks."""

    def __init__(self, in_channels, height, width, num_actions, dueling=False):
        super().__init__()
        self.dueling = dueling

        # 4-layer strided conv stem: 288x224 -> 71x55 -> 34x26 -> 16x12 -> 7x5 (2240 features)
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.Flatten(),
        )

        with torch.no_grad():
            flat_dim = self.encoder(torch.zeros(1, in_channels, height, width)).shape[1]

        if dueling:
            self.value_head = nn.Sequential(
                nn.Linear(flat_dim, 512),
                nn.ReLU(),
                nn.Linear(512, 1),
            )
            self.advantage_head = nn.Sequential(
                nn.Linear(flat_dim, 512),
                nn.ReLU(),
                nn.Linear(512, num_actions),
            )
        else:
            self.head = nn.Sequential(
                nn.Linear(flat_dim, 512),
                nn.ReLU(),
                nn.Linear(512, num_actions),
            )

    def forward(self, x):
        # Expects uint8 or float tensor of shape (B, C, H, W) in [0, 255]
        feats = self.encoder(x.float() / 255.0)
        if self.dueling:
            value = self.value_head(feats)
            adv = self.advantage_head(feats)
            return value + adv - adv.mean(dim=1, keepdim=True)
        return self.head(feats)


def stack_from_deque(frames):
    """Concatenate `(C, H, W)` frames in a deque into `(stack * C, H, W)`."""
    return np.concatenate(list(frames), axis=0)


def make_env():
    return GalagaArcadeEnv(
        frameskip=FRAMESKIP,
        repeat_action_probability=0,
        noop_max=NOOP_MAX,
        fire_pulse=FIRE_PULSE,
    )


def save_checkpoint(path, q_network, optimizer, global_step, best_score, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "q_network": q_network.state_dict(),
            "optimizer": optimizer.state_dict(),
            "global_step": global_step,
            "best_score": best_score,
            "args": asdict(args),
        },
        path,
    )


@torch.no_grad()
def evaluate(env, q_network, device, *, num_episodes, epsilon, seed, video_path=None):
    """Run greedy/epsilon-greedy evaluation episodes on the existing emulator."""
    q_network.eval()
    rng = np.random.default_rng(seed)
    scores = []
    stages = []
    lengths = []

    writer = None
    if video_path is not None:
        out_path = Path(video_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fps = max(1.0, 60.0 / FRAMESKIP)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (NATIVE_WIDTH, NATIVE_HEIGHT))

    try:
        for ep in range(num_episodes):
            obs_rgb, info = env.reset(seed=seed + ep)
            frame_chw = preprocess_frame(obs_rgb)
            stack = deque([frame_chw] * FRAME_STACK, maxlen=FRAME_STACK)
            if writer is not None and ep == 0:
                writer.write(cv2.cvtColor(obs_rgb, cv2.COLOR_RGB2BGR))

            ep_steps = 0
            while ep_steps < MAX_EPISODE_STEPS:
                if rng.random() < epsilon:
                    action = int(rng.integers(0, env.action_space.n))
                else:
                    obs_t = torch.from_numpy(stack_from_deque(stack)[None]).to(device)
                    action = int(q_network(obs_t).argmax(dim=1).item())

                obs_rgb, _, terminated, truncated, info = env.step(action)
                ep_steps += 1
                if writer is not None and ep == 0:
                    writer.write(cv2.cvtColor(obs_rgb, cv2.COLOR_RGB2BGR))

                stack.append(preprocess_frame(obs_rgb))
                if terminated or truncated:
                    break

            scores.append(int(info["score"]))
            stages.append(int(info["stage"]))
            lengths.append(ep_steps)
    finally:
        if writer is not None:
            writer.release()
        q_network.train()

    return {
        "mean_score": float(np.mean(scores)),
        "max_score": float(np.max(scores)),
        "min_score": float(np.min(scores)),
        "mean_stage": float(np.mean(stages)),
        "mean_length": float(np.mean(lengths)),
    }


def train(args):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    rng = np.random.default_rng(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = None
    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        if args.eval_only and "args" in ckpt and "dueling" in ckpt["args"]:
            args.dueling = bool(ckpt["args"]["dueling"])

    c, h, w = FRAME_SHAPE_CHW
    env = make_env()
    num_actions = int(env.action_space.n)

    q_network = QNetwork(c * FRAME_STACK, h, w, num_actions, dueling=args.dueling).to(device)
    target_network = QNetwork(c * FRAME_STACK, h, w, num_actions, dueling=args.dueling).to(device)
    optimizer = optim.Adam(q_network.parameters(), lr=LEARNING_RATE)

    start_step = 0
    best_eval_score = -1.0

    if ckpt is not None:
        q_network.load_state_dict(ckpt["q_network"])
        if "optimizer" in ckpt and not args.eval_only:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt.get("global_step", 0))
        best_eval_score = float(ckpt.get("best_score", -1.0))
        print(f"Loaded checkpoint {args.checkpoint} (step={start_step}, best_score={best_eval_score:.0f})")

    target_network.load_state_dict(q_network.state_dict())

    if args.eval_only:
        try:
            stats = evaluate(
                env,
                q_network,
                device,
                num_episodes=args.eval_episodes,
                epsilon=EVAL_EPSILON,
                seed=SEED + 10_000,
                video_path=args.video_path,
            )
            print(
                f"[Eval x{args.eval_episodes}] mean_score={stats['mean_score']:.1f} "
                f"max_score={stats['max_score']:.0f} min_score={stats['min_score']:.0f} "
                f"mean_stage={stats['mean_stage']:.2f} mean_len={stats['mean_length']:.1f}"
            )
            if args.video_path:
                print(f"Saved evaluation video to {args.video_path}")
        finally:
            env.close()
        return

    run_name = f"{EXP_NAME}__s{SEED}__{int(time.time())}"
    run_dir = RUNS_DIR / run_name
    ckpt_dir = run_dir / "checkpoints"
    writer = SummaryWriter(str(run_dir))
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in asdict(args).items()),
    )

    rb = FrameStackReplayBuffer(
        capacity=BUFFER_SIZE,
        frame_shape_chw=FRAME_SHAPE_CHW,
        frame_stack=FRAME_STACK,
    )
    param_count = sum(p.numel() for p in q_network.parameters())
    print(
        f"Run: {run_name} | device={device} | obs={FRAME_STACK}x{FRAME_SHAPE_CHW} "
        f"| params={param_count:,} | buffer={BUFFER_SIZE:,} ({rb.nbytes / (1024**3):.2f} GiB)"
    )

    # Start first episode
    obs_rgb, info = env.reset(seed=SEED)
    frame_chw = preprocess_frame(obs_rgb)
    obs_stack = deque([frame_chw] * FRAME_STACK, maxlen=FRAME_STACK)
    rb.start_episode(frame_chw)

    prev_lives = int(info["lives"])
    ep_steps = 0
    ep_return = 0.0
    episodes_completed = 0
    next_eval_step = EVAL_FREQUENCY
    next_save_step = SAVE_FREQUENCY

    explore_steps = int(EXPLORATION_FRACTION * args.total_timesteps)
    start_time = time.perf_counter()

    try:
        for global_step in range(start_step + 1, args.total_timesteps + 1):
            epsilon = linear_schedule(START_E, END_E, explore_steps, global_step)

            if rng.random() < epsilon:
                action = int(rng.integers(0, num_actions))
            else:
                with torch.no_grad():
                    obs_t = torch.from_numpy(stack_from_deque(obs_stack)[None]).to(device)
                    action = int(q_network(obs_t).argmax(dim=1).item())

            next_rgb, raw_reward, terminated, truncated, info = env.step(action)
            ep_steps += 1
            time_limit_hit = ep_steps >= MAX_EPISODE_STEPS
            episode_over = terminated or truncated or time_limit_hit

            train_reward = float(np.sign(raw_reward))
            ep_return += train_reward

            curr_lives = int(info["lives"])
            life_lost = curr_lives < prev_lives
            prev_lives = curr_lives
            # Only zero Bellman bootstrap on genuine Game Over or life loss, never on TimeLimit
            bootstrap_done = bool(terminated or life_lost)

            next_chw = preprocess_frame(next_rgb)
            rb.add_transition(action, train_reward, next_chw, bootstrap_done)
            obs_stack.append(next_chw)

            # Optimization step
            if (
                global_step >= LEARNING_STARTS
                and len(rb) >= BATCH_SIZE
                and global_step % TRAIN_FREQUENCY == 0
            ):
                b_obs, b_actions, b_rewards, b_next_obs, b_dones = rb.sample(
                    BATCH_SIZE, rng, device
                )

                with torch.no_grad():
                    next_actions = q_network(b_next_obs).argmax(dim=1, keepdim=True)
                    target_max = target_network(b_next_obs).gather(1, next_actions).squeeze(1)
                    td_target = b_rewards + GAMMA * target_max * (1.0 - b_dones)

                old_val = q_network(b_obs).gather(1, b_actions.unsqueeze(1)).squeeze(1)
                loss = F.smooth_l1_loss(old_val, td_target)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(q_network.parameters(), 10.0)
                optimizer.step()

                if global_step % 100 == 0:
                    sps = (global_step - start_step) / max(1e-6, time.perf_counter() - start_time)
                    writer.add_scalar("losses/td_loss", loss.item(), global_step)
                    writer.add_scalar("losses/q_values", old_val.mean().item(), global_step)
                    writer.add_scalar("charts/epsilon", epsilon, global_step)
                    writer.add_scalar("charts/SPS", sps, global_step)

            # Target network update
            if global_step % args.target_network_frequency == 0:
                target_network.load_state_dict(q_network.state_dict())

            # Episode end handling (logging, periodic eval/checkpointing, reset)
            if episode_over:
                episodes_completed += 1
                score = int(info["score"])
                stage = int(info["stage"])
                shots = int(info["shots"])
                hits = int(info["hits"])
                accuracy = (hits / shots) if shots > 0 else 0.0
                sps = (global_step - start_step) / max(1e-6, time.perf_counter() - start_time)

                writer.add_scalar("charts/episodic_score", score, global_step)
                writer.add_scalar("charts/episodic_return", ep_return, global_step)
                writer.add_scalar("charts/episodic_length", ep_steps, global_step)
                writer.add_scalar("charts/episodic_stage", stage, global_step)
                writer.add_scalar("charts/episodic_accuracy", accuracy, global_step)
                writer.add_scalar("charts/epsilon", epsilon, global_step)
                writer.add_scalar("charts/SPS", sps, global_step)

                print(
                    f"step={global_step:>7d}/{args.total_timesteps} | ep={episodes_completed:>4d} | "
                    f"score={score:>6d} | stage={stage:>2d} | len={ep_steps:>4d} | "
                    f"acc={accuracy * 100:4.1f}% | eps={epsilon:.3f} | SPS={sps:5.1f}"
                )

                # Periodic evaluation (reuses `env` at episode boundary since FBNeo is 1-per-process)
                if global_step >= next_eval_step:
                    eval_stats = evaluate(
                        env,
                        q_network,
                        device,
                        num_episodes=args.eval_episodes,
                        epsilon=EVAL_EPSILON,
                        seed=SEED + 100_000 + global_step,
                    )
                    writer.add_scalar("eval/mean_score", eval_stats["mean_score"], global_step)
                    writer.add_scalar("eval/max_score", eval_stats["max_score"], global_step)
                    writer.add_scalar("eval/mean_stage", eval_stats["mean_stage"], global_step)
                    print(
                        f"  [Eval @ {global_step}] mean_score={eval_stats['mean_score']:.1f} "
                        f"max_score={eval_stats['max_score']:.0f} stage={eval_stats['mean_stage']:.2f}"
                    )
                    if eval_stats["mean_score"] > best_eval_score:
                        best_eval_score = eval_stats["mean_score"]
                        save_checkpoint(
                            ckpt_dir / "best.pt", q_network, optimizer, global_step, best_eval_score, args
                        )
                    next_eval_step += EVAL_FREQUENCY

                if global_step >= next_save_step:
                    save_checkpoint(
                        ckpt_dir / "latest.pt", q_network, optimizer, global_step, best_eval_score, args
                    )
                    next_save_step += SAVE_FREQUENCY

                # Reset for next training episode
                obs_rgb, info = env.reset()
                frame_chw = preprocess_frame(obs_rgb)
                obs_stack = deque([frame_chw] * FRAME_STACK, maxlen=FRAME_STACK)
                rb.start_episode(frame_chw)
                prev_lives = int(info["lives"])
                ep_steps = 0
                ep_return = 0.0

        # Always save final checkpoint on clean completion
        save_checkpoint(
            ckpt_dir / "final.pt", q_network, optimizer, args.total_timesteps, best_eval_score, args
        )
        print(f"Training complete. Final checkpoint saved to {ckpt_dir / 'final.pt'}")
    finally:
        env.close()
        writer.close()


if __name__ == "__main__":
    train(parse_args())
