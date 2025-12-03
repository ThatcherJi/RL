"""Train a DQN agent on Pong using gymnasium and PyTorch.

This script is a modern replacement for the legacy TensorFlow implementation
and is compatible with the packages currently installed in this project
(gymnasium 1.x, torch 2.x, numpy 2.x, etc.).
"""

from __future__ import annotations

import argparse
import collections
import os
import random
import time
from dataclasses import dataclass
from typing import Deque, List, Tuple

import ale_py  # noqa: F401  # Ensures ALE namespace is registered
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class DQN(nn.Module):
    """Convolutional Q-network for stacked Atari frames."""

    def __init__(self, input_channels: int, num_actions: int) -> None:
        super().__init__()
        self.num_actions = num_actions
        self.net = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(),
            nn.Linear(512, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x / 255.0)


@dataclass
class Batch:
    states: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    next_states: torch.Tensor


class ReplayBuffer:
    """Circular replay buffer for experience replay."""

    def __init__(self, capacity: int, obs_shape: Tuple[int, ...]) -> None:
        self.capacity = capacity
        self.position = 0
        self.full = False
        self.obs_shape = obs_shape
        self.states = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.next_states = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.actions = np.zeros((capacity,), dtype=np.int64)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.dones = np.zeros((capacity,), dtype=np.bool_)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        done: bool,
        next_state: np.ndarray,
    ) -> None:
        self.states[self.position] = state
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.dones[self.position] = done
        self.next_states[self.position] = next_state
        self.position = (self.position + 1) % self.capacity
        if self.position == 0:
            self.full = True

    def sample(self, batch_size: int) -> Batch:
        max_index = self.capacity if self.full else self.position
        indices = np.random.choice(max_index, batch_size, replace=False)
        states = torch.tensor(self.states[indices], device=DEVICE, dtype=torch.float32)
        next_states = torch.tensor(
            self.next_states[indices], device=DEVICE, dtype=torch.float32
        )
        actions = torch.tensor(self.actions[indices], device=DEVICE, dtype=torch.int64)
        rewards = torch.tensor(self.rewards[indices], device=DEVICE, dtype=torch.float32)
        dones = torch.tensor(self.dones[indices], device=DEVICE, dtype=torch.float32)
        return Batch(states, actions, rewards, dones, next_states)

    def __len__(self) -> int:
        return self.capacity if self.full else self.position


def make_env(seed: int) -> gym.Env:
    """Create the Pong environment with standard preprocessing wrappers."""

    env = gym.make(
        "ALE/Pong-v5",
        repeat_action_probability=0.0,
        frameskip=1,
        render_mode=None,
    )
    env = gym.wrappers.RecordEpisodeStatistics(env)
    env = gym.wrappers.AtariPreprocessing(
        env,
        noop_max=30,
        frame_skip=4,
        screen_size=84,
        grayscale_obs=True,
        scale_obs=False,
    )
    env = gym.wrappers.FrameStackObservation(env, stack_size=4)
    env.action_space.seed(seed)
    try:
        env.observation_space.seed(seed)
    except AttributeError:
        pass
    return env


def linear_epsilon(frame_idx: int, start: float, end: float, duration: int) -> float:
    if frame_idx >= duration:
        return end
    slope = (end - start) / duration
    return start + slope * frame_idx


def select_action(policy_net: DQN, state: torch.Tensor, epsilon: float) -> int:
    if random.random() < epsilon:
        return random.randrange(policy_net.num_actions)
    with torch.no_grad():
        q_values = policy_net(state.unsqueeze(0))
        return int(q_values.argmax(dim=1).item())


def compute_loss(batch: Batch, policy_net: DQN, target_net: DQN, gamma: float) -> torch.Tensor:
    q_values = policy_net(batch.states).gather(1, batch.actions.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        next_q = target_net(batch.next_states).max(1)[0]
        target_q = batch.rewards + gamma * (1.0 - batch.dones) * next_q
    return nn.SmoothL1Loss()(q_values, target_q)


def evaluate_policy(env: gym.Env, policy_net: DQN, episodes: int, seed: int) -> Tuple[float, float]:
    scores: List[float] = []
    lengths: List[int] = []
    for episode_idx in range(episodes):
        state, _ = env.reset(seed=seed + episode_idx)
        state = np.array(state, dtype=np.uint8)
        done = False
        total_reward = 0.0
        steps = 0
        while not done:
            state_tensor = torch.tensor(state, device=DEVICE, dtype=torch.float32)
            action = select_action(policy_net, state_tensor, epsilon=0.0)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
            steps += 1
            state = np.array(next_state, dtype=np.uint8)
        scores.append(total_reward)
        lengths.append(steps)
    return float(np.mean(scores)), float(np.mean(lengths))


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env = make_env(args.seed)
    eval_env = make_env(args.seed + 1)

    state, _ = env.reset(seed=args.seed)
    state = np.array(state, dtype=np.uint8)

    num_actions = env.action_space.n
    obs_shape = env.observation_space.shape

    policy_net = DQN(obs_shape[0], num_actions).to(DEVICE)
    target_net = DQN(obs_shape[0], num_actions).to(DEVICE)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=args.lr, eps=1e-4)
    replay_buffer = ReplayBuffer(args.replay_size, obs_shape)

    global_step = 0
    episode = 0
    start_time = time.time()
    episode_rewards: Deque[float] = collections.deque(maxlen=100)
    episode_return = 0.0

    if args.resume_from:
        if not os.path.isfile(args.resume_from):
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume_from}")
        checkpoint = torch.load(args.resume_from, map_location=DEVICE)
        policy_net.load_state_dict(checkpoint["model"])
        target_net.load_state_dict(policy_net.state_dict())
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        global_step = int(checkpoint.get("step", 0))
        episode = int(checkpoint.get("episode", episode))
        print(f"[DQN] Resumed from {args.resume_from} at frame {global_step:,}.")

    if args.train_frames <= global_step:
        print(
            f"[DQN] Target frames ({args.train_frames:,}) already reached by checkpoint"
            f" ({global_step:,}). Nothing to train."
        )
        return

    if global_step == 0:
        print(
            "[DQN] Starting interaction. Filling replay buffer until"
            f" {args.learning_starts} steps before learning."
        )
    else:
        print(
            "[DQN] Continuing training. Replay buffer will be rebuilt before"
            " gradient updates resume."
        )

    while global_step < args.train_frames:
        epsilon = linear_epsilon(global_step, args.eps_start, args.eps_end, args.eps_frames)
        state_tensor = torch.tensor(state, device=DEVICE, dtype=torch.float32)
        action = select_action(policy_net, state_tensor, epsilon)
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        replay_buffer.push(state, action, reward, done, np.array(next_state, dtype=np.uint8))

        state = np.array(next_state, dtype=np.uint8)
        episode_return += reward
        global_step += 1

        if done:
            episode += 1
            episode_rewards.append(episode_return)
            state, _ = env.reset()
            state = np.array(state, dtype=np.uint8)
            episode_return = 0.0

        if len(replay_buffer) < args.learning_starts:
            if global_step % args.log_interval == 0:
                print(
                    f"[DQN] Filling replay buffer: {len(replay_buffer):,}/"
                    f"{args.learning_starts:,} steps collected."
                )
            continue

        batch = replay_buffer.sample(args.batch_size)
        loss = compute_loss(batch, policy_net, target_net, args.gamma)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy_net.parameters(), args.grad_norm)
        optimizer.step()

        if global_step % args.target_update == 0:
            target_net.load_state_dict(policy_net.state_dict())

        if global_step % args.log_interval == 0:
            avg_reward = sum(episode_rewards) / max(1, len(episode_rewards))
            elapsed = (time.time() - start_time) / 60.0
            print(
                f"[DQN] frame={global_step:,} | episode={episode} |"
                f" epsilon={epsilon:.3f} | buffer={len(replay_buffer):,} |"
                f" train_avg={avg_reward:.2f} | time(min)={elapsed:.2f}"
            )

        if global_step % args.eval_interval == 0:
            avg_reward = sum(episode_rewards) / max(1, len(episode_rewards))
            eval_score, eval_length = evaluate_policy(
                eval_env, policy_net, args.eval_episodes, seed=args.seed + 10
            )
            elapsed = (time.time() - start_time) / 60.0
            print(
                f"frame={global_step:,} | episode={episode} | epsilon={epsilon:.3f} | "
                f"buffer={len(replay_buffer):,} | loss={loss.item():.4f} | "
                f"train_avg={avg_reward:.2f} | eval_avg={eval_score:.2f} | "
                f"eval_len={eval_length:.1f} | time(min)={elapsed:.2f}"
            )

        if global_step % args.checkpoint_interval == 0:
            os.makedirs(args.output_dir, exist_ok=True)
            ckpt_path = os.path.join(args.output_dir, f"dqn_pong_{global_step}.pt")
            torch.save(
                {
                    "model": policy_net.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": global_step,
                    "episode": episode,
                },
                ckpt_path,
            )

    os.makedirs(args.output_dir, exist_ok=True)
    final_path = os.path.join(args.output_dir, "dqn_pong_final.pt")
    torch.save(
        {
            "model": policy_net.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": global_step,
            "episode": episode,
        },
        final_path,
    )
    print(f"Training finished. Model saved to {final_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a DQN agent on Pong.")
    parser.add_argument("--train-frames", type=int, default=2_000_000, help="Total frames to train on")
    parser.add_argument("--replay-size", type=int, default=200_000, help="Replay buffer capacity")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size")
    parser.add_argument("--learning-starts", type=int, default=20_000, help="Frames before training starts")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate for Adam optimizer")
    parser.add_argument("--grad-norm", type=float, default=10.0, help="Gradient norm clipping value")
    parser.add_argument("--target-update", type=int, default=10_000, help="How often to sync the target net")
    parser.add_argument("--eval-interval", type=int, default=50_000, help="Frames between policy evaluations")
    parser.add_argument("--eval-episodes", type=int, default=5, help="Episodes per evaluation run")
    parser.add_argument("--checkpoint-interval", type=int, default=250_000, help="Frames between checkpoints")
    parser.add_argument("--log-interval", type=int, default=10_000, help="Frames between progress logs")
    parser.add_argument("--output-dir", type=str, default="./checkpoints_pong", help="Directory for saved models")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--eps-start", type=float, default=1.0, help="Starting epsilon for exploration")
    parser.add_argument("--eps-end", type=float, default=0.05, help="Final epsilon for exploration")
    parser.add_argument("--eps-frames", type=int, default=1_000_000, help="Frames over which epsilon decays")
    parser.add_argument("--resume-from", type=str, default=None, help="Checkpoint path to resume training")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    print(f"Using device: {DEVICE}")
    train(arguments)
