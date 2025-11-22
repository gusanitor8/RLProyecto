#!/usr/bin/env python3
"""
train_galaxian.py

Simple Double-DQN training for Galaxian with a conservative epsilon schedule
and optional video recording. Uses PyTorch.
"""

import argparse
import random
import time
from collections import deque, namedtuple
import numpy as np
import cv2
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import trange

# ---------- Hyperparameters (tweak these) ----------
DEFAULTS = {
    "env": "ALE/Galaxian-v5",          # gym environment id (change as needed)
    "seed": 42,
    "lr": 1e-4,
    "gamma": 0.99,
    "batch_size": 32,
    "replay_size": 100000,
    "min_replay_size": 5000,
    "train_freq": 4,                  # train every n steps
    "target_update_freq": 10000,      # hard update target net every n steps
    "save_every": 50000,
    "img_size": 84,
    "stack_frames": 4,
    "eps_start": 1.0,
    "eps_end": 0.05,
    "eps_decay": 2_000_000,           # long decay to avoid early exploitation
    "random_episode_prob": 0.01,      # occasional whole episode random
    "max_frames": 5_000_000,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "video": False,
    "video_dir": "./videos",
}

# ---------- Utilities ----------
Transition = namedtuple("Transition", ("state", "action", "reward", "next_state", "done"))

def preprocess_frame(frame, size=84):
    # Convert to grayscale, resize, normalize to [0,1]
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    frame = cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
    frame = np.asarray(frame, dtype=np.uint8)
    return frame  # keep as uint8 to save memory in replay buffer

class ReplayBuffer:
    def __init__(self, capacity, obs_shape, stack_frames, device):
        self.capacity = capacity
        self.stack = stack_frames
        self.device = device
        self.pos = 0
        self.full = False

        # store frames as uint8 for memory efficiency
        self.frames = np.empty((capacity, *obs_shape), dtype=np.uint8)
        self.actions = np.empty((capacity,), dtype=np.int64)
        self.rewards = np.empty((capacity,), dtype=np.float32)
        self.dones = np.empty((capacity,), dtype=np.bool_)

    def add(self, frame, action, reward, done):
        self.frames[self.pos] = frame
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.dones[self.pos] = done
        self.pos += 1
        if self.pos >= self.capacity:
            self.pos = 0
            self.full = True

    def size(self):
        return self.capacity if self.full else self.pos

    def _get_index(self, idx):
        # returns stacked state for index idx (state at idx is frames[idx-stack+1 ... idx])
        assert idx >= self.stack - 1
        indices = [(idx - i) % self.capacity for i in reversed(range(self.stack))]
        return self.frames[indices]

    def sample(self, batch_size):
        max_idx = self.size() - 1
        assert max_idx >= self.stack
        # sample valid indices where next_state is available
        idxs = []
        while len(idxs) < batch_size:
            idx = random.randint(self.stack - 1, max_idx - 1)
            # avoid sampling across episode boundaries for stacked frames:
            if self.dones[(idx - self.stack + 1):idx+1].any():
                continue
            idxs.append(idx)
        states = np.stack([self._get_index(i) for i in idxs])
        next_states = np.stack([self._get_index(i+1) for i in idxs])
        actions = self.actions[idxs]
        rewards = self.rewards[idxs]
        dones = self.dones[idxs]
        return (torch.from_numpy(states).float().unsqueeze(1).to(self.device) / 255.0,
                torch.from_numpy(actions).long().to(self.device),
                torch.from_numpy(rewards).float().to(self.device),
                torch.from_numpy(next_states).float().unsqueeze(1).to(self.device) / 255.0,
                torch.from_numpy(dones.astype(np.uint8)).float().to(self.device))

# ---------- Model ----------
class ConvDQN(nn.Module):
    def __init__(self, in_frames, n_actions):
        super().__init__()
        # input shape: (batch, 1, frames, H, W) -> we will merge frames as channel dimension
        c = in_frames
        self.net = nn.Sequential(
            nn.Conv2d(c, 32, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(7*7*64, 512), nn.ReLU(),
            nn.Linear(512, n_actions)
        )

    def forward(self, x):
        # x expected: (batch, 1, frames, H, W) — collapse to (batch, frames, H, W)
        # Accept either (batch, frames, H, W) too.
        if x.dim() == 5:
            # (batch, 1, frames, H, W) -> (batch, frames, H, W)
            x = x.squeeze(1)
        return self.net(x)

# ---------- Epsilon schedule (conservative by default) ----------
def epsilon_by_frame(frame_idx, eps_start, eps_end, eps_decay):
    fraction = min(float(frame_idx) / float(eps_decay), 1.0)
    return eps_end + (eps_start - eps_end) * (1.0 - fraction)

# ---------- Training loop ----------
def train(args):
    # environment
    env = gym.make(args.env, render_mode=None) if 'render_mode' in gym.make.__code__.co_varnames else gym.make(args.env)
    env.seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    n_actions = env.action_space.n
    obs_shape = (args.img_size, args.img_size)

    device = args.device

    # replay buffer (frames stored as HxW uint8)
    rb = ReplayBuffer(args.replay_size, obs_shape, args.stack_frames, device)

    # networks
    online = ConvDQN(args.stack_frames, n_actions).to(device)
    target = ConvDQN(args.stack_frames, n_actions).to(device)
    target.load_state_dict(online.state_dict())

    optimizer = optim.Adam(online.parameters(), lr=args.lr)

    # helper to build initial stacked state
    def make_initial_stack(frame):
        processed = preprocess_frame(frame, args.img_size)
        return deque([processed] * args.stack_frames, maxlen=args.stack_frames)

    frame = env.reset()
    if isinstance(frame, tuple):
        frame = frame[0]
    frame = env.render() if False else frame  # keep compatibility
    state_stack = make_initial_stack(frame)

    episode_reward = 0.0
    all_rewards = []
    frame_idx = 0
    episode = 0
    last_save = time.time()

    pbar = trange(args.max_frames)
    obs = frame  # last raw frame

    # Warm-up: populate replay with random actions until min_replay_size
    print("Populating replay buffer with random actions...")
    while rb.size() < args.min_replay_size:
        action = env.action_space.sample()
        step = env.step(action)
        if isinstance(step, tuple) and len(step) == 5:
            next_frame, reward, terminated, truncated, info = step
            done = terminated or truncated
        else:
            next_frame, reward, done, info = step
        next_processed = preprocess_frame(next_frame, args.img_size)
        rb.add(next_processed, action, reward, done)
        if done:
            frame = env.reset()
            if isinstance(frame, tuple):
                frame = frame[0]
        else:
            frame = next_frame

    print("Starting training loop")
    env.reset()
    frame = env.reset()
    if isinstance(frame, tuple):
        frame = frame[0]
    state_stack = make_initial_stack(frame)
    obs = frame
    episode_reward = 0.0
    done = False

    for _ in pbar:
        frame_idx += 1

        # with small prob, run a fully random episode to encourage exploration
        force_random_episode = (random.random() < args.random_episode_prob and (frame_idx % 1000 != 0))

        eps = epsilon_by_frame(frame_idx, args.eps_start, args.eps_end, args.eps_decay)

        if force_random_episode:
            action = env.action_space.sample()
        else:
            if random.random() < eps:
                action = env.action_space.sample()
            else:
                # build state tensor
                state_arr = np.stack(state_stack, axis=0)  # (frames, H, W)
                state_t = torch.from_numpy(state_arr).unsqueeze(0).to(device).float() / 255.0
                q_vals = online(state_t)
                action = int(q_vals.argmax().item())

        step = env.step(action)
        if isinstance(step, tuple) and len(step) == 5:
            next_frame_raw, reward, terminated, truncated, info = step
            done = terminated or truncated
        else:
            next_frame_raw, reward, done, info = step

        next_processed = preprocess_frame(next_frame_raw, args.img_size)
        rb.add(next_processed, action, reward, done)

        state_stack.append(next_processed)
        episode_reward += reward

        # training step
        if frame_idx % args.train_freq == 0 and rb.size() >= args.min_replay_size:
            states, actions, rewards, next_states, dones = rb.sample(args.batch_size)
            # states shape: (batch, 1, frames, H, W) from buffer; we convert to (batch, frames, H, W)
            # our network expects (batch, frames, H, W)
            # Convert shapes:
            # states: currently (batch, 1, frames, H, W) because we used unsqueeze(1) earlier
            states = states.squeeze(1)
            next_states = next_states.squeeze(1)

            # Double DQN target
            with torch.no_grad():
                next_q_online = online(next_states)
                next_actions = next_q_online.argmax(dim=1, keepdim=True)
                next_q_target = target(next_states).gather(1, next_actions).squeeze(1)
                target_q = rewards + (1.0 - dones) * args.gamma * next_q_target

            q_values = online(states).gather(1, actions.unsqueeze(1)).squeeze(1)
            loss = nn.SmoothL1Loss()(q_values, target_q)

            optimizer.zero_grad()
            loss.backward()
            # gradient clipping
            nn.utils.clip_grad_norm_(online.parameters(), 10.0)
            optimizer.step()

        if frame_idx % 5000 == 0:
            print(f"[INFO] Frame: {frame_idx} | eps: {eps:.4f} | Replay size: {rb.size()} | Last reward: {episode_reward:.1f}")

        # target network update (hard update)
        if frame_idx % args.target_update_freq == 0:
            target.load_state_dict(online.state_dict())

        if done:
            all_rewards.append(episode_reward)
            pbar.set_description(f"Ep {episode} | Fr {frame_idx} | R {episode_reward:.1f} | eps {eps:.3f}")
            episode_reward = 0.0
            episode += 1
            env.reset()
            frame = env.reset()
            if isinstance(frame, tuple):
                frame = frame[0]
            state_stack = make_initial_stack(frame)
        else:
            frame = next_frame_raw

        # save model occasionally
        if frame_idx % args.save_every == 0:
            torch.save({
                'frame_idx': frame_idx,
                'model_state_dict': online.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, f"dqn_galaxian_{frame_idx}.pth")
    env.close()
    print("Training finished.")

# ---------- Argument parsing ----------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--env", type=str, default=DEFAULTS["env"])
    p.add_argument("--train-steps", type=int, default=DEFAULTS["max_frames"])
    p.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    p.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    p.add_argument("--gamma", type=float, default=DEFAULTS["gamma"])
    p.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    p.add_argument("--replay-size", type=int, default=DEFAULTS["replay_size"])
    p.add_argument("--min-replay-size", type=int, default=DEFAULTS["min_replay_size"])
    p.add_argument("--train-freq", type=int, default=DEFAULTS["train_freq"])
    p.add_argument("--target-update-freq", type=int, default=DEFAULTS["target_update_freq"])
    p.add_argument("--img-size", type=int, default=DEFAULTS["img_size"])
    p.add_argument("--stack-frames", type=int, default=DEFAULTS["stack_frames"])
    p.add_argument("--eps-start", type=float, default=DEFAULTS["eps_start"])
    p.add_argument("--eps-end", type=float, default=DEFAULTS["eps_end"])
    p.add_argument("--eps-decay", type=int, default=DEFAULTS["eps_decay"])
    p.add_argument("--random-episode-prob", type=float, default=DEFAULTS["random_episode_prob"])
    p.add_argument("--device", type=str, default=DEFAULTS["device"])
    p.add_argument("--video", action="store_true", help="Record video (may slow training)")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    # map parsed args into object-like
    class A: pass
    a = A()
    for k,v in {**DEFAULTS, **vars(args)}.items():
        setattr(a, k if not k.startswith("--") else k.lstrip("-"), v)
    # ensure attribute names consistent
    a.batch_size = args.batch_size
    a.replay_size = args.replay_size
    a.min_replay_size = args.min_replay_size
    a.train_freq = args.train_freq
    a.target_update_freq = args.target_update_freq
    a.stack_frames = args.stack_frames
    a.eps_start = args.eps_start
    a.eps_end = args.eps_end
    a.eps_decay = args.eps_decay
    a.random_episode_prob = args.random_episode_prob
    a.max_frames = args.train_steps
    a.save_every = 25000
    a.video = args.video
    a.device = args.device

    train(a)
