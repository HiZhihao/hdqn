# dqnmodel.py

import os
import random
from collections import namedtuple
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------
# 设备管理
# ----------------------------
def pick_device() -> torch.device:
    if torch.cuda.is_available():
        try:
            # 触发一次小 GEMM，验证 cuBLAS 可用
            a = torch.randn(8, 8, device="cuda")
            b = torch.randn(8, 8, device="cuda")
            _ = a @ b
            print("[INFO] Using CUDA")
            return torch.device("cuda")
        except Exception as e:
            print(f"[WARN] CUDA available but not usable ({e}); fall back to CPU.")
    print("[INFO] Using CPU")
    return torch.device("cpu")


# ----------------------------
# 简单的两层 MLP 控制器
# （如需 Dueling，可很容易替换）
# ----------------------------
class DQNController(nn.Module):
    def __init__(self, in_features: int, out_actions: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, 512)
        self.fc2 = nn.Linear(512, out_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 统一成 [B, D]
        if x.dim() == 1:
            x = x.unsqueeze(0)
        x = F.relu(self.fc1(x))
        q = self.fc2(x)  # [B, A]
        return q


# ----------------------------
# DQN 专用回放
# ----------------------------
class DQNReplayMemory:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.memory = []
        self.position = 0

    def push(self, state, action, next_state, reward, done):
        s = np.asarray(state, dtype=np.float32).reshape(-1)
        ns = np.asarray(next_state, dtype=np.float32).reshape(-1)
        a = int(action)
        r = float(reward)
        d = bool(done)

        if len(self.memory) < self.capacity:
            self.memory.append(None)
        self.memory[self.position] = (s, a, ns, r, d)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size: int):
        batch = random.sample(self.memory, batch_size)
        state_batch = np.stack([b[0] for b in batch], axis=0)          # [B, D]
        action_batch = np.array([b[1] for b in batch], dtype=np.int64) # [B]
        next_state_batch = np.stack([b[2] for b in batch], axis=0)     # [B, D]
        reward_batch = np.array([b[3] for b in batch], dtype=np.float32)  # [B]
        done_mask = np.array([b[4] for b in batch], dtype=np.uint8)       # [B], 1=done
        return state_batch, action_batch, next_state_batch, reward_batch, done_mask

    def __len__(self):
        return len(self.memory)


OptimizerSpec = namedtuple("OptimizerSpec", ["constructor", "kwargs"])


# ----------------------------
# DQN Agent
# ----------------------------
class DQN:
    """
    纯 DQN（带目标网络）。若想改成 Double DQN，只需在 update 中替换两行（已标注）。
    """

    def __init__(
        self,
        env,
        optimizer_spec: OptimizerSpec,
        replay_memory_size: int = 10000,
        batch_size: int = 128,
        gamma: float = 0.99,
        target_update_every: int = 50,
        ckpt_path: str = "dqncontroller.pth",
    ):
        self.env = env
        self.device = pick_device()

        self.batch_size = batch_size
        self.gamma = float(gamma)
        self.target_update_every = int(target_update_every)
        self.ckpt_path = ckpt_path

        # 动作数
        if not hasattr(env.action_space, "n"):
            raise ValueError("This DQN expects a discrete action space (env.action_space.n).")
        self.num_actions = int(env.action_space.n)

        # 输入维度：obs 展平 + 你在外部追加的两个标量（lat_center, on_road）
        obs_shape = getattr(env.observation_space, "shape", None)
        if obs_shape is None:
            raise ValueError("env.observation_space.shape is None; cannot infer input dim.")
        self.obs_dim = int(np.prod(obs_shape))
        self.observation_in_features = self.obs_dim + 2  # +2: lat_center, on_road

        # 网络
        self.controller = DQNController(self.observation_in_features, self.num_actions).to(self.device)
        self.target_controller = DQNController(self.observation_in_features, self.num_actions).to(self.device)
        self.target_controller.load_state_dict(self.controller.state_dict())

        # 优化器
        self.ctrl_optimizer = optimizer_spec.constructor(self.controller.parameters(), **optimizer_spec.kwargs)

        # 回放
        self.ctrl_replay_memory = DQNReplayMemory(replay_memory_size)

    # ------------------------
    # 动作选择（评估/训练通用）
    # ------------------------
    def select_action(self, joint_state, epsilon):
        """
        joint_state: 已在外部拼好的 [obs_flat, lat_center, on_road]
        返回：int 动作
        """
        if random.random() < float(epsilon):
            return int(self.env.action_space.sample())

        s = torch.from_numpy(np.asarray(joint_state, dtype=np.float32)).to(self.device)
        with torch.no_grad():
            q = self.controller(s)  # [1, A] or [A]
            if q.dim() == 2:
                a = int(q.argmax(dim=1).item())
            else:
                a = int(q.argmax().item())
        return a

    # ------------------------
    # 参数更新
    # ------------------------
    def update_controller(self, gamma: Optional[float] = None, timesteps: int = 0):
        if len(self.ctrl_replay_memory) < self.batch_size:
            return

        g = float(gamma) if gamma is not None else self.gamma

        state_batch, action_batch, next_state_batch, reward_batch, done_mask = \
            self.ctrl_replay_memory.sample(self.batch_size)

        # to tensor
        state_t = torch.from_numpy(state_batch).to(self.device)               # [B, D]
        action_t = torch.from_numpy(action_batch).to(self.device)             # [B]
        next_state_t = torch.from_numpy(next_state_batch).to(self.device)     # [B, D]
        reward_t = torch.from_numpy(reward_batch).to(self.device)             # [B]
        not_done_t = torch.from_numpy(1 - done_mask).float().to(self.device)  # [B]

        # Q(s,a)
        q_values = self.controller(state_t)                                   # [B, A]
        current_Q = q_values.gather(1, action_t.unsqueeze(1)).squeeze(1)     # [B]

        # -------- 普通 DQN 目标（max over target net）--------
        with torch.no_grad():
            next_q_max = self.target_controller(next_state_t).max(dim=1)[0]   # [B]
            target_Q = reward_t + g * not_done_t * next_q_max                 # [B]
        # -------- 如果想用 Double DQN，替换为： -------------
        # with torch.no_grad():
        #     a_prime = self.controller(next_state_t).argmax(dim=1, keepdim=True)    # [B,1]
        #     next_q = self.target_controller(next_state_t).gather(1, a_prime).squeeze(1)
        #     target_Q = reward_t + g * not_done_t * next_q
        # ---------------------------------------------------

        loss = F.smooth_l1_loss(current_Q, target_Q)

        self.ctrl_optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪（可选）
        for p in self.controller.parameters():
            if p.grad is not None:
                p.grad.data.clamp_(-1, 1)
        self.ctrl_optimizer.step()

        # 同步目标网络
        if self.target_update_every > 0 and (timesteps % self.target_update_every == 0):
            self.target_controller.load_state_dict(self.controller.state_dict())

    # ------------------------
    # 模型存取
    # ------------------------
    def save_model(self, path: Optional[str] = None):
        path = path or self.ckpt_path
        torch.save(self.controller.state_dict(), path)
        print(f"[SAVE] controller -> {path}")

    def load(self, path: Optional[str] = None):
        path = path or self.ckpt_path
        state = torch.load(path, map_location=self.device)
        self.controller.load_state_dict(state)
        print(f"[LOAD] controller <- {path}")
