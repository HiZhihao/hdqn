from re import X
import numpy as np
import random
from collections import namedtuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.autograd as autograd
import gym
from utils.replay_memory import ReplayMemory, Transition
import functools
import itertools
from typing import TYPE_CHECKING, Optional, Union, Tuple, Callable, List
from gym import spaces
import numpy as np

from highway_env import utils
from highway_env.utils import Vector
from highway_env.vehicle.behavior import IDMVehicle
from highway_env.vehicle.dynamics import BicycleVehicle
from highway_env.vehicle.kinematics import Vehicle
from highway_env.vehicle.controller import MDPVehicle
from highway_env.envs.common.action import GOAL
if TYPE_CHECKING:
    from highway_env.envs.common.abstract import AbstractEnv
USE_CUDA = torch.cuda.is_available()
dtype = torch.cuda.FloatTensor if torch.cuda.is_available() else torch.FloatTensor

class DuelingMLP(nn.Module):
    def __init__(self, in_features, num_actions):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(in_features, 512), nn.ReLU(),
        )
        self.value = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 1)
        )
        self.advantage = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, num_actions)
        )

    def forward(self, x):
        z = self.feature(x)              # x 可是 [A] 或 [B,A_in]
        V = self.value(z)                # [1] 或 [B,1]
        A = self.advantage(z)            # [A] 或 [B,A]
        A_norm = A - A.mean(dim=-1, keepdim=True)   # 关键改动：dim=-1
        Q = V + A_norm                   # 广播到 [A] 或 [B,A]
        return Q

class Variable(autograd.Variable):
    def __init__(self, data, *args, **kwargs):
        if USE_CUDA:
            data = data.cuda()
        super(Variable, self).__init__(data, *args, **kwargs)

OptimizerSpec = namedtuple("OptimizerSpec", ["constructor", "kwargs"])


class DQN():
    """
     The Hierarchical-DQN Agent
     Parameters
     ----------
        optimizer_spec: OptimizerSpec
            Specifying the constructor and kwargs, as well as learning rate schedule
            for the optimizer
        num_goal: int
            The number of goal that agent can choose from
        num_action: int
            The number of action that agent can choose from
        replay_memory_size: int
            How many memories to store in the replay memory.
        batch_size: int
            How many transitions to sample each time experience is replayed.
    """
    def __init__(self,

                 env,
                 optimizer_spec,
                 replay_memory_size=10000,
                 batch_size=128):
        ###############
        # BUILD MODEL #
        ###############
        self.env=env
        self.batch_size = batch_size
        self.observation_space = env.observation_space
        self.action_space = env.action_space
        self.control_path='dqncontroller.pth'
        self.action_out_features = env.action_space.n # aciton space

        self.observation_in_feature = np.zeros(env.observation_space.shape)  
        self.observation_in_features = sum(len(row) for row in self.observation_in_feature)+2 #observation space

        self.controller = DuelingMLP(self.observation_in_features, self.action_out_features).type(dtype)
        self.target_controller = DuelingMLP(self.observation_in_features, self.action_out_features).type(dtype)
        self.ctrl_optimizer = optimizer_spec.constructor(self.controller.parameters(), **optimizer_spec.kwargs)
        # Construct the replay memory for controller

        self.ctrl_replay_memory = ReplayMemory(replay_memory_size)



    def select_action(self, joint_state_goal, epsilon):
        if random.random() > epsilon:
            s = torch.from_numpy(joint_state_goal).type(dtype)
            with torch.no_grad():
                q = self.controller(s)       # 现在 forward 同时支持 1D/2D
                if q.dim() == 2:             # 若是 [1, A]，压成 [A]
                    q = q.squeeze(0)
            return int(q.argmax().item())
        else:
            return int(self.action_space.sample())

    def update_controller(self, gamma=0.99, timesteps=0):
        if len(self.ctrl_replay_memory) < self.batch_size:
            return

        state_goal_batch, action_batch, next_state_goal_batch, in_reward_batch, done_mask = \
            self.ctrl_replay_memory.sample(self.batch_size)

        state_goal_batch      = torch.from_numpy(state_goal_batch).type(dtype)
        action_batch          = torch.from_numpy(action_batch).long()
        next_state_goal_batch = torch.from_numpy(next_state_goal_batch).type(dtype)
        in_reward_batch       = torch.from_numpy(in_reward_batch).type(dtype)
        not_done_mask         = torch.from_numpy(1 - done_mask).type(dtype)

        if USE_CUDA:
            action_batch = action_batch.cuda()

        # Q(s,a)
        current_Q_values = self.controller(state_goal_batch).gather(1, action_batch.unsqueeze(1)).squeeze(1)

        # -------- 这里是「普通 DQN」的目标计算 --------
        # max_a' Q_target(s', a')
        next_q_value = self.target_controller(next_state_goal_batch).detach().max(1)[0]
        next_Q_values = not_done_mask * next_q_value
        target_Q_values = in_reward_batch + gamma * next_Q_values
        # ---------------------------------------------

        loss = F.smooth_l1_loss(current_Q_values, target_Q_values)

        if timesteps % 50 == 0:
            self.target_controller.load_state_dict(self.controller.state_dict())

        self.ctrl_optimizer.zero_grad()
        loss.backward()
        for p in self.controller.parameters():
            p.grad.data.clamp_(-1, 1)
        self.ctrl_optimizer.step()


    def save_model(self):# should add save the best model (unfinished)      
        torch.save(self.controller.state_dict(),self.control_path)
    

    def load(self):
        self.controller.load_state_dict(torch.load(self.control_path))
