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

def one_hot_goal(goal):
    vector=np.zeros(5)
    vector[goal-1]=1
    return vector

class Variable(autograd.Variable):
    def __init__(self, data, *args, **kwargs):
        if USE_CUDA:
            data = data.cuda()
        super(Variable, self).__init__(data, *args, **kwargs)

class MetaController(nn.Module):
    def __init__(self,in_features, out_features):

        super(MetaController, self).__init__()
        self.fc1 = nn.Linear(in_features, 512)
        self.fc2 = nn.Linear(512, out_features)

    def forward(self, x):
        x = F.relu(self.fc1(x))

        return self.fc2(x)

class Controller(nn.Module):
    def __init__(self, in_features, out_features):

        super(Controller, self).__init__()
        self.fc1 = nn.Linear(in_features, 512)
        self.fc2 = nn.Linear(512, out_features)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)

OptimizerSpec = namedtuple("OptimizerSpec", ["constructor", "kwargs"])

class hDQN():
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
        # --- env & spaces ---
        self.env = env
        self.batch_size = batch_size
        self.observation_space = env.observation_space
        self.action_space = env.action_space
        self.meta_path = 'meta_controller.pth'
        self.control_path = 'controller.pth'
        self.action_out_features = env.action_space.n  # discrete low-level actions

        # --- observation dim ---
        shape = getattr(env.observation_space, "shape", None)
        assert shape is not None, "env.observation_space.shape is None; flatten or adapt first."
        self.observation_in_features = int(np.prod(shape))

        # --- goal feature dim: use env.goal_diff() (2 dims: lane & speed error) ---
        try:
            _gf = np.asarray(env.goal_diff(), dtype=np.float32).reshape(-1)
            self.goal_feat_dim = int(_gf.size)  # expected 2
        except Exception:
            self.goal_feat_dim = 2

        # --- low-level input dim: state + goal errors ---
        self.state_goal_features = self.observation_in_features + self.goal_feat_dim

        # --- number of high-level discrete goals ---
        if hasattr(env.action_type, "GOALS_ALL"):
            self.GOAL_out_features = len(env.action_type.GOALS_ALL)
        else:
            self.GOAL_out_features = 9

        # --- networks ---
        self.meta_controller = MetaController(self.observation_in_features, self.GOAL_out_features).type(dtype)
        self.target_meta_controller = MetaController(self.observation_in_features, self.GOAL_out_features).type(dtype)

        self.controller = Controller(self.state_goal_features, self.action_out_features).type(dtype)
        self.target_controller = Controller(self.state_goal_features, self.action_out_features).type(dtype)

        # --- optimizers & replay ---
        self.meta_optimizer = optimizer_spec.constructor(self.meta_controller.parameters(), **optimizer_spec.kwargs)
        self.ctrl_optimizer  = optimizer_spec.constructor(self.controller.parameters(), **optimizer_spec.kwargs)

        self.meta_replay_memory = ReplayMemory(replay_memory_size)
        self.ctrl_replay_memory = ReplayMemory(replay_memory_size)

        # --- HIRO defaults ---
        self.c = 10        # high-level option horizon
        self.sg_eps = 0.05 # early-stop threshold on mean(goal_diff)

    def select_goal(self, state, epsilon=0.0):
        if random.random() > epsilon:
            state_t = torch.from_numpy(state).type(dtype)
            goal_idx = self.meta_controller(Variable(state_t, requires_grad=False)).data.max(0)[1].cpu().item()
            return int(goal_idx)
        else:
            return int(random.randrange(self.GOAL_out_features))

    def select_action(self, joint_state_goal, epsilon):
        if random.random() > epsilon:
            x = torch.from_numpy(joint_state_goal).type(dtype)
            a = self.controller(Variable(x, requires_grad=False)).data.max(0)[1].cpu().item()
            return int(a)
        else:
            return int(self.action_space.sample())



    def update_controller(self, gamma=0.9, timesteps=0):
        if len(self.ctrl_replay_memory) < self.batch_size:
            return
        s_g, a, s_next_g, r_int, done = self.ctrl_replay_memory.sample(self.batch_size)

        s_g       = Variable(torch.from_numpy(s_g).type(dtype))
        a         = Variable(torch.from_numpy(a).long())
        s_next_g  = Variable(torch.from_numpy(s_next_g).type(dtype))
        r_int     = Variable(torch.from_numpy(r_int).type(dtype))
        not_done  = Variable(torch.from_numpy(1 - done)).type(dtype)
        if USE_CUDA: a = a.cuda()

        # Q(s,a)
        q = self.controller(s_g).gather(1, a.unsqueeze(1)).reshape(-1)

        # Double DQN: a' = argmax_a Q(s', a; online)
        with torch.no_grad():
            a_prime = self.controller(s_next_g).max(1)[1]
            next_q  = self.target_controller(s_next_g).gather(1, a_prime.unsqueeze(1)).reshape(-1)
            target  = r_int + gamma * not_done * next_q

        loss = F.smooth_l1_loss(q, target)

        if timesteps % 50 == 0:
            self.target_controller.load_state_dict(self.controller.state_dict())

        self.ctrl_optimizer.zero_grad()
        loss.backward()
        for p in self.controller.parameters():
            p.grad.data.clamp_(-1, 1)
        self.ctrl_optimizer.step()

    def update_meta_controller(self, gamma=0.9, timesteps=0):
        if len(self.meta_replay_memory) < self.batch_size:
            return
        s, a, s_next, r_ext, done = self.meta_replay_memory.sample(self.batch_size)

        s       = Variable(torch.from_numpy(s).type(dtype))
        a       = Variable(torch.from_numpy(a).long())
        s_next  = Variable(torch.from_numpy(s_next).type(dtype))
        r_ext   = Variable(torch.from_numpy(r_ext).type(dtype))
        not_done = Variable(torch.from_numpy(1 - done)).type(dtype)
        if USE_CUDA: a = a.cuda()

        q = self.meta_controller(s).gather(1, a.unsqueeze(1)).reshape(-1)

        with torch.no_grad():
            a_prime = self.meta_controller(s_next).max(1)[1]
            next_q  = self.target_meta_controller(s_next).gather(1, a_prime.unsqueeze(1)).reshape(-1)
            target  = r_ext + gamma * not_done * next_q

        loss = F.smooth_l1_loss(q, target)

        if timesteps % 50 == 0:
            self.target_meta_controller.load_state_dict(self.meta_controller.state_dict())

        self.meta_optimizer.zero_grad()
        loss.backward()
        for p in self.meta_controller.parameters():
            p.grad.data.clamp_(-1, 1)
        self.meta_optimizer.step()

 
    def save_model(self):# should add save the best model (unfinished)

        torch.save(self.controller.state_dict(),self.control_path)
        torch.save(self.meta_controller.state_dict(),self.meta_path)
        

    def load2(self):
        self.meta_controller.load_state_dict(torch.load(self.meta_path))
        self.controller.load_state_dict(torch.load(self.control_path))    

    def predict(self,observation):
        observation=observation.reshape(-1)
        if self.env.goal_reached(self.previous_goal) or self.previous_goal==None:
            print("previous_goal_reached{}".format(self.env.goal_reached(self.previous_goal)))
            self.previous_goal=self.select_goal(observation,epilson=0)
            self.env.set_goal(self.previous_goal)
            print("set_lane")
            encoded_goal=self.previous_goal.reshape(-1)

        else:
            print("previous_goal_reached{}".format(self.env.goal_reached(self.previous_goal)))
            encoded_goal=self.previous_goal.reshape(-1)     
        encoded_goal1=one_hot_goal(encoded_goal)
        joint_state_goal = np.concatenate([observation, encoded_goal1])
        action=self.select_action(joint_state_goal,epilson=0)
        return joint_state_goal,action, self.previous_goal