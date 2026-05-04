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

class dqncontroller(nn.Module):
    def __init__(self, in_features, out_features):
        super(dqncontroller, self).__init__()
        self.fc1 = nn.Linear(in_features, 512)
        self.fc2 = nn.Linear(512, out_features)

    def forward(self, x):
        x = F.relu(self.fc1(x))

        return self.fc2(x)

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

        self.controller = dqncontroller(self.observation_in_features,self.action_out_features).type(dtype)
        self.target_controller = dqncontroller(self.observation_in_features,self.action_out_features).type(dtype)
        # Construct the optimizers for controller
        self.ctrl_optimizer = optimizer_spec.constructor(self.controller.parameters(), **optimizer_spec.kwargs)
        # Construct the replay memory for controller

        self.ctrl_replay_memory = ReplayMemory(replay_memory_size)



    def select_action(self, joint_state_goal, epilson):
        sample = random.random()
        #available_actions=self.env.get_available_actions()

        if sample > epilson:
            joint_state_goal = torch.from_numpy(joint_state_goal).type(dtype)
            # Use volatile = True if variable is only used in inference mode, i.e. don’t save the history
            #max(1)[1]

            return self.controller(Variable(joint_state_goal,requires_grad=False)).data.max(0)[1].cpu()

        else:
            return torch.IntTensor([self.action_space.sample()])


    def update_controller(self, gamma=0.99, timesteps=0):
        if len(self.ctrl_replay_memory) < self.batch_size:
            return
        state_goal_batch, action_batch, next_state_goal_batch, in_reward_batch, done_mask = \
            self.ctrl_replay_memory.sample(self.batch_size)
        state_goal_batch = Variable(torch.from_numpy(state_goal_batch).type(dtype))
        action_batch = Variable(torch.from_numpy(action_batch).long())
        next_state_goal_batch = Variable(torch.from_numpy(next_state_goal_batch).type(dtype))
        in_reward_batch = Variable(torch.from_numpy(in_reward_batch).type(dtype))
        not_done_mask = Variable(torch.from_numpy(1 - done_mask)).type(dtype)
        if USE_CUDA:
            action_batch = action_batch.cuda()
        # Compute current Q value, controller takes only (state, goal) and output value for every (state, goal)-action pair
        # We choose Q based on action taken.Q_value for state-goal-action
        #(state,action)choose the Q value based on the action in action_batch
        current_Q_values = self.controller(state_goal_batch).gather(1, action_batch.unsqueeze(1))
        current_Q_values=current_Q_values.reshape(-1)
        # Compute next Q value based on which goal gives max Q values
        # Detach variable from the current graph since we don't want gradients for next Q to propagated
        # from here, we implement the DDQN 
        a_prime=self.controller(state_goal_batch).max(1)[1]
        next_q_value=self.target_controller(next_state_goal_batch).detach().gather(1,a_prime.unsqueeze(1))
        next_q_value=next_q_value.reshape(-1)
        next_Q_values = not_done_mask * next_q_value
        # Compute the target of the current Q values
        target_Q_values = in_reward_batch + (gamma * next_Q_values)
        # Compute Bellman error (using Huber loss)
        loss = F.smooth_l1_loss(current_Q_values, target_Q_values)

        # Copy Q to target Q before updating parameters of Q
        if timesteps %50==0:
            self.target_controller.load_state_dict(self.controller.state_dict())
        # Optimize the model
        self.ctrl_optimizer.zero_grad()
        loss.backward()
        for param in self.controller.parameters():
            param.grad.data.clamp_(-1, 1)
        self.ctrl_optimizer.step()

    def save_model(self):# should add save the best model (unfinished)      
        torch.save(self.controller.state_dict(),self.control_path)
    
    def load(self):
        self.controller.load_state_dict(torch.load(self.control_path))

