import gym
from gym.wrappers import RecordVideo
#from utils import record_videos, show_videos
#import pyglet
from tqdm.notebook import trange
import highway_env
import os

import pygame
import numpy as np
import matplotlib.pyplot as plt
import torch.optim as optim
from stable_baselines3.common import results_plotter
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.results_plotter import load_results, ts2xy, plot_results
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.callbacks import BaseCallback
from agents.hdqn_mdp import hDQN, OptimizerSpec
from hdqn import hdqn_learning, one_hot_goal


if __name__ == '__main__':
    # Create the environment

    env1 = gym.make("highway-fast-v0")
    BATCH_SIZE = 64
    REPLAY_MEMORY_SIZE = 50000
    LEARNING_RATE = 5e-4




    optimizer_spec = OptimizerSpec(
    constructor=optim.Adam,
    kwargs=dict(lr=LEARNING_RATE),
    )
    
    model1 = hDQN( env=env1,   
    optimizer_spec=optimizer_spec,
    replay_memory_size=REPLAY_MEMORY_SIZE,
    batch_size=BATCH_SIZE,)
    
    model1.load2()

    env = RecordVideo(env1, video_folder="videos", episode_trigger=lambda e: True, name_prefix="DQN4e_model")



    for i in range(10):
        accu_reward=0
        reward=0
        done = False
        total_timestep =0
        current_state = env.reset()
        while not done:
            # Predict
            current_state=current_state.reshape(-1)
            goal=model1.select_goal(current_state,epilson=0)
            goal_2=model1.env.action_type.GOALS_ALL[int(goal)]
            env.set_goal(goal_2)
            goal_diff= env.addicitional_obs()
            goal_2=env.explain_goal(goal_2)
            print(goal_diff)
            goal_reached = False
            joint_state_goal = np.concatenate([current_state, goal_diff])
            action = model1.select_action(joint_state_goal,epilson=0)
            next_state, reward1, done, info = env.step(action)
            total_timestep += 1
            print("mark2")
            print(env.vehicle.lane_index)
            print(env.vehicle.target_lane_index)
            print(env.vehicle.speed)
            print(env.vehicle.target_speed)
            current_state=next_state
            if not reward1==None:
                reward=reward1
            accu_reward=accu_reward+reward1
            #print(accu_reward)
            # Render
            env.render(reward=reward,accu_reward=accu_reward, goal_1=goal_2,speed=env.vehicle.speed,target_speed=env.vehicle.target_speed)
        env.close()


