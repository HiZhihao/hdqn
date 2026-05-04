import gym
from gym.wrappers import RecordVideo,RecordEpisodeStatistics
#from utils import record_videos, show_videos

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
    #env2 = gym.make("merge-v0")
    #env3 = gym.make("roundabout-v0")
    #env4 = gym.make("intersection-v0")
    NUM_EPISODES = 1000 #  has to be integer multiple of mean number 
    BATCH_SIZE = 64


    GAMMA = 0.99
    REPLAY_MEMORY_SIZE = 100000
    LEARNING_RATE = 5e-4




    optimizer_spec = OptimizerSpec(
    constructor=optim.Adam,
    kwargs=dict(lr=LEARNING_RATE),
    )
    #env5 = gym.make("racetrack-v0")
   
    # Run the trained model and record video
    #model=[]
    
    model1 = hDQN( env=env1,   
    optimizer_spec=optimizer_spec,
    replay_memory_size=REPLAY_MEMORY_SIZE,
    batch_size=BATCH_SIZE,)
    
    model1.load()
    #model2 = DQN.load("highway_dqn/best_model", env=env2)
    #model3 = DQN.load("highway_dqn/best_model", env=env3)

    #model4 = DQN.load("highway_dqn/best_model", env=env4)
    
    #model5 = DQN.load("highway_dqn/best_model", env=env5)
    
    env = RecordVideo(env1, video_folder="videos", episode_trigger=lambda e: True, name_prefix="DQN4e_model")
    #env=RecordEpisodeStatistics(env,deque_size=500)
    env.unwrapped.set_record_video_wrapper(env)
    env.configure({"simulation_frequency": 15})  # Higher FPS for rendering
    for i in range(10):
        accu_reward=0
        reward=0
        done = False
 
        current_state = env.reset()
        while not done:
            # Predict
            current_state=current_state.reshape(-1)
            goal=model1.select_goal(current_state,epilson=0)
            goal_1=model1.env.action_type.GOALS_ALL[int(goal)]
            print("set"+goal_1)
            env.set_goal(goal_1)
            encoded_goal = env.encode_goal(goal)
            next_state, reward1, done, info = env.step(goal)
            print("mark2")
            '''
            print(env.vehicle.lane_index)
            print(env.vehicle.goal_lane_index)
            print(env.vehicle.speed)
            print(env.vehicle.goal_speed)'''
            print(env.vehicle.speed)

            next_state=next_state.reshape(-1)
            current_state=next_state
            if not reward1==None:
                reward=reward1
            accu_reward=accu_reward+reward1
            #print(accu_reward)
            # Render
            env.render(reward=reward,accu_reward=accu_reward, goal_1=goal_1 )
        env.close()