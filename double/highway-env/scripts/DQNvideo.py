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

from dqnmodel import DQN, OptimizerSpec
from dqn import dqn_learning
from utils.plotting import plot_training_episode_stats
from utils.schedule import LinearSchedule

if __name__ == '__main__':
    # Create the environment

    env = gym.make("highway-fast-v0")
    #env2 = gym.make("merge-v0")
    #env3 = gym.make("roundabout-v0")
    #env4 = gym.make("intersection-v0")
    NUM_EPISODES = 5000 #  has to be integer multiple of mean number 
    BATCH_SIZE = 64


    GAMMA = 0.95
    REPLAY_MEMORY_SIZE = 100000
    LEARNING_RATE = 2.5e-4




    optimizer_spec = OptimizerSpec(
    constructor=optim.Adam,
    kwargs=dict(lr=LEARNING_RATE),
    )
    env = gym.make("highway-fast-v0")
    model1 = DQN(
    env=env,
    optimizer_spec=optimizer_spec,
    replay_memory_size=REPLAY_MEMORY_SIZE,
    batch_size=BATCH_SIZE,
)
    

    
    model1.load()
    #model2 = DQN.load("highway_dqn/best_model", env=env2)
    #model3 = DQN.load("highway_dqn/best_model", env=env3)

    #model4 = DQN.load("highway_dqn/best_model", env=env4)
    
    #model5 = DQN.load("highway_dqn/best_model", env=env5)
    
    env = RecordVideo(env, video_folder="videos", episode_trigger=lambda e: True, name_prefix="DQN4e_model")
    #env=RecordEpisodeStatistics(env,deque_size=500)
    env.unwrapped.set_record_video_wrapper(env)
   # Higher FPS for rendering
    for i in range(10):
        accu_reward=0
        reward=0
        done = False
        episodelength=0
        current_state = env.reset()
        current_state=current_state.reshape(-1)

        while not done:
            new_current_state=np.concatenate([current_state,[env.lat_center()],[env.vehicle.on_road]])  
            action = model1.select_action(new_current_state,epilson=0)
            next_state, reward1, done, info = env.step(action)
            next_state=next_state.reshape(-1)
            current_state=next_state
            episodelength=episodelength+1
            if not reward1==None:
                reward=reward1
            accu_reward=accu_reward+reward1
            print(accu_reward)
            # Render
            env.render(reward=episodelength,accu_reward=accu_reward)
            
        env.close()