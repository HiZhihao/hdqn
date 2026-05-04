import gym
from gym.wrappers import RecordVideo,RecordEpisodeStatistics
#from utils import record_videos, show_videos

from stable_baselines3 import DQN
from tqdm.notebook import trange
import highway_env
import os
from utils.plotting import plot_episode_stats, plot_visited_states
from statistics import mean
import pygame
import numpy as np
import matplotlib.pyplot as plt
from utils import plotting
from stable_baselines3.common import results_plotter

from dqnmodel import DQN, OptimizerSpec
import torch.optim as optim

if __name__ == '__main__':
    env = gym.make("highway-fast-v0")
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
    
    num_episodes=100
    stats = plotting.EpisodestatsStats(
    episode_lengths=np.zeros(num_episodes),# The lengths of each episode
    episode_rewards=np.zeros(num_episodes),# the total extrinsic reward in each episode
    #episode_goal_reached_times=np.zeros(5,num_episodes),# the number of goal reached time in each epsiode
    episode_average_speed=np.zeros(num_episodes),#the evarage speed in each episode
    episode_distance=np.zeros(num_episodes),# the driving distance in each episode
    episode_crash=np.zeros(num_episodes),# the episode is end by time or crash
    episode_trap=np.zeros(num_episodes)
    #episode_ends=np.zeros(num_episodes),# if the goal reached and accident return 1
    )
    for i_episode in range(num_episodes):
        accu_reward=0
        reward=0
        current_state = env.reset()
        current_state=current_state.reshape(-1)
        done = False
        totalspeed=0
        print(i_episode)
        episode_length=0
        while not done:
            new_current_state=np.concatenate([current_state,[env.lat_center()],[env.vehicle.on_road]])  
            action = model1.select_action(new_current_state,epilson=0)
            next_state, reward1, done, info = env.step(action)
            episode_length+=1
            next_state=next_state.reshape(-1)
            current_state=next_state
            totalspeed+=env.egovehiclespeed()
            stats.episode_rewards[i_episode]+= reward1
            if done==True:
                stats.episode_lengths[i_episode]=episode_length
                stats.episode_crash[i_episode]=env.reach_end_crash()
                stats.episode_average_speed[i_episode]=totalspeed/episode_length
                stats.episode_distance[i_episode]=stats.episode_average_speed[i_episode]*stats.episode_lengths[i_episode]
                stats.episode_trap[i_episode]==env.out_of_trap()
            env.close()
    fig1, fig2, fig3, fig4, fig5,fig6=plot_episode_stats(stats)
    stats_savepath='stats.csv'
    np.savetxt(stats_savepath,stats,delimiter=",")
    fig1.savefig('1.png')
    fig2.savefig('2.png')
    fig3.savefig('3.png')
    fig4.savefig('4.png')
    fig5.savefig('5.png')
    fig6.savefig('6.png')

