from operator import truediv
from pickle import TRUE
import gym
#from utils import record_videos, show_videos
from utils.plotting import plot_episode_stats, plot_visited_states
from statistics import mean
import numpy as np
import matplotlib.pyplot as plt
from utils import plotting
from dqnmodel import DQN, OptimizerSpec
import torch.optim as optim
import pandas as pd
from gym.wrappers import RecordVideo
if __name__ == '__main__':
    # Create the environment

    env = gym.make("highway-fast-v0")
    LEARNING_RATE = 5e-4
    optimizer_spec = OptimizerSpec(
    constructor=optim.Adam,
    kwargs=dict(lr=LEARNING_RATE),)  
    model1 = DQN( env=env,   
    optimizer_spec=optimizer_spec)
    model1.load()
    # store the data for each episode and timestep 
    episode_data=[]

    num_episodes=20
    for i_episode in range(num_episodes):
        accu_reward=0
        reward=0
        current_state = env.reset()
        done = False
        totalspeed=0
        timestep = 0
        print(i_episode)
        while not done:
            current_state=current_state.reshape(-1)
            joint_state_goal = np.concatenate([current_state,[env.lat_center()],[env.vehicle.on_road]])
            action = model1.select_action(joint_state_goal,epilson=0)
            next_state, reward1, done, info = env.step(action)         
            current_state=next_state
            timestep += 1
            episode_data.append((i_episode, timestep, env.egovehiclespeed(), reward1,env.egovehicleacceleration(),env.reach_end_crash()))              
        env.close()
    stats_df = pd.DataFrame(episode_data, columns=['Episode', 'Time Step', 'Velocity', 'Reward',"Acceleration","Reachend"])
    csv_file_path='profile.csv'
    stats_df.to_csv(csv_file_path, index=False)




