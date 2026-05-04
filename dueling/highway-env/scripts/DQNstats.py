import gym
#from utils import record_videos, show_videos
from utils.plotting import plot_episode_stats, plot_visited_states
from statistics import mean
import numpy as np
import matplotlib.pyplot as plt
from utils import plottingstats
import highway_env
import torch.optim as optim
import pandas as pd
from statistics import mean
from dqnmodel import DQN, OptimizerSpec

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
    
    num_episodes=10
    stats = plottingstats.EpisodestatsStats(
        episode_lengths=np.zeros(num_episodes),  # The lengths of each episode
        episode_rewards=np.zeros(num_episodes),  # The total extrinsic reward in each episode
        episode_trap=np.zeros(num_episodes),
        epiode_crash_reason=[],  # This will store lists
        episode_average_speed=np.zeros(num_episodes),  # The average speed in each episode
        episode_distance=np.zeros(num_episodes),  # The driving distance in each episode
        episode_crash=np.zeros(num_episodes),  # The episode is end by time or crash
    )
    def record_episode(done, reward, i_episode, env, episode_rewards, episode_speed, stats=stats):
        if done:
            stats.episode_lengths[i_episode] = env.steps
            stats.episode_crash[i_episode] = env.reach_end_crash()
            #trap=env.out_of_trap
            stats.episode_trap[i_episode] =env.out_of_trap()
            reason = env.crash_reason()
            stats.epiode_crash_reason.append(reason)  # Append to list instead of assigning
            stats.episode_average_speed[i_episode] = mean(episode_speed)
            stats.episode_rewards[i_episode] = sum(episode_rewards)
            stats.episode_distance[i_episode] = stats.episode_average_speed[i_episode] * stats.episode_lengths[i_episode]
        else:
            episode_rewards.append(reward)
            episode_speed.append(env.vehicle.speed * np.cos(env.vehicle.heading))
    crash=0
    for i_episode in range(num_episodes):
        accu_reward=0
        reward=0
        current_state = env.reset()
        current_state=current_state.reshape(-1)
        done = False
        episode_rewards = []
        episode_speed = []  

        episode_length=0
        while not done:
            new_current_state=np.concatenate([current_state,[env.lat_center()],[env.vehicle.on_road]])  
            action = model1.select_action(new_current_state,epsilon=0)
            next_state, reward1, done, info = env.step(action)
            episode_length+=1
            next_state=next_state.reshape(-1)
            current_state=next_state
            #print(reward1)
            #print(episode_length)
            if env.reach_end_crash():
                crash=crash+1 
                print(crash)
            record_episode(done=done, reward=reward1, i_episode=i_episode, env=env, episode_rewards=episode_rewards, episode_speed=episode_speed)
        env.close()
    stats_dict = {
        'episode_lengths': stats.episode_lengths,
        'episode_rewards': stats.episode_rewards,
        'episode_trap': stats.episode_trap,
        'epiode_crash_reason': stats.epiode_crash_reason,
        'episode_average_speed': stats.episode_average_speed,
        'episode_distance': stats.episode_distance,
        'episode_crash': stats.episode_crash,
    }

    # Create DataFrame
    stats_df = pd.DataFrame(stats_dict)

    # Save to CSV
    stats_savepath = 'stats2.csv'
    stats_df.to_csv(stats_savepath, index=False)

