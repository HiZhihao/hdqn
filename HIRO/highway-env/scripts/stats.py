import gym
#from utils import record_videos, show_videos
from utils.plotting import plot_episode_stats, plot_visited_states
from statistics import mean
import numpy as np
import matplotlib.pyplot as plt
from utils import plotting
from agents.hdqn_mdp import hDQN, OptimizerSpec
import torch.optim as optim

if __name__ == '__main__':
    # Create the environment

    env = gym.make("highway-fast-v0")
    LEARNING_RATE = 5e-4
    optimizer_spec = OptimizerSpec(
    constructor=optim.Adam,
    kwargs=dict(lr=LEARNING_RATE),)  
    model1 = hDQN( env=env,   
    optimizer_spec=optimizer_spec)
    model1.load()

    num_episodes=20
    stats = plotting.EpisodestatsStats(
    episode_lengths=np.zeros(num_episodes),# The lengths of each episode
    episode_rewards=np.zeros(num_episodes),# the total extrinsic reward in each episode
    #episode_goal_reached_times=np.zeros(5,num_episodes),# the number of goal reached time in each epsiode
    episode_average_speed=np.zeros(num_episodes),#the evarage speed in each episode
    episode_distance=np.zeros(num_episodes),# the driving distance in each episode
    episode_crash=np.zeros(num_episodes),# the episode is end by time or crash
    #episode_ends=np.zeros(num_episodes),# if the goal reached and accident return 1

    )

    def record_episode(done,reward,i_episode,env,episode_rewards,episode_speed,stats=stats,):

        if done==True:
            stats.episode_lengths[i_episode]=env.steps
            stats.episode_crash[i_episode]=env.vehicle.crashed
            stats.episode_average_speed[i_episode]=mean(episode_speed)
            stats.episode_rewards[i_episode]=sum(episode_rewards)
            stats.episode_distance[i_episode]=stats.episode_average_speed[i_episode]*stats.episode_lengths[i_episode]

        else:
            episode_rewards.append(reward)
            episode_speed.append(env.vehicle.speed * np.cos(env.vehicle.heading))


    for i_episode in range(num_episodes):
        accu_reward=0
        reward=0
        current_state = env.reset()
        done = False
        episode_rewards=[]
        episode_speed=[]
        print(i_episode)
        while not done:
            current_state=current_state.reshape(-1)
            goal=model1.select_goal(current_state,epilson=0)
            goal_1=model1.env.action_type.GOALS_ALL[int(goal)]
            env.set_goal(goal_1)
            encoded_goal = env.encode_goal(goal)
            next_state, reward1, done, info = env.step(goal)
            record_episode(done=done,reward=reward1,i_episode=i_episode,env=env,episode_rewards=episode_rewards,episode_speed=episode_speed)
        env.close()
    fig1, fig2, fig3, fig4, fig5=plot_episode_stats(stats)
    stats_savepath='stats.csv'
    np.savetxt(stats_savepath,stats,delimiter=",")
    fig1.savefig('stat1.png')
    fig2.savefig('stat2.png')
    fig3.savefig('stat3.png')
    fig4.savefig('stat4.png')
    fig5.savefig('stat5.png')

