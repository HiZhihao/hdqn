from operator import truediv
from pickle import TRUE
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
    model1.load2()

    num_episodes=10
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
        done = False
        totalspeed=0
        episode_length = 0
        print(i_episode)
        while not done:
            current_state=current_state.reshape(-1)
            goal=model1.select_goal(current_state,epilson=0)
            goal_1=model1.env.action_type.GOALS_ALL[int(goal)]
            env.set_goal(goal_1)
            goal_diff= env.addicitional_obs()
            joint_state_goal = np.concatenate([current_state, goal_diff])
            action = model1.select_action(joint_state_goal,epilson=0)
            next_state, reward1, done, info = env.step(action)
            episode_length += 1
            current_state=next_state
            totalspeed+=env.egovehiclespeed()
            stats.episode_rewards[i_episode]+= reward1
            if done==True:
                stats.episode_lengths[i_episode]=episode_length
                stats.episode_crash[i_episode]=env.reach_end_crash()
                stats.episode_average_speed[i_episode]=totalspeed/episode_length
                stats.episode_distance[i_episode]=stats.episode_average_speed[i_episode]*stats.episode_lengths[i_episode]
                stats.episode_trap[i_episode]=env.out_of_trap()

                    

        env.close()
    fig1, fig2, fig3, fig4, fig5,fig6=plot_episode_stats(stats)
    stats_savepath='stats.csv'
    np.savetxt(stats_savepath,stats,delimiter=",")
    fig1.savefig('stat1.png')
    fig2.savefig('stat2.png')
    fig3.savefig('stat3.png')
    fig4.savefig('stat4.png')
    fig5.savefig('stat5.png')
    fig6.savefig('stat6.png')

