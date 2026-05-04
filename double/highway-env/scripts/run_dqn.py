import matplotlib
import torch.optim as optim
from dqnmodel import DQN, OptimizerSpec
from dqn import dqn_learning
from utils.plotting import plot_training_episode_stats
from utils.schedule import LinearSchedule
import gym
import highway_env
import os


import numpy as np
import matplotlib.pyplot as plt
#matplotlib.use('Agg')
TRAIN = True
if __name__ == '__main__':
    
    NUM_EPISODES = 2000 #  has to be integer multiple of mean number 
    BATCH_SIZE = 64


    GAMMA = 0.8
    REPLAY_MEMORY_SIZE = 50000
    LEARNING_RATE = 1e-3

    i=4
    optimizer_spec = OptimizerSpec(
    constructor=optim.Adam,
    kwargs=dict(lr=LEARNING_RATE),
    )
    env = gym.make("highway-fast-v0")
    obs = env.reset()# obs(5,5)
    agent = DQN(
    env=env,
    optimizer_spec=optimizer_spec,
    replay_memory_size=REPLAY_MEMORY_SIZE,
    batch_size=BATCH_SIZE,)
    #agent.load()
    exploration_schedule = LinearSchedule(1000, 0.02,0.5)
    if TRAIN:# skip visits 
        log_dir = "tmp/"
        os.makedirs(log_dir, exist_ok=True)
        agent, stats, = dqn_learning(
            env=env,
            agent=agent,
            num_episodes=NUM_EPISODES,
            exploration_schedule=exploration_schedule,
            gamma=GAMMA,) 
        stats_savepath=str(i)+'end.csv'
        np.savetxt(stats_savepath,stats,delimiter=",")               
    fig1, fig2, fig3, fig4, fig5, fig6 ,fig7, fig8=plot_training_episode_stats(stats)
    fig1.savefig(str(i)+'dqn1.png')
    fig2.savefig(str(i)+'dqn2.png')
    fig3.savefig(str(i)+'dqn3.png')
    fig4.savefig(str(i)+'dqn4.png')
    fig5.savefig(str(i)+'dqn5.png')
    fig6.savefig(str(i)+'dqn6.png')
    fig7.savefig(str(i)+'dqn7.png')
    fig8.savefig(str(i)+'dqn8.png')
    '''
    for i in range(5):
        optimizer_spec = OptimizerSpec(
        constructor=optim.Adam,
        kwargs=dict(lr=LEARNING_RATE),
        )
        env = gym.make("highway-fast-v0")
        obs = env.reset()# obs(5,5)
        agent = DQN(
        env=env,
        optimizer_spec=optimizer_spec,
        replay_memory_size=REPLAY_MEMORY_SIZE,
        batch_size=BATCH_SIZE,)
        #agent.load()
        exploration_schedule = LinearSchedule(1000, 0.02,0.5)
        if TRAIN:# skip visits 
            log_dir = "tmp/"
            os.makedirs(log_dir, exist_ok=True)
            agent, stats, = dqn_learning(
                env=env,
                agent=agent,
                num_episodes=NUM_EPISODES,
                exploration_schedule=exploration_schedule,
                gamma=GAMMA,) 
            stats_savepath=str(i)+'end.csv'
            np.savetxt(stats_savepath,stats,delimiter=",")               
        fig1, fig2, fig3, fig4, fig5, fig6 ,fig7, fig8=plot_training_episode_stats(stats)
        fig1.savefig(str(i)+'dqn1.png')
        fig2.savefig(str(i)+'dqn2.png')
        fig3.savefig(str(i)+'dqn3.png')
        fig4.savefig(str(i)+'dqn4.png')
        fig5.savefig(str(i)+'dqn5.png')
        fig6.savefig(str(i)+'dqn6.png')
        fig7.savefig(str(i)+'dqn7.png')
        fig8.savefig(str(i)+'dqn8.png')

'''
