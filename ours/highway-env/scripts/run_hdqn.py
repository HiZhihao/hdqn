import matplotlib



import torch.optim as optim


from agents.hdqn_mdp import hDQN, OptimizerSpec
from hdqn import hdqn_learning
from utils.plotting import plot_training_episode_stats
from utils.schedule import LinearSchedule
import gym
from gym.wrappers import RecordVideo
import highway_env
import os
from torch.utils.tensorboard import SummaryWriter

import numpy as np
import matplotlib.pyplot as plt
#matplotlib.use('Agg')
TRAIN = True
if __name__ == '__main__':
    
    NUM_EPISODES = 2000 #  has to be integer multiple of mean number 
    BATCH_SIZE = 64


    GAMMA = 0.8
    REPLAY_MEMORY_SIZE = 50000
    LEARNING_RATE =1e-3




    for i in range(1):
        optimizer_spec = OptimizerSpec(
        constructor=optim.Adam,
        kwargs=dict(lr=LEARNING_RATE),
        )
        env = gym.make("highway-fast-v0")
        obs = env.reset()# obs(5,5)
        #print(env.goal_reached(1))
        agent = hDQN(
        env=env,
        optimizer_spec=optimizer_spec,
        replay_memory_size=REPLAY_MEMORY_SIZE,
        batch_size=BATCH_SIZE,
    )
        agent.load()
    
        exploration_schedule = LinearSchedule(1000, 0.02, 0.5)
 
        #writer = SummaryWriter("C:\\Users\\Bruce Zhang\\Desktop\\newplotrecord\\trainhighlevel\\octobertest\\compareset\\set2\\log1")
        if TRAIN:# skip visits 
            log_dir = "tmp/"
            os.makedirs(log_dir, exist_ok=True)
            agent, stats,intrinsic_thousand_reward_totall = hdqn_learning(
                env=env,
                agent=agent,
                num_episodes=NUM_EPISODES,
                exploration_schedule=exploration_schedule,
                gamma=GAMMA,
                #writer=writer,
            )
            stats_savepath=str(i)+'hdqn.csv'
            np.savetxt(stats_savepath,stats,delimiter=",")
     
            print("intrinsic_thousand_reward_totall{}".format(intrinsic_thousand_reward_totall))
    
        fig1, fig2, fig3, fig4, fig5, fig6 ,fig7, fig8,fig9, fig10 =plot_training_episode_stats(stats)
        fig1.savefig(str(i)+'dqn1.png')
        fig2.savefig(str(i)+'dqn2.png')
        fig3.savefig(str(i)+'dqn3.png')
        fig4.savefig(str(i)+'dqn4.png')
        fig5.savefig(str(i)+'dqn5.png')
        fig6.savefig(str(i)+'dqn6.png')
        fig7.savefig(str(i)+'dqn7.png')
        fig8.savefig(str(i)+'dqn8.png')
        fig9.savefig(str(i)+'dqn9.png')
        fig10.savefig(str(i)+'dqn10.png')