import numpy as np
from collections import defaultdict
from itertools import count
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.autograd as autograd
from utils.replay_memory import ReplayMemory
from utils import plotting
from gym.envs.registration import register

USE_CUDA = torch.cuda.is_available()
dtype = torch.cuda.FloatTensor if torch.cuda.is_available() else torch.FloatTensor

class Variable(autograd.Variable):
    def __init__(self, data, *args, **kwargs):
        if USE_CUDA:
            data = data.cuda()
        super(Variable, self).__init__(data, *args, **kwargs)

def one_hot_goal(goal):
    vector = np.zeros(5)
    vector[goal-1] = 1.0
    return vector


def hdqn_learning(
    env,
    agent,
    num_episodes,
    exploration_schedule,
    writer=None,
    gamma=1.0,
    ):

    """The h-DQN learning algorithm. load high-level controller, train low-level controller
       the high level controller give the low level controller a prefered goal
       in the set, low level use DQN 
       in other set low level use HDQNstats.episode_low_level_reward
       two set of reward 
    """
    check_frequence=5
    stats = plotting.EpisodeStats(
        episode_lengths=np.zeros(num_episodes),
        episode_rewards=np.zeros(num_episodes),
        crash_times=np.zeros(num_episodes),
        trap=np.zeros(num_episodes),
        average_speed=np.zeros(num_episodes),
        distance=np.zeros(num_episodes),
        episode_low_level_reward=np.zeros(num_episodes),
        goal_reached_times=np.zeros(num_episodes),
        )
    n_thousand_episode = int(np.floor(num_episodes / check_frequence))
    total_timestep = 0
    overall_episode=0
    intrinsic_thousand_reward_totall=[]
    extrinsic_thousand_reward_totall=[]
    best_episode=0
    for i_thousand_episode in range(n_thousand_episode):
        goal_reached_times=0
        check_extrinsic_reward=0
        for i_episode in range(check_frequence):
            overall_episode +=1
            episode_length = 0
            current_state = env.reset()
            totalspeed=0
            done = False
            while not done:
                current_state_meta=current_state.reshape(-1)
                meta_epsilon = exploration_schedule.value(total_timestep)
                goal = agent.select_goal(current_state_meta,meta_epsilon)
                goal_1=agent.env.action_type.GOALS_ALL[int(goal)]
                print("set"+goal_1)
                env.set_goal(goal_1)               
                goal_reached = False
                while not done and not goal_reached:
                    current_state=current_state.reshape(-1)
                    total_timestep += 1
                    episode_length += 1                   
                    # Get annealing exploration rate (epislon) from exploration_schedule
                    ctrl_epsilon = exploration_schedule.value(total_timestep)   
                    goal_diff= env.addicitional_obs()
                    joint_state_goal = np.concatenate([current_state, goal_diff])
                    action = agent.select_action(joint_state_goal, ctrl_epsilon)
                    next_state, env_reward,  done, _ = env.step(action) #high_level_reward,low_level_reward, 
                    totalspeed+=env.egovehiclespeed()
                    goal_reached=env.goal_reached(goal)
                    stats.episode_rewards[i_thousand_episode*check_frequence + i_episode] += env_reward 
                    stats.episode_low_level_reward[i_thousand_episode*check_frequence + i_episode]+=goal_reached
                    stats.episode_lengths[i_thousand_episode*check_frequence + i_episode] = episode_length
                    stats.goal_reached_times[i_thousand_episode*check_frequence + i_episode]+=goal_reached                                                
                    next_state=next_state.reshape(-1)                    
                    joint_next_state_goal = np.concatenate([next_state, goal_diff])                   
                    agent.ctrl_replay_memory.push(joint_state_goal, action, joint_next_state_goal, goal_reached, done)
                    agent.update_meta_controller(gamma,total_timestep)
                    agent.update_controller(gamma,total_timestep)
                    check_extrinsic_reward+= env_reward
                    
                    current_state = next_state
                    if done:
                        stats.trap[i_thousand_episode*check_frequence + i_episode]=env.out_of_trap()
                        stats.average_speed[i_thousand_episode*check_frequence + i_episode]= totalspeed/episode_length
                        stats.distance[i_thousand_episode*check_frequence + i_episode]= totalspeed
                        stats.crash_times[i_thousand_episode*check_frequence + i_episode]=env.reach_end_crash()
                    print("goal reached:{}".format(goal_reached))
                    print("done:{}".format(done))
                    print("episode:{}".format(overall_episode))
                # Goal Finished
                #这里添加平均最好值
                agent.meta_replay_memory.push(current_state_meta, int(goal), next_state, env_reward, done)


        #writer.add_scalar("hdqnp1", stats.episode_env_rewards[i_thousand_episode*check_frequence + i_episode], i_thousand_episode*check_frequence + i_episode)
        print("goal_reached_times:{}".format(goal_reached_times))
        intrinsic_thousand_reward_totall.append(goal_reached_times)
        print("mean_extrinsic_reward:{}".format(check_extrinsic_reward/check_frequence))
        extrinsic_thousand_reward_totall.append(check_extrinsic_reward/check_frequence)    
    
        
        if (check_extrinsic_reward/check_frequence)>=max(extrinsic_thousand_reward_totall):
            best_reward=check_extrinsic_reward/check_frequence
            agent.save_model()
            best_episode=i_thousand_episode

        print("save best model in {}, best mean reward{}".format(best_episode,best_reward))
                
    return agent, stats, intrinsic_thousand_reward_totall# , visits
    