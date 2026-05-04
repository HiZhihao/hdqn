import gym
#from utils import record_videos, show_videos
from utils.plotting import plot_episode_stats, plot_visited_states
from statistics import mean
import numpy as np
import matplotlib.pyplot as plt
from utils import plottingstats
from agents.hdqn_mdp import hDQN, OptimizerSpec
import torch.optim as optim
import pandas as pd
from statistics import mean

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
    stats = plottingstats.EpisodestatsStats(
        episode_lengths=np.zeros(num_episodes),
        episode_rewards=np.zeros(num_episodes),
        episode_trap=np.zeros(num_episodes),
        epiode_crash_reason=[""] * num_episodes,   # 关键：定长
        episode_average_speed=np.zeros(num_episodes),
        episode_distance=np.zeros(num_episodes),
        episode_crash=np.zeros(num_episodes),
    )
    def record_episode(done, reward, i_episode, env, episode_rewards, episode_speed, stats=stats):
        if done:
            # 有些环境未必有 env.steps；没有就用该回合已累计的步数兜底
            steps = getattr(env, "steps", None)
            steps = steps if isinstance(steps, (int, np.integer)) else len(episode_rewards)
            stats.episode_lengths[i_episode] = steps
            stats.episode_crash[i_episode] = float(getattr(env, "reach_end_crash", lambda: 0.0)())
            stats.episode_trap[i_episode]  = float(getattr(env, "out_of_trap",     lambda: 0.0)())
            reason = getattr(env, "crash_reason", lambda: "")()
            stats.epiode_crash_reason[i_episode] = str(reason)  # ← 关键：按索引写入
            stats.episode_average_speed[i_episode] = mean(episode_speed) if episode_speed else 0.0
            stats.episode_rewards[i_episode] = sum(episode_rewards)
            stats.episode_distance[i_episode] = stats.episode_average_speed[i_episode] * stats.episode_lengths[i_episode]
        else:
            episode_rewards.append(reward)
            v = float(getattr(env.vehicle, "speed", 0.0)) if hasattr(env, "vehicle") else 0.0
            h = float(getattr(env.vehicle, "heading", 0.0)) if hasattr(env, "vehicle") else 0.0
            episode_speed.append(v * np.cos(h))
            
    crash=14
    while crash>8:
        crash=0
        for i_episode in range(num_episodes):
            accu_reward = 0
            reward = 0
            current_state = env.reset()
            done = False
            episode_rewards = []
            episode_speed = []
            while not done:
                # Predict
                current_state_meta=current_state.reshape(-1)
                goal=model1.select_goal(current_state_meta,epsilon=0)
                goal_1=model1.env.action_type.GOALS_ALL[int(goal)]
                env.set_goal(goal_1)
                goal_reached = False
                c=0
                while not done and c<10:
                    c+=1
                    current_state=current_state.reshape(-1)
                    goal_diff= env.goal_diff()
                    joint_state_goal= np.concatenate([current_state, goal_diff])
                    action = model1.select_action(joint_state_goal,epsilon=0)
                    next_state, reward1, done, info = env.step(action)
                    current_state=next_state
                    goal_reached=env.goal_reached(goal)
                    if env.reach_end_crash():
                        crash=crash+1 
                        print(crash)
                    record_episode(done=done, reward=reward1, i_episode=i_episode, env=env, episode_rewards=episode_rewards, episode_speed=episode_speed)
            env.close()

    # Convert stats to a dictionary suitable for a DataFrame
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
