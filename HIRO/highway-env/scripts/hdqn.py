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
    env, agent, num_episodes, exploration_schedule, writer=None, gamma=0.99,
):
    """
    HIRO-style loop:
      - High level picks a discrete goal every c steps (mapped via env.set_goal).
      - Low level learns with intrinsic reward r_int = 1 - mean(goal_diff_next),
        where goal_diff() returns two normalized errors in [0,1].
    """
    check_frequence = 5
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

    n_blocks = int(np.floor(num_episodes / check_frequence))
    total_t = 0
    best_episode, best_reward = 0, -1e9
    intrinsic_thousand_reward_totall, extrinsic_thousand_reward_totall = [], []

    c = getattr(agent, "c", 10)
    sg_eps = getattr(agent, "sg_eps", 0.05)

    for ib in range(n_blocks):
        goal_reached_sum = 0
        mean_ext_reward_acc = 0.0

        for ie in range(check_frequence):
            idx = ib * check_frequence + ie

            obs = env.reset()
            if isinstance(obs, tuple):  # gym>=0.26
                obs = obs[0]
            s = np.asarray(obs, dtype=np.float32).reshape(-1)

            done = False
            ep_len, ext_return, totalspeed = 0, 0.0, 0.0

            while not done:
                # ---- High level: pick goal and set it in env ----
                meta_eps = exploration_schedule.value(total_t)
                g_idx = int(agent.select_goal(s, meta_eps))
                goal_token = agent.env.action_type.GOALS_ALL[g_idx]
                env.set_goal(goal_token)

                s_meta_start = s.copy()
                c_step_ext = 0.0
                steps_in_option = 0
                option_early_done = False

                # ---- Low level: c-step control with intrinsic reward ----
                while not done and steps_in_option < c:
                    total_t += 1
                    ep_len += 1
                    steps_in_option += 1

                    # low-level input uses only goal_diff() (2 dims, [0,1])
                    goal_err = np.asarray(env.goal_diff(), dtype=np.float32).reshape(-1)
                    joint_sg = np.concatenate([s, goal_err]).astype(np.float32)

                    ctrl_eps = exploration_schedule.value(total_t)
                    a = int(agent.select_action(joint_sg, ctrl_eps))

                    s_next, r_ext, done, _ = env.step(a)
                    if isinstance(s_next, tuple):
                        s_next = s_next[0]
                    s_next = np.asarray(s_next, dtype=np.float32).reshape(-1)

                    goal_err_next = np.asarray(env.goal_diff(), dtype=np.float32).reshape(-1)
                    err = np.clip(goal_err_next, 0.0, 1.0)
                    r_int = float(1.0 - err.mean())  # in [0,1], higher is better

                    joint_next_sg = np.concatenate([s_next, goal_err_next]).astype(np.float32)

                    agent.ctrl_replay_memory.push(joint_sg, a, joint_next_sg, r_int, bool(done))
                    agent.update_controller(gamma, total_t)

                    c_step_ext += r_ext
                    ext_return += r_ext
                    totalspeed += env.egovehiclespeed()
                    s = s_next

                    # early termination if goal is (almost) achieved
                    try:
                        if env.goal_reached(g_idx):
                            goal_reached_sum += 1
                            option_early_done = True
                            break
                    except Exception:
                        pass
                    if err.mean() < sg_eps:
                        option_early_done = True
                        break

                # ---- High level transition (c-step) ----
                agent.meta_replay_memory.push(
                    s_meta_start, g_idx, s, c_step_ext, (done or option_early_done)
                )
                agent.update_meta_controller(gamma, total_t)

            # episode stats
            stats.episode_lengths[idx] = ep_len
            stats.episode_rewards[idx] = ext_return
            stats.average_speed[idx] = totalspeed / max(1, ep_len)
            stats.distance[idx] = totalspeed
            stats.goal_reached_times[idx] = goal_reached_sum
            try:
                stats.trap[idx] = env.out_of_trap()
                stats.crash_times[idx] = env.reach_end_crash()
            except Exception:
                pass

            mean_ext_reward_acc += ext_return

        mean_ext = mean_ext_reward_acc / check_frequence
        intrinsic_thousand_reward_totall.append(goal_reached_sum)
        extrinsic_thousand_reward_totall.append(mean_ext)

        if mean_ext >= best_reward:
            best_reward = mean_ext
            best_episode = ib
            agent.save_model()
        print(f"[HIRO-discrete] save best model in {best_episode}, best mean reward {best_reward:.3f}")

    return agent, stats, intrinsic_thousand_reward_totall


    