# hdqn_eval_safe.py
import numpy as np
import pandas as pd
import math

# 兼容 gym / gymnasium
try:
    import gymnasium as gym
except ImportError:
    import gym

# 关键：注册 highway 系列环境
import highway_env  # noqa: F401

from statistics import mean
from utils import plottingstats
from agents.hdqn_mdp import hDQN, OptimizerSpec
import torch.optim as optim


def _reset_compat(env):
    out = env.reset()
    return out[0] if isinstance(out, tuple) else out

def _step_compat(env, action):
    out = env.step(action)
    if len(out) == 5:
        obs, rew, terminated, truncated, info = out
        done = bool(terminated or truncated)
        return obs, rew, done, info
    else:
        return out  # obs, rew, done, info

def _forward_speed(env):
    v = float(getattr(env.vehicle, "speed", 0.0)) if hasattr(env, "vehicle") else 0.0
    heading = float(getattr(env.vehicle, "heading", 0.0)) if hasattr(env, "vehicle") else 0.0
    try:
        return v * math.cos(heading)
    except Exception:
        return v

def _safe(env, name, default):
    f = getattr(env, name, None)
    try:
        return (f() if callable(f) else f) if f is not None else default
    except Exception:
        return default


if __name__ == '__main__':
    # ====== 超参 ======
    NUM_EPISODES = 300
    BATCH_SIZE = 64
    REPLAY_MEMORY_SIZE = 50000
    LEARNING_RATE = 5e-4

    # ====== 环境/模型 ======
    env = gym.make("highway-fast-v0")
    optimizer_spec = OptimizerSpec(constructor=optim.Adam, kwargs=dict(lr=LEARNING_RATE))
    model = hDQN(env=env, optimizer_spec=optimizer_spec,
                 replay_memory_size=REPLAY_MEMORY_SIZE, batch_size=BATCH_SIZE)
    # 确保 hDQN.load2() 里用 map_location=cpu；否则会因 CUDA 不可用而炸
    model.load2()

    # ====== 统计容器（与 hDQN 口径一致的列名）======
    stats = plottingstats.EpisodestatsStats(
        episode_lengths=np.zeros(NUM_EPISODES),
        episode_rewards=np.zeros(NUM_EPISODES),
        episode_trap=np.zeros(NUM_EPISODES),
        epiode_crash_reason=[],  # 刻意保留原拼写
        episode_average_speed=np.zeros(NUM_EPISODES),
        episode_distance=np.zeros(NUM_EPISODES),
        episode_crash=np.zeros(NUM_EPISODES),
    )

    # ====== 回合循环 ======
    for i in range(NUM_EPISODES):
        obs = _reset_compat(env)
        obs = obs.reshape(-1)
        done = False
        ep_rewards, ep_speeds = [], []
        steps_in_epi = 0

        while not done:
            # 选择高层目标（用“位置参数”防止 epilson/epsilon 拼写问题）
            goal_idx = model.select_goal(obs, 0)  # epsilon=0
            # 下面这些 API 可能不存在，统一加兜底
            goals_all = _safe(model.env.action_type, "GOALS_ALL", None)
            if goals_all is not None:
                goal_decoded = goals_all[int(goal_idx)]
                _ = _safe(env, "set_goal", lambda *_: None)(goal_decoded)
                _ = _safe(env, "explain_goal", lambda x: x)(goal_decoded)

            # 额外观测（可能没有这个函数）
            goal_diff = _safe(env, "addicitional_obs", np.array([], dtype=np.float32))
            if isinstance(goal_diff, (list, tuple)):
                goal_diff = np.asarray(goal_diff, dtype=np.float32)
            if not isinstance(goal_diff, np.ndarray):
                goal_diff = np.array([], dtype=np.float32)

            joint_state_goal = np.concatenate([obs, goal_diff]).astype(np.float32)

            # 低层动作（同样用“位置参数”防止关键字名不匹配）
            action = model.select_action(joint_state_goal, 0)  # epsilon=0
            obs_next, reward, done, info = _step_compat(env, action)

            # 统计
            ep_rewards.append(float(reward))
            ep_speeds.append(_forward_speed(env))

            obs = obs_next.reshape(-1)
            steps_in_epi += 1

        # 回合收尾写 stats
        steps_attr = getattr(env, "steps", None)
        steps = int(steps_attr) if isinstance(steps_attr, (int, np.integer)) else steps_in_epi
        stats.episode_lengths[i] = steps
        stats.episode_rewards[i] = float(np.sum(ep_rewards))
        stats.episode_average_speed[i] = float(np.mean(ep_speeds)) if ep_speeds else 0.0
        stats.episode_distance[i] = stats.episode_average_speed[i] * steps
        stats.episode_crash[i] = float(_safe(env, "reach_end_crash", 0.0))
        stats.episode_trap[i] = float(_safe(env, "out_of_trap", 0.0))
        stats.epiode_crash_reason.append(str(_safe(env, "crash_reason", "Unknown")))

    env.close()

    # 保存 CSV（与分析脚本一致的列名）
    stats_df = pd.DataFrame({
        'episode_lengths': stats.episode_lengths,
        'episode_rewards': stats.episode_rewards,
        'episode_trap': stats.episode_trap,
        'epiode_crash_reason': stats.epiode_crash_reason,
        'episode_average_speed': stats.episode_average_speed,
        'episode_distance': stats.episode_distance,
        'episode_crash': stats.episode_crash,
    })
    stats_df.to_csv('stats3.csv', index=False)
    print("[OK] stats2.csv saved")

    # ========= 如果你坚持“直到撞车数<=8再结束”，可用如下外循环包起来 =========
    # while True:
    #     run_eval_once()  # 上面的整段回合循环封成函数
    #     if stats_df['episode_crash'].sum() <= 8:
    #         break
    #     print("Crash too many; re-running...")
