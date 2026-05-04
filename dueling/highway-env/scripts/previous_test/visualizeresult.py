import gym
from gym.wrappers import RecordVideo
#from utils import record_videos, show_videos

from stable_baselines3 import DQN
from tqdm.notebook import trange
import highway_env
import os


import numpy as np
import matplotlib.pyplot as plt

from stable_baselines3.common import results_plotter
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.results_plotter import load_results, ts2xy, plot_results
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.callbacks import BaseCallback


if __name__ == '__main__':
    # Create the environment
    env = gym.make("highway-fast-v0")
    obs = env.reset()
    # Run the trained model and record video
    model = DQN.load("highway_dqn/best_model", env=env)
    env = RecordVideo(env, video_folder="highway_dqn/videos", episode_trigger=lambda e: True, name_prefix="dqn-agent")
    env.unwrapped.set_record_video_wrapper(env)
    env.configure({"simulation_frequency": 15})  # Higher FPS for rendering


    done = False
    obs = env.reset()
    while not done:
        # Predict
        action, _states = model.predict(obs, deterministic=True)
        # Get reward
        obs, reward, done, info = env.step(action)
        # Render
        env.render()
    env.close()
