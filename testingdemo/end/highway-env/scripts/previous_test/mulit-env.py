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
from stable_baselines3.common.vec_env.vec_monitor import VecMonitor
from stable_baselines3.common.results_plotter import load_results, ts2xy, plot_results
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env.dummy_vec_env import DummyVecEnv
class SaveOnBestTrainingRewardCallback(BaseCallback):
    """
    Callback for saving a model (the check is done every ``check_freq`` steps)
    based on the training reward (in practice, we recommend using ``EvalCallback``).

    :param check_freq:
    :param log_dir: Path to the folder where the model will be saved.
      It must contains the file created by the ``Monitor`` wrapper.
    :param verbose: Verbosity level.
    """
    def __init__(self, check_freq: int, log_dir: str, verbose: int = 1):
        super(SaveOnBestTrainingRewardCallback, self).__init__(verbose)
        self.check_freq = check_freq
        self.log_dir = log_dir
        self.save_path = os.path.join(log_dir, 'best_model')
        self.best_mean_reward = -np.inf

    def _init_callback(self) -> None:
        # Create folder if needed
        if self.save_path is not None:
            os.makedirs(self.save_path, exist_ok=True)

    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:

          # Retrieve training reward
          x, y = ts2xy(load_results(self.log_dir), 'timesteps')
          if len(x) > 0:
              # Mean training reward over the last 100 episodes
              mean_reward = np.mean(y[-100:])
              if self.verbose > 0:
                print(f"Num timesteps: {self.num_timesteps}")
                print(f"Best mean reward: {self.best_mean_reward:.2f} - Last mean reward per episode: {mean_reward:.2f}")

              # New best model, you could save the agent here
              if mean_reward > self.best_mean_reward:
                  self.best_mean_reward = mean_reward
                  # Example for saving best model
                  if self.verbose > 0:
                    print(f"Saving new best model to {self.save_path}")
                  self.model.save(self.save_path)

        return True

TRAIN = True
if __name__ == '__main__':
    # Create the environment
    log_dir = "tmp/"
    os.makedirs(log_dir, exist_ok=True)
    env1 = gym.make("highway-fast-v0")
    env2 = gym.make("merge-v0")
    env3 = gym.make("roundabout-v0")
    env4 = gym.make("intersection-v0")
    env=DummyVecEnv([lambda:env1,lambda:env2,lambda:env3,lambda:env4])
    obs = env.reset()
    env = VecMonitor(env, log_dir)
    model = DQN('MlpPolicy', env,
            policy_kwargs=dict(net_arch=[256, 256]),
            learning_rate=5e-4,
            buffer_size=15000,
            learning_starts=200,
            batch_size=32,
            gamma=0.8,
            train_freq=1,
            gradient_steps=1,
            target_update_interval=50,
            verbose=1,
            tensorboard_log="highway_dqn/")
    if TRAIN:

        callback = SaveOnBestTrainingRewardCallback(check_freq=200, log_dir=log_dir)
        timesteps = 30000
        tmp_path = "/tmp/sb3_log/"
        # set up logger
        new_logger = configure(tmp_path, ["stdout", "csv", "tensorboard"])
        model.learn(total_timesteps=int(timesteps),callback=callback)

        plot_results([log_dir], timesteps, results_plotter.X_EPISODES, "DQN-multi-env")
        plt.show()

        del model