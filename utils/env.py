import gymnasium as gym
import minigrid
from minigrid.wrappers import RGBImgPartialObsWrapper

def make_env(env_key, seed=None, render_mode=None):
    env = gym.make(env_key, render_mode=render_mode)
    # env = RGBImgPartialObsWrapper(env)
    env.reset(seed=seed)
    # env.action_space.seed(seed)
    return env

    # env = gym.make(env_key, render_mode=render_mode)
    # env = RGBImgPartialObsWrapper(env)
    # env.reset(seed=seed)
    # return env
