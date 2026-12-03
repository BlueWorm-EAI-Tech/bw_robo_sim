"""Product and backend selection; additional engines register here."""
import gymnasium as gym
from gymnasium.envs.registration import register

register(id="BW-StdWholebody-PickAndPlace-v0", entry_point="bw_robo_sim.backends.mujoco_env:PickAndPlaceEnv")

def make(product="std_wholebody", backend="mujoco", task="pick_and_place", **kwargs):
    if (product, backend, task) != ("std_wholebody", "mujoco", "pick_and_place"):
        raise ValueError(f"Unsupported simulation: {product}/{backend}/{task}")
    from .backends.mujoco_env import PickAndPlaceEnv
    return PickAndPlaceEnv(**kwargs)
