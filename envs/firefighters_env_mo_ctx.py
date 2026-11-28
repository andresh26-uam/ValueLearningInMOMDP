from envs.firefighters_env_mo import FireFightersEnvMO

import gymnasium as gym
import numpy as np

class FireFightersEnvMOCTX(FireFightersEnvMO):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        """self.observation_space = self._get_observation_space_with_context()

    def _get_observation_space_with_context(self):
        # Assuming the context is a vector of size 2 (for example)
        context_shape = (2,)
        original_obs_space = self.observation_space
        new_obs_space = gym.spaces.Dict({
            'original_obs': original_obs_space,
            'context': gym.spaces.Box(low=-np.inf, high=np.inf, shape=context_shape, dtype=np.float32)
        })
        return new_obs_space"""

    def reset(self, *args, **kwargs):
        obs, info = super().reset(*args, **kwargs)
        info["context"] = self._get_context()
        return obs, info

    def step(self, action):
        obs, reward, done, trunc, info = super().step(action)
        info["context"] = self._get_context()
        return obs, reward, done, trunc, info

    def _get_context(self):
        self.current_wind_speed = np.random.uniform(0, 1)  # Example context value, replace with actual context logic
        return np.array([self.current_wind_speed], dtype=np.float32)