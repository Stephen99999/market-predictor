import gym
import numpy as np

class TradingEnv(gym.Env):
    def __init__(self, data):
        self.data = data
        self.step_idx = 0
        self.position = 0

    def reset(self):
        self.step_idx = 0
        self.position = 0
        return self.data[self.step_idx]

    def step(self, action):
        reward = self.position * self.data[self.step_idx]["return"]
        self.position = action - 1
        self.step_idx += 1
        done = self.step_idx >= len(self.data) - 1
        return self.data[self.step_idx], reward, done, {}
