from stable_baselines3 import PPO

def train_agent(env):
    model = PPO("MlpPolicy", env, verbose=1)
    model.learn(100_000)
    return model
