import gymnasium as gym  # change from 'import gym'
from stable_baselines3 import PPO
from robot_arm_env import RobotArmEnv

env = RobotArmEnv()
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=10000)

model.save("robot_arm_model")
