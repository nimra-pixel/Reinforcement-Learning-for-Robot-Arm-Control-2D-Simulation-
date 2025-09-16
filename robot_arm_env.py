import gym
from robot_arm import RobotArm
import numpy as np

class RobotArmEnv(gym.Env):
    def __init__(self):
        super(RobotArmEnv, self).__init__()
        self.action_space = gym.spaces.Box(low=-np.pi, high=np.pi, shape=(2,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=-10, high=10, shape=(2,), dtype=np.float32)

        self.robot = RobotArm([5, 5])  # Robot arm with 2 links, each of length 5 units
        self.target_position = np.array([8, 0])  # Target position for the robot's end effector

    def reset(self):
        self.current_position = np.array([0, 0])
        self.state = np.zeros(2)  # No initial angle
        return self.state

    def step(self, action):
        theta1, theta2 = action
        x, y = self.robot.forward_kinematics(theta1, theta2)
        self.current_position = np.array([x, y])

        reward = -np.linalg.norm(self.target_position - self.current_position)

        done = np.linalg.norm(self.target_position - self.current_position) < 0.1
        return self.current_position, reward, done, {}

    def render(self):
        pass  # You can add visualization here if needed
