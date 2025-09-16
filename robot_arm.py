import numpy as np

class RobotArm:
    def __init__(self, link_lengths):
        self.link_lengths = link_lengths

    def forward_kinematics(self, theta1, theta2):
        x = self.link_lengths[0] * np.cos(theta1) + self.link_lengths[1] * np.cos(theta1 + theta2)
        y = self.link_lengths[0] * np.sin(theta1) + self.link_lengths[1] * np.sin(theta1 + theta2)
        return x, y

    def inverse_kinematics(self, x, y):
        l1, l2 = self.link_lengths
        distance = np.sqrt(x**2 + y**2)

        # Using law of cosines
        theta2 = np.arccos((x**2 + y**2 - l1**2 - l2**2) / (2 * l1 * l2))
        theta1 = np.arctan2(y, x) - np.arctan2(l2 * np.sin(theta2), l1 + l2 * np.cos(theta2))

        return theta1, theta2
