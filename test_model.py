# test_model.py

import gymnasium as gym
from stable_baselines3 import PPO
from robot_arm_env import RobotArmEnv
from robot_arm import RobotArm
import matplotlib.pyplot as plt
import numpy as np
import pybullet as p
import time

# Load the trained model
model = PPO.load("robot_arm_model")

# Create the environment
env = RobotArmEnv()
obs = env.reset()

# Test the trained model
for _ in range(100):
    action, _states = model.predict(obs)
    
    # Debugging output: Ensure the action contains valid values
    print(f"Predicted action (theta1, theta2): {action}")
    
    # If action is valid, unpack it to theta1, theta2
    if action is not None and len(action) == 2:
        theta1, theta2 = action[0], action[1]
    else:
        print("Action is invalid or None.")
        continue

    obs, rewards, done, info = env.step(action)
    if done:
        break

# **Visualization 1: 2D Trajectory Plot**
def plot_trajectory(model, obs):
    trajectories = []
    for _ in range(100):  # Simulating 100 steps
        action, _ = model.predict(obs)
        if action is not None and len(action) == 2:
            theta1, theta2 = action[0], action[1]
            x, y = robot_arm.forward_kinematics(theta1, theta2)
            trajectories.append([x, y])
            obs, _, done, _ = env.step(action)
            if done:
                break
    trajectories = np.array(trajectories)
    plt.plot(trajectories[:, 0], trajectories[:, 1], label='Robot Trajectory')
    plt.scatter(trajectories[0, 0], trajectories[0, 1], color='green', label='Start')
    plt.scatter(trajectories[-1, 0], trajectories[-1, 1], color='red', label='End')
    plt.xlabel('X Position')
    plt.ylabel('Y Position')
    plt.title('Robot Arm End-Effector Trajectory')
    plt.legend()
    plt.grid(True)
    plt.show()

# Assuming robot_arm is an instance of RobotArm
robot_arm = RobotArm([5, 5])  # Replace with your robot's link lengths
plot_trajectory(model, obs)  # Plotting 2D trajectory

# **Visualization 2: 3D Visualization using PyBullet**
def visualize_robot_3d(model, obs):
    p.connect(p.GUI)  # Connect to the PyBullet GUI
    try:
        # Load a built-in URDF file for testing (you can replace this with your URDF file later)
        robot_id = p.loadURDF("kuka_iiwa/model.urdf")  # Example: Replace with your URDF file

        # Set the robot's joint positions (initial state)
        joint_angles = [0.0, 0.0]  # Example initial angles for the joints
        p.setJointMotorControlArray(robot_id, [0, 1], p.POSITION_CONTROL, targetPositions=joint_angles)

        # Simulation loop to visualize the robot's movement
        for _ in range(100):  # Simulating 100 steps
            action, _ = model.predict(obs)  # Get predicted joint angles from the model
            if action is not None and len(action) == 2:
                theta1, theta2 = action[0], action[1]

                # Set joint angles using the model's predictions
                p.setJointMotorControlArray(robot_id, [0, 1], p.POSITION_CONTROL, targetPositions=[theta1, theta2])

            # Step the simulation forward
            p.stepSimulation()

            # Add a small delay to make it viewable in real time
            time.sleep(1./240.)  # PyBullet simulates at 240 Hz, adjust as needed

    except Exception as e:
        print(f"Error: {e}")
    finally:
        # Disconnect from PyBullet when done
        p.disconnect()

# Call the function to visualize the robot in 3D
visualize_robot_3d(model, obs)

# **Visualization 3: Trajectory Comparison (Predicted vs Target)**
def plot_comparison_trajectory(model, obs, target_trajectory):
    predicted_trajectory = []

    for _ in range(100):
        action, _ = model.predict(obs)
        if action is not None and len(action) == 2:
            theta1, theta2 = action[0], action[1]
            x, y = robot_arm.forward_kinematics(theta1, theta2)
            predicted_trajectory.append([x, y])
            obs, _, done, _ = env.step(action)
            if done:
                break

    predicted_trajectory = np.array(predicted_trajectory)
    target_trajectory = np.array(target_trajectory)

    plt.plot(predicted_trajectory[:, 0], predicted_trajectory[:, 1], label="Predicted Trajectory")
    plt.plot(target_trajectory[:, 0], target_trajectory[:, 1], label="Target Trajectory", linestyle='--')
    plt.xlabel('X Position')
    plt.ylabel('Y Position')
    plt.title('Comparison of Predicted and Target Trajectories')
    plt.legend()
    plt.grid(True)
    plt.show()

# Example target trajectory (could be a straight line or any other path)
target_trajectory = [[x, 2*x] for x in np.linspace(-5, 5, 100)]  # Example: Linear path

# Call the function to plot the comparison
plot_comparison_trajectory(model, obs, target_trajectory)
