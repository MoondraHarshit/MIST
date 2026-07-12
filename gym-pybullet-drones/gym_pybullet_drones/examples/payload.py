"""Example script demonstrating cooperative payload transport with multiple drones.

This script shows:
- Loading the PayloadAviary environment
- Multi-drone control with attached payload
- Rendering the simulation with GUI
"""

import numpy as np
import pybullet as p
from gym_pybullet_drones.envs.PayloadAviary import PayloadAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics, ActionType, ObservationType


def main():
    """Run cooperative payload transport example."""
    
    # Environment parameters
    num_drones = 2
    duration_sec = 10
    
    # Create environment
    env = PayloadAviary(
        drone_model=DroneModel.CF2X,
        num_drones=num_drones,
        initial_xyzs=np.array([[-0.5, 0, 1], [0.5, 0, 1]]),  # Drones side by side
        physics=Physics.PYB,
        gui=True,  # Enable GUI visualization
        obs=ObservationType.KIN,
        act=ActionType.RPM,
        payload_mass=1.0
    )
    
    # Reset environment
    obs, info = env.reset()
    
    print(f"Environment initialized with {num_drones} drones")
    print(f"Observation shape: {obs.shape}")
    print(f"Action space: {env.action_space}")
    
    # Simulation loop
    for step in range(int(duration_sec * env.CTRL_FREQ)):
        
        # Simple control: increase thrust slightly to lift payload
        # RPM action: [-1, 1] range scaled by HOVER_RPM ± 5%
        action = np.zeros((num_drones, 4))
        
        if step < 2 * env.CTRL_FREQ:
            # Lift phase: increase RPM by ~2% above hover for first 2 seconds
            action[:, :] = 0.04  # Small positive action to lift
        elif step < 5 * env.CTRL_FREQ:
            # Hold phase: maintain altitude
            action[:, :] = 0.02
        else:
            # Descent phase
            action[:, :] = -0.02
        
        # Step environment
        obs, reward, terminated, truncated, info = env.step(action)
        
        if step % (env.CTRL_FREQ // 10) == 0:
            print(f"Step {step:4d}: Reward = {reward[0]:7.3f}, Obs shape = {obs.shape}")
        
        if terminated or truncated:
            break
    
    env.close()
    print("Simulation completed")


if __name__ == "__main__":
    main()
