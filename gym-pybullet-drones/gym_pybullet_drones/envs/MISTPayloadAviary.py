"""Advanced PayloadAviary with wrench tracking for MIST framework.

This environment computes:
- Payload dynamics (Newton-Euler)
- Team wrench generation via grasp matrix
- Residual dynamics for learning
- Agent effectiveness coefficients
"""

import numpy as np
import pybullet as p
from gym_pybullet_drones.envs.PayloadAviary import PayloadAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics, ActionType, ObservationType


class MISTPayloadAviary(PayloadAviary):
    """Multi-agent payload environment with wrench tracking for MIST framework."""
    
    def __init__(self,
                 drone_model: DroneModel = DroneModel.CF2X,
                 num_drones: int = 2,
                 initial_xyzs=None,
                 initial_rpys=None,
                 physics: Physics = Physics.PYB,
                 pyb_freq: int = 240,
                 ctrl_freq: int = 240,
                 gui=False,
                 record=False,
                 obs: ObservationType = ObservationType.KIN,
                 act: ActionType = ActionType.RPM,
                 payload_mass: float = 0.02,
                 history_size: int = 20  # Trajectory history for context encoder
                 ):
        """Initialize MIST Payload environment.
        
        Parameters
        ----------
        payload_mass : float
            Mass of payload in kg
        history_size : int
            Number of timesteps to keep in trajectory buffer
        
        """
        self.history_size = history_size
        self.GRAVITY = 9.81
        
        # Trajectory buffer for context encoding
        self.obs_history = []
        self.action_history = []
        self.wrench_history = []
        self.residual_history = []
        
        # Agent health states: 0=nominal, 1=degraded, 2=failed
        self.health_states = np.zeros(num_drones, dtype=int)
        self.effectiveness = np.ones(num_drones)  # αi coefficients
        
        # Payload inertia (approximate for 0.2m cube, 1kg)
        self.payload_inertia = np.array([0.0067, 0.0067, 0.0067])
        
        # Attachment points on payload (one per drone)
        self.attachment_points = None
        
        super().__init__(drone_model=drone_model,
                         num_drones=num_drones,
                         initial_xyzs=initial_xyzs,
                         initial_rpys=initial_rpys,
                         physics=physics,
                         pyb_freq=pyb_freq,
                         ctrl_freq=ctrl_freq,
                         gui=gui,
                         record=record,
                         obs=obs,
                         act=act,
                         payload_mass=payload_mass)

    ################################################################################

    def _initializeAttachmentPoints(self):
        """Initialize attachment points distributed around payload center."""
        self.attachment_points = self._defaultAttachmentPoints(self.NUM_DRONES)

    ################################################################################

    def _computeGraspMatrix(self):
        """Compute the 6x3N grasp matrix.
        
        The grasp matrix maps individual drone forces to payload wrench:
        W = G @ u, where u is stacked drone forces.
        
        Returns
        -------
        ndarray
            (6, 3*NUM_DRONES) grasp matrix
        
        """
        G = np.zeros((6, 3 * self.NUM_DRONES))
        
        # Get payload position and orientation
        payload_pos, payload_orn = p.getBasePositionAndOrientation(
            self.payload_id, physicsClientId=self.CLIENT
        )
        payload_rpy = p.getEulerFromQuaternion(payload_orn)
        
        for i in range(self.NUM_DRONES):
            # Get drone position
            drone_pos, _ = p.getBasePositionAndOrientation(
                self.DRONE_IDS[i], physicsClientId=self.CLIENT
            )
            
            # Lever arm from payload COM to drone
            r_i = drone_pos - np.array(payload_pos)
            
            # Force contribution: identity block (top part of G)
            G[0:3, 3*i:3*i+3] = np.eye(3)
            
            # Torque contribution: skew-symmetric of lever arm
            r_skew = self._skewSymmetric(r_i)
            G[3:6, 3*i:3*i+3] = r_skew
        
        return G

    ################################################################################

    @staticmethod
    def _skewSymmetric(v):
        """Compute skew-symmetric matrix for cross product.
        
        Parameters
        ----------
        v : ndarray
            (3,) vector
            
        Returns
        -------
        ndarray
            (3, 3) skew-symmetric matrix
        
        """
        return np.array([
            [0, -v[2], v[1]],
            [v[2], 0, -v[0]],
            [-v[1], v[0], 0]
        ])

    ################################################################################

    def _computePayloadWrench(self):
        """Compute observed payload wrench from payload dynamics.
        
        Returns
        -------
        tuple
            (Force [3,], Torque [3,])
        
        """
        if self.payload_id is None:
            return np.zeros(3), np.zeros(3)
        
        payload_pos, payload_orn = p.getBasePositionAndOrientation(
            self.payload_id, physicsClientId=self.CLIENT
        )
        payload_vel, payload_ang_vel = p.getBaseVelocity(
            self.payload_id, physicsClientId=self.CLIENT
        )
        
        # Numerical differentiation of velocity to get acceleration
        if not hasattr(self, 'prev_payload_vel'):
            self.prev_payload_vel = np.array(payload_vel)
            self.prev_payload_ang_vel = np.array(payload_ang_vel)
        
        payload_accel = (np.array(payload_vel) - self.prev_payload_vel) / self.CTRL_TIMESTEP
        payload_ang_accel = (np.array(payload_ang_vel) - self.prev_payload_ang_vel) / self.CTRL_TIMESTEP
        
        self.prev_payload_vel = np.array(payload_vel)
        self.prev_payload_ang_vel = np.array(payload_ang_vel)
        
        # Newton-Euler equations
        # F = M * a_p + M * g * e3
        force = self.payload_mass * payload_accel + self.payload_mass * self.GRAVITY * np.array([0, 0, 1])
        
        # τ = I * α_p + ω_p × (I * ω_p)
        I_diag = np.diag(self.payload_inertia)
        torque = I_diag @ payload_ang_accel + np.cross(
            payload_ang_vel, 
            I_diag @ payload_ang_vel
        )
        
        return force, torque

    ################################################################################

    def _computeResidualDynamics(self, u):
        """Compute residual wrench (mismatch between predicted and observed).
        
        r_t = W_observed - G @ u
        
        This represents the unaccounted dynamics due to agent failures.
        
        Parameters
        ----------
        u : ndarray
            (3*NUM_DRONES,) stacked drone forces
            
        Returns
        -------
        ndarray
            (6,) residual wrench
        
        """
        force_obs, torque_obs = self._computePayloadWrench()
        wrench_obs = np.hstack([force_obs, torque_obs])
        
        G = self._computeGraspMatrix()
        wrench_pred = G @ u
        
        residual = wrench_obs - wrench_pred
        return residual

    ################################################################################

    def _preprocessAction(self, action):
        """Override to extract forces and compute residuals.
        
        Parameters
        ----------
        action : ndarray
            (NUM_DRONES, 4) action array
            
        Returns
        -------
        ndarray
            (NUM_DRONES, 4) RPM commands
        
        """
        # Give learning-based controllers access to the full normalized RPM range.
        # The default BaseRLAviary mapping only allows +/-5% around hover, which is
        # far too restrictive for payload transport and failure recovery.
        if self.ACT_TYPE == ActionType.RPM:
            self.action_buffer.append(action)
            rpm = np.zeros((self.NUM_DRONES, 4), dtype=np.float32)
            for k in range(action.shape[0]):
                rpm[k, :] = self._normalizedActionToRPM(np.asarray(action[k, :], dtype=np.float32))
        else:
            rpm = super()._preprocessAction(action)
        
        # Apply actuator effectiveness to the physical commands.
        # Thrust scales approximately with RPM^2, so scale RPM by sqrt(alpha).
        effective_rpm = rpm * np.sqrt(self.effectiveness)[:, np.newaxis]
        
        # Convert RPM to forces (approximate)
        # Thrust per motor ≈ (RPM / RPM_max)^2 * max_thrust_per_motor
        # Crazyflie 2.0: max thrust ~12N per drone (4 motors)
        max_thrust_per_motor = 3.0
        max_rpm = 65536
        
        u = np.zeros((3 * self.NUM_DRONES,))
        for i in range(self.NUM_DRONES):
            total_thrust = 0
            for j in range(4):
                thrust_fraction = (effective_rpm[i, j] / max_rpm) ** 2
                thrust = thrust_fraction * max_thrust_per_motor
                total_thrust += thrust
            # Approximate: assume all force is vertical
            u[3*i:3*i+3] = np.array([0, 0, total_thrust])
        
        # Compute residual wrench
        residual = self._computeResidualDynamics(u)
        
        # Store in history
        self.action_history.append(action.copy())
        if len(self.action_history) > self.history_size:
            self.action_history.pop(0)
        
        self.residual_history.append(residual.copy())
        if len(self.residual_history) > self.history_size:
            self.residual_history.pop(0)
        
        return effective_rpm

    ################################################################################

    def _computeObs(self):
        """Compute observations including trajectory history.
        
        Returns
        -------
        ndarray
            Extended observation with history
        
        """
        obs = super()._computeObs()
        
        # Store ONLY the first 12 dims (core state) in history, not the huge expanded obs
        # to avoid shape mismatches from variable-length action buffer
        if isinstance(obs, np.ndarray) and obs.shape[1] >= 12:
            core_obs = obs[:, :12]  # Just position, RPY, velocity, angular velocity
        else:
            core_obs = obs
        
        self.obs_history.append(core_obs.copy())
        if len(self.obs_history) > self.history_size:
            self.obs_history.pop(0)
        
        return obs

    ################################################################################

    def getTrajectoryHistory(self):
        """Get trajectory history for context encoder.
        
        Returns
        -------
        tuple
            (obs_history, action_history, residual_history)
            obs_history: (history_size, num_drones*12) flattened per timestep
            action_history: (history_size, num_drones, 4)
            residual_history: (history_size, 6)
        
        """
        # Pad with zeros if not enough history
        if len(self.obs_history) > 0:
            # obs_history is list of (num_drones, 12) arrays
            obs_list = list(self.obs_history)
            obs_pad = [np.zeros((self.NUM_DRONES, 12))] * (
                self.history_size - len(obs_list)
            ) + obs_list
            # Flatten to (history_size, num_drones*12)
            obs_array = np.array([o.flatten() for o in obs_pad], dtype=np.float32)
        else:
            obs_array = np.zeros((self.history_size, self.NUM_DRONES*12), dtype=np.float32)
        
        if len(self.action_history) > 0:
            action_list = list(self.action_history)
            action_pad = [np.zeros((self.NUM_DRONES, 4))] * (
                self.history_size - len(action_list)
            ) + action_list
            action_array = np.array(action_pad, dtype=np.float32)  # (history_size, num_drones, 4)
        else:
            action_array = np.zeros((self.history_size, self.NUM_DRONES, 4), dtype=np.float32)
        
        if len(self.residual_history) > 0:
            residual_list = list(self.residual_history)
            residual_pad = [np.zeros(6)] * (
                self.history_size - len(residual_list)
            ) + residual_list
            residual_array = np.array(residual_pad, dtype=np.float32)  # (history_size, 6)
        else:
            residual_array = np.zeros((self.history_size, 6), dtype=np.float32)
        
        return (
            obs_array,  # (history_size, num_drones*12)
            action_array,  # (history_size, num_drones, 4)
            residual_array  # (history_size, 6)
        )

    ################################################################################

    def setAgentHealth(self, agent_id: int, health_state: int):
        """Set health state of an agent (0=nominal, 1=degraded, 2=failed).
        
        Parameters
        ----------
        agent_id : int
            Index of drone
        health_state : int
            Health state (0, 1, or 2)
        
        """
        prev_state = self.health_states[agent_id]
        self.health_states[agent_id] = health_state

        # Update effectiveness coefficient
        if health_state == 0:  # Nominal
            self.effectiveness[agent_id] = 1.0
        elif health_state == 1:  # Degraded — only sample a new value on first transition in
            if prev_state != 1:
                self.effectiveness[agent_id] = np.random.uniform(0.3, 0.7)
        elif health_state == 2:  # Failed
            self.effectiveness[agent_id] = 0.0

    ################################################################################

    def reset(self, seed=None, options=None):
        """Reset environment.
        
        Parameters
        ----------
        seed : int, optional
        options : dict, optional
            
        Returns
        -------
        tuple
            (obs, info)
        
        """
        obs, info = super().reset(seed=seed, options=options)
        
        # Initialize attachment points
        self._initializeAttachmentPoints()
        obs = super()._computeObs()
        
        # Extract core observation (first 12 dims) for history
        if isinstance(obs, np.ndarray) and obs.ndim == 2 and obs.shape[1] >= 12:
            core_obs = obs[:, :12].copy()
        else:
            core_obs = obs.copy()
        
        # Reset buffers with core obs
        self.obs_history = [core_obs]
        self.action_history = []
        self.wrench_history = []
        self.residual_history = []
        self.health_states = np.zeros(self.NUM_DRONES, dtype=int)
        self.effectiveness = np.ones(self.NUM_DRONES)
        
        return obs, info

    ################################################################################

    def _computeInfo(self):
        """Compute info dictionary.
        
        Returns
        -------
        dict
            Information about current state
        
        """
        return {
            'health_states': self.health_states.copy(),
            'effectiveness': self.effectiveness.copy()
        }

    ################################################################################

    def _computeTerminated(self):
        """Compute whether episode is terminated.
        
        Returns
        -------
        bool
            Whether episode should terminate
        
        """
        # Episode terminates if any drone falls too low
        if any(self.pos[i, 2] < 0.01 for i in range(self.NUM_DRONES)):
            return True
        return False

    ################################################################################

    def _computeTruncated(self):
        """Compute whether episode is truncated (time limit).
        
        Returns
        -------
        bool
            Whether episode should be truncated
        
        """
        # Truncate based on step counter (this is handled by BaseAviary)
        return False
