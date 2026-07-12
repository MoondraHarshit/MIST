import numpy as np
import pybullet as p

from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics, ActionType, ObservationType


class PayloadAviary(BaseRLAviary):
    """Multi-agent environment with cooperative payload transport task."""

    PAYLOAD_INITIAL_POS = np.array([0.0, 0.0, 0.5], dtype=np.float32)
    
    def __init__(self,
                 drone_model: DroneModel = DroneModel.CF2X,
                 num_drones: int = 2,
                 neighbourhood_radius: float = np.inf,
                 initial_xyzs=None,
                 initial_rpys=None,
                 physics: Physics = Physics.PYB,
                 pyb_freq: int = 240,
                 ctrl_freq: int = 240,
                 gui=False,
                 record=False,
                 obs: ObservationType = ObservationType.KIN,
                 act: ActionType = ActionType.RPM,
                 payload_mass: float = 0.02
                 ):
        """Initialize PayloadAviary environment.
        
        Parameters
        ----------
        payload_mass : float, optional
            Mass of the payload in kg.
        
        """
        self.payload_mass = payload_mass
        self.payload_id = None
        self.constraint_ids = []
        self.target_payload_pos = self.PAYLOAD_INITIAL_POS.copy()
        if getattr(self, "attachment_points", None) is None:
            self.attachment_points = self._defaultAttachmentPoints(num_drones)
        if initial_xyzs is None:
            initial_xyzs = self.PAYLOAD_INITIAL_POS + self.attachment_points + np.array([0.0, 0.0, 0.1], dtype=np.float32)
        
        super().__init__(drone_model=drone_model,
                         num_drones=num_drones,
                         neighbourhood_radius=neighbourhood_radius,
                         initial_xyzs=initial_xyzs,
                         initial_rpys=initial_rpys,
                         physics=physics,
                         pyb_freq=pyb_freq,
                         ctrl_freq=ctrl_freq,
                         gui=gui,
                         record=record,
                         obs=obs,
                         act=act)

    ################################################################################

    @staticmethod
    def _defaultAttachmentPoints(num_drones: int) -> np.ndarray:
        """Return symmetric payload attachment points on the payload top face."""
        angles = np.linspace(0.0, 2.0 * np.pi, num_drones, endpoint=False)
        radius = 0.10
        points = np.stack(
            [
                radius * np.cos(angles),
                radius * np.sin(angles),
                np.full(num_drones, 0.10),
            ],
            axis=1,
        )
        return points.astype(np.float32)

    ################################################################################

    def _loadPayload(self):
        """Load payload URDF and return its ID.
        
        Returns
        -------
        int
            The body ID of the loaded payload.
        
        """
        import os
        # Get full path to payload.urdf
        urdf_path = os.path.join(
            os.path.dirname(__file__),
            "..",
            "assets",
            "payload.urdf"
        )
        
        payload_id = p.loadURDF(urdf_path,
                                self.PAYLOAD_INITIAL_POS,
                                p.getQuaternionFromEuler([0, 0, 0]),
                                physicsClientId=self.CLIENT)
        p.changeDynamics(
            payload_id,
            -1,
            mass=self.payload_mass,
            physicsClientId=self.CLIENT
        )
        return payload_id

    ################################################################################

    def _attachPayloadToDrones(self):
        """Attach payload to all drones using fixed constraints.
        
        This creates constraints between the payload and each drone's center of mass.
        The constraints allow relative motion but keep drones connected to payload.
        
        """
        # Attach payload to each drone
        if getattr(self, "attachment_points", None) is None:
            self.attachment_points = self._defaultAttachmentPoints(self.NUM_DRONES)
        for i in range(self.NUM_DRONES):
            # Constraint from drone to payload
            # Using JOINT_FIXED creates a rigid connection with fixed offset
            constraint_id = p.createConstraint(
                parentBodyUniqueId=self.DRONE_IDS[i],
                parentLinkIndex=-1,  # Base link
                childBodyUniqueId=self.payload_id,
                childLinkIndex=-1,   # Base link
                jointType=p.JOINT_FIXED,
                jointAxis=[0, 0, 1],  # Dummy axis for fixed joint
                parentFramePosition=[0, 0, -0.1],  # Attachment point below drone
                childFramePosition=self.attachment_points[i].tolist(),
                physicsClientId=self.CLIENT
            )
            self.constraint_ids.append(constraint_id)

    ################################################################################

    def _computeReward(self):
        """Compute reward for cooperative payload transport.
        
        Reward is based on:
        1. Payload position error from target
        2. Payload stability (minimal rotation)
        3. Collective height maintenance
        
        Returns
        -------
        float or ndarray
            Reward(s) for the agent(s).
        
        """
        # Get payload state
        payload_pos, payload_orn = p.getBasePositionAndOrientation(self.payload_id,
                                                                    physicsClientId=self.CLIENT)
        payload_vel, payload_ang_vel = p.getBaseVelocity(self.payload_id,
                                                         physicsClientId=self.CLIENT)
        
        # Target position for payload (center at z=1.0)
        target_pos = self.target_payload_pos
        
        # Position error
        pos_error = np.linalg.norm(payload_pos - target_pos)
        
        # Stability penalty (minimize rotation)
        ang_vel_penalty = np.linalg.norm(payload_ang_vel) * 0.01
        
        # Height maintenance reward
        height_reward = -abs(payload_pos[2] - target_pos[2]) * 0.5
        
        # Combined reward
        # Note: contact-point checks are omitted — drones are JOINT_FIXED constrained to
        # the payload, so getContactPoints always returns empty regardless of attachment.
        reward = -pos_error - ang_vel_penalty + height_reward
        
        # Return per-drone reward (same for all drones for cooperative task)
        return np.array([reward for _ in range(self.NUM_DRONES)])

    ################################################################################

    def reset(self, seed=None, options=None):
        """Reset the environment.
        
        Extends BaseRLAviary.reset() to also load and attach the payload.
        
        """
        obs, info = super().reset(seed=seed, options=options)
        
        # Load payload after drones are created
        self.payload_id = self._loadPayload()
        
        # Attach payload to drones
        self._attachPayloadToDrones()
        
        # Recompute observation now that the payload is present.
        obs = self._computeObs()
        
        return obs, info

    ################################################################################

    def _computeObs(self):
        """Compute observations including payload state.
        
        Extends observation with payload position, velocity, and orientation.
        
        """
        obs = super()._computeObs()
        
        if self.OBS_TYPE == ObservationType.KIN and self.payload_id is not None:
            try:
                # Get payload state
                payload_pos, payload_orn = p.getBasePositionAndOrientation(self.payload_id,
                                                                            physicsClientId=self.CLIENT)
                payload_vel, payload_ang_vel = p.getBaseVelocity(self.payload_id,
                                                                 physicsClientId=self.CLIENT)
                
                # Convert quaternion to euler angles
                payload_rpy = p.getEulerFromQuaternion(payload_orn)
                
                # Augment observation with payload state
                payload_obs = np.hstack([payload_pos, payload_rpy, payload_vel, payload_ang_vel])
                
                # Add payload state to each drone's observation
                obs = np.hstack([obs, np.tile(payload_obs, (self.NUM_DRONES, 1))])
            except p.error:
                # Payload not loaded yet, return base observation
                pass
        
        return obs

    ################################################################################

    def _observationSpace(self):
        """Returns the observation space including payload state.
        
        Extends observation space to include 12-dim payload state (pos, rpy, vel, ang_vel).
        
        """
        base_space = super()._observationSpace()
        
        if self.OBS_TYPE == ObservationType.KIN:
            # Add 12 dimensions for payload state per drone
            obs_lower_bound = np.hstack([base_space.low, 
                                        np.tile([-np.inf]*12, (self.NUM_DRONES, 1))])
            obs_upper_bound = np.hstack([base_space.high,
                                        np.tile([np.inf]*12, (self.NUM_DRONES, 1))])
            
            from gymnasium import spaces
            return spaces.Box(low=obs_lower_bound, high=obs_upper_bound, dtype=np.float32)
        
        return base_space
