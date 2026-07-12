"""Force allocation solver for cooperative payload transport.

Solves the optimization problem:
u* = argmin ||G(b_hat)u - W_des||²_Q + u^T R u
subject to ||f_i|| <= f_max
"""

import numpy as np
from scipy.optimize import minimize
from typing import Tuple


class ForceAllocationSolver:
    """Solves context-conditioned force allocation problem."""
    
    def __init__(self,
                 num_drones: int,
                 max_force_per_drone: float = 0.55,
                 Q_weight: float = 1.0,
                 R_weight: float = 0.01):
        """Initialize force allocation solver.
        
        Parameters
        ----------
        num_drones : int
            Number of drones
        max_force_per_drone : float
            Maximum total force per drone in Newtons
        Q_weight : float
            Weight for wrench tracking error
        R_weight : float
            Weight for control effort regularization
        
        """
        self.num_drones = num_drones
        self.max_force = max_force_per_drone
        self.Q_weight = Q_weight
        self.R_weight = R_weight
        
        # Weight matrices
        self.Q = Q_weight * np.eye(6)
        self.R = R_weight * np.eye(3 * num_drones)

    ################################################################################

    def solve(self,
              grasp_matrix: np.ndarray,
              desired_wrench: np.ndarray,
              effectiveness: np.ndarray = None
              ) -> Tuple[np.ndarray, float]:
        """Solve force allocation problem.
        
        Minimizes: ||G*u - W_des||²_Q + u^T*R*u
        Subject to: ||f_i|| <= f_max for all i
        
        Parameters
        ----------
        grasp_matrix : np.ndarray
            (6, 3*num_drones) grasp matrix
        desired_wrench : np.ndarray
            (6,) desired payload wrench [F, τ]
        effectiveness : np.ndarray, optional
            (num_drones,) effectiveness coefficients α_i
            If provided, modifies grasp matrix: G(b_hat) = G * diag(α)
            
        Returns
        -------
        tuple
            (optimal_forces, optimal_value)
        
        """
        # Apply effectiveness coefficients to grasp matrix if provided
        G = grasp_matrix.copy()
        if effectiveness is not None:
            # Expand effectiveness to 3D (one per force component)
            alpha_expanded = np.repeat(effectiveness, 3)
            G = G * alpha_expanded[np.newaxis, :]
        
        # Initial guess: distribute weight equally
        u0 = np.zeros(3 * self.num_drones)
        u0[2::3] = desired_wrench[2] / max(1, self.num_drones)
        
        # Objective function
        def objective(u):
            error = G @ u - desired_wrench
            tracking_cost = error.T @ self.Q @ error
            effort_cost = u.T @ self.R @ u
            return tracking_cost + effort_cost
        
        # Gradient of objective
        def gradient(u):
            error = G @ u - desired_wrench
            return 2 * G.T @ self.Q @ error + 2 * self.R @ u
        
        # Constraints: ||f_i|| <= f_max for each drone
        constraints = []
        for i in range(self.num_drones):
            # Force magnitude constraint: f_x^2 + f_y^2 + f_z^2 <= f_max^2
            def force_constraint(u, i=i):
                f_i = u[3*i:3*i+3]
                return self.max_force**2 - np.sum(f_i**2)
            
            constraints.append({
                'type': 'ineq',
                'fun': force_constraint
            })
        
        # Solve optimization problem
        result = minimize(
            objective,
            u0,
            method='SLSQP',
            jac=gradient,
            constraints=constraints,
            options={'ftol': 1e-6, 'maxiter': 100}
        )
        
        if not result.success:
            print(f"[WARNING] Force allocation solver failed: {result.message}")
        
        return result.x, result.fun

    ################################################################################

    def allocate_to_drones(self,
                          forces: np.ndarray
                          ) -> Tuple[np.ndarray, np.ndarray]:
        """Convert stacked force vector to per-drone forces and torques.
        
        Parameters
        ----------
        forces : np.ndarray
            (3*num_drones,) stacked force vector
            
        Returns
        -------
        tuple
            (per_drone_forces, force_magnitudes)
        
        """
        per_drone_forces = forces.reshape(self.num_drones, 3)
        force_magnitudes = np.linalg.norm(per_drone_forces, axis=1)
        
        return per_drone_forces, force_magnitudes

    ################################################################################

    def forces_to_rpm(self,
                      forces: np.ndarray,
                      mass_per_drone: float = 0.027,
                      max_thrust_per_motor: float = 0.1488375,
                      max_rpm: float = 21702.64377525105
                      ) -> np.ndarray:
        """Convert desired forces to motor RPM commands.
        
        Assumes symmetric force distribution across 4 motors per drone.
        
        Parameters
        ----------
        forces : np.ndarray
            (num_drones, 3) force vectors
        mass_per_drone : float
            Mass of drone in kg
        max_thrust_per_motor : float
            Maximum thrust per motor
        max_rpm : float
            Maximum RPM
            
        Returns
        -------
        np.ndarray
            (num_drones, 4) RPM commands
        
        """
        rpm = np.zeros((self.num_drones, 4))
        hover_thrust = mass_per_drone * self.GRAVITY / 4  # Per motor
        
        for i in range(self.num_drones):
            # Total vertical thrust
            total_thrust = forces[i, 2]
            thrust_per_motor = total_thrust / 4
            
            # Lateral forces create differential thrust (simplified)
            # f_x -> pitch, f_y -> roll
            f_x = forces[i, 0]
            f_y = forces[i, 1]
            
            # Simple moment allocation: distribute lateral forces
            differential = np.array([
                f_x / 2,   # Pitch: motors 0,2 increase, 1,3 decrease
                f_y / 2,   # Roll: motors 0,1 increase, 2,3 decrease
                -f_x / 2,
                -f_y / 2
            ])
            
            # Add the drone's own hover thrust. The allocated force is the extra
            # wrench contribution on the payload, not the total thrust needed to
            # keep the drone itself airborne.
            thrust_cmd = hover_thrust + thrust_per_motor + differential
            thrust_cmd = np.clip(thrust_cmd, 0, max_thrust_per_motor)
            
            # Convert to RPM (approximate: thrust ∝ RPM²)
            rpm[i, :] = np.sqrt(thrust_cmd / max_thrust_per_motor) * max_rpm
        
        return rpm

    ################################################################################

    @property
    def GRAVITY(self):
        """Gravitational acceleration."""
        return 9.81


class ContextConditionedForceAllocator:
    """High-level force allocator that uses context-inferred health states."""
    
    def __init__(self, solver: ForceAllocationSolver):
        """Initialize allocator.
        
        Parameters
        ----------
        solver : ForceAllocationSolver
            The underlying force allocation solver
        
        """
        self.solver = solver

    ################################################################################

    def allocate(self,
                 grasp_matrix: np.ndarray,
                 desired_wrench: np.ndarray,
                 health_states: np.ndarray,
                 effectiveness: np.ndarray
                 ) -> Tuple[np.ndarray, dict]:
        """Allocate forces using context-conditioned grasp matrix.
        
        Parameters
        ----------
        grasp_matrix : np.ndarray
            (6, 3*num_drones) nominal grasp matrix
        desired_wrench : np.ndarray
            (6,) desired payload wrench
        health_states : np.ndarray
            (num_drones,) inferred health states
        effectiveness : np.ndarray
            (num_drones,) effectiveness coefficients
            
        Returns
        -------
        tuple
            (rpm_commands, info_dict)
        
        """
        # Solve force allocation
        forces, opt_value = self.solver.solve(
            grasp_matrix,
            desired_wrench,
            effectiveness=effectiveness
        )
        
        # Allocate to individual drones
        per_drone_forces, force_magnitudes = self.solver.allocate_to_drones(forces)
        
        # Convert to RPM
        rpm = self.solver.forces_to_rpm(per_drone_forces)
        
        # Prepare info dict
        info = {
            'forces': forces,
            'per_drone_forces': per_drone_forces,
            'force_magnitudes': force_magnitudes,
            'optimization_value': opt_value,
            'health_states': health_states,
            'effectiveness': effectiveness
        }
        
        return rpm, info
