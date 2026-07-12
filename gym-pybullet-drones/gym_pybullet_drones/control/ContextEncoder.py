"""Context encoder for inferring agent health states from trajectory history.

Uses GRU-based recurrent network to map observation/action trajectories
to latent context embeddings that represent agent health states.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple


class ContextEncoder(nn.Module):
    """GRU-based context encoder for inferring agent health states.
    
    Maps trajectory history τ_t = (o_{t-k}, a_{t-k}, ..., o_t, a_t)
    to latent embedding z_t that summarizes agent operating regime.
    """
    
    def __init__(self,
                 obs_dim: int,
                 action_dim: int,
                 latent_dim: int = 32,
                 hidden_dim: int = 64,
                 num_drones: int = 2,
                 num_health_states: int = 3):
        """Initialize context encoder.
        
        Parameters
        ----------
        obs_dim : int
            Observation space dimension
        action_dim : int
            Action space dimension (per drone)
        latent_dim : int
            Latent embedding dimension
        hidden_dim : int
            GRU hidden state dimension
        num_drones : int
            Number of drones
        num_health_states : int
            Number of possible health states (default: 3 = nominal/degraded/failed)
        
        """
        super().__init__()
        
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.num_drones = num_drones
        self.num_health_states = num_health_states
        
        # Input projection: concatenate observation and action
        input_dim = obs_dim + num_drones * action_dim + 6  # +6 for residual wrench
        
        # GRU encoder for temporal modeling
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )
        
        # Latent embedding projection
        self.latent_proj = nn.Sequential(
            nn.Linear(hidden_dim, latent_dim),
            nn.ReLU()
        )
        
        # Health state decoder: maps latent to health probabilities per drone
        self.health_decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_drones * num_health_states)
        )
        
        # Effectiveness decoder: maps latent to effectiveness coefficients
        self.effectiveness_decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_drones),
            nn.Sigmoid()  # Output in [0, 1]
        )

        # Residual decoder: predicts current payload wrench residual (self-supervised signal)
        self.residual_decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 6),
        )

    ################################################################################

    def forward(self,
                obs_history: torch.Tensor,
                action_history: torch.Tensor,
                residual_history: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass through context encoder.

        Parameters
        ----------
        obs_history : torch.Tensor
            (batch, history_size, obs_dim) observation history
        action_history : torch.Tensor
            (batch, history_size, num_drones, action_dim) action history
        residual_history : torch.Tensor
            (batch, history_size, 6) residual wrench history

        Returns
        -------
        tuple
            (latent_context, health_logits, effectiveness, predicted_residual)

        """
        batch_size, history_size = obs_history.shape[0], obs_history.shape[1]

        # Flatten action history for concatenation
        action_flat = action_history.view(batch_size, history_size, -1)

        # Concatenate observation, action, and residual
        x = torch.cat([obs_history, action_flat, residual_history], dim=-1)

        # GRU encoding
        gru_out, _ = self.gru(x)  # (batch, history_size, hidden_dim)

        # Use last timestep for latent embedding
        latent = self.latent_proj(gru_out[:, -1, :])  # (batch, latent_dim)

        # Decode health states
        health_logits = self.health_decoder(latent)  # (batch, num_drones * num_health_states)
        health_logits = health_logits.view(batch_size, self.num_drones, self.num_health_states)

        # Decode effectiveness coefficients
        effectiveness = self.effectiveness_decoder(latent)  # (batch, num_drones)

        # Decode residual wrench (self-supervised fault signal)
        predicted_residual = self.residual_decoder(latent)  # (batch, 6)

        return latent, health_logits, effectiveness, predicted_residual

    ################################################################################

    def infer_health_state(self,
                          obs_history: np.ndarray,
                          action_history: np.ndarray,
                          residual_history: np.ndarray
                          ) -> Tuple[np.ndarray, np.ndarray]:
        """Infer health states from trajectory history.
        
        Parameters
        ----------
        obs_history : np.ndarray
            (history_size, obs_dim)
        action_history : np.ndarray
            (history_size, num_drones, action_dim)
        residual_history : np.ndarray
            (history_size, 6)
            
        Returns
        -------
        tuple
            (health_states, effectiveness_coefficients)
        
        """
        # Convert to torch tensors and add batch dimension
        obs_tensor = torch.FloatTensor(obs_history).unsqueeze(0)
        action_tensor = torch.FloatTensor(action_history).unsqueeze(0)
        residual_tensor = torch.FloatTensor(residual_history).unsqueeze(0)
        
        with torch.no_grad():
            latent, health_logits, effectiveness, _ = self.forward(
                obs_tensor, action_tensor, residual_tensor
            )
        
        # Get health state with highest probability
        health_probs = torch.softmax(health_logits, dim=-1)
        health_states = torch.argmax(health_probs, dim=-1).squeeze(0).cpu().numpy()
        
        # Get effectiveness coefficients
        effectiveness_coeffs = effectiveness.squeeze(0).cpu().numpy()
        
        return health_states, effectiveness_coeffs


class ContextDecoderLoss(nn.Module):
    """Loss function for context encoder training.
    
    Combines:
    1. Residual dynamics prediction loss
    2. Health state classification loss
    3. Regularization on latent codes
    """
    
    def __init__(self, alpha: float = 1.0, beta: float = 1.0):
        """Initialize loss function.
        
        Parameters
        ----------
        alpha : float
            Weight for residual prediction loss
        beta : float
            Weight for health state classification loss
        
        """
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.residual_loss = nn.MSELoss()
        self.health_loss = nn.CrossEntropyLoss()

    ################################################################################

    def forward(self,
                predicted_residual: torch.Tensor,
                observed_residual: torch.Tensor,
                health_logits: torch.Tensor,
                true_health_states: torch.Tensor,
                latent: torch.Tensor
                ) -> torch.Tensor:
        """Compute loss.
        
        Parameters
        ----------
        predicted_residual : torch.Tensor
            (batch,) predicted residual wrench
        observed_residual : torch.Tensor
            (batch, 6) observed residual wrench
        health_logits : torch.Tensor
            (batch, num_drones, num_health_states) logits
        true_health_states : torch.Tensor
            (batch, num_drones) ground truth health states
        latent : torch.Tensor
            (batch, latent_dim) latent embeddings
            
        Returns
        -------
        torch.Tensor
            Scalar loss value
        
        """
        # Residual prediction loss
        residual_loss = self.residual_loss(predicted_residual, observed_residual)
        
        # Health state classification loss
        batch_size, num_drones = health_logits.shape[0], health_logits.shape[1]
        health_logits_flat = health_logits.view(batch_size * num_drones, -1)
        true_health_flat = true_health_states.view(batch_size * num_drones)
        health_cls_loss = self.health_loss(health_logits_flat, true_health_flat)
        
        # L2 regularization on latent codes
        latent_reg = torch.norm(latent, p=2, dim=-1).mean()
        
        # Total loss
        total_loss = self.alpha * residual_loss + self.beta * health_cls_loss + 0.01 * latent_reg
        
        return total_loss
