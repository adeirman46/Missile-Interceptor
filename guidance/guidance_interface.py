"""
Guidance Interface - Abstract base class for all guidance laws.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Tuple, Optional
import numpy as np


@dataclass
class GuidanceState:
    """State information for guidance calculations."""
    # Missile state
    missile_pos: np.ndarray      # [x, y, z] in meters
    missile_vel: np.ndarray      # [vx, vy, vz] in m/s
    missile_accel: np.ndarray    # Current acceleration
    
    # Target state
    target_pos: np.ndarray       # [x, y, z] in meters
    target_vel: np.ndarray       # [vx, vy, vz] in m/s
    target_accel: Optional[np.ndarray] = None  # If known
    
    # Time
    dt: float = 0.01  # Time step in seconds
    time: float = 0.0  # Current simulation time


@dataclass
class GuidanceCommand:
    """Output command from guidance law."""
    acceleration: np.ndarray     # Commanded acceleration [ax, ay, az] in m/s²
    thrust_direction: np.ndarray  # Unit vector for thrust direction
    thrust_magnitude: float       # Thrust magnitude (0-1 normalized)
    
    # Debug info
    los_rate: float = 0.0        # Line-of-sight rate
    closing_velocity: float = 0.0
    time_to_intercept: float = 0.0
    predicted_intercept: Optional[np.ndarray] = None


class GuidanceInterface(ABC):
    """
    Abstract base class for missile guidance laws.
    
    All guidance implementations must inherit from this class and implement
    the compute_command method.
    """
    
    @abstractmethod
    def compute_command(self, state: GuidanceState) -> GuidanceCommand:
        """
        Compute guidance command based on current state.
        
        Args:
            state: Current missile and target state
            
        Returns:
            GuidanceCommand with acceleration and thrust commands
        """
        pass
    
    @abstractmethod
    def reset(self) -> None:
        """Reset guidance internal state for new engagement."""
        pass
    
    @abstractmethod
    def get_parameters(self) -> dict:
        """Get current guidance parameters."""
        pass
    
    @abstractmethod
    def set_parameters(self, **kwargs) -> None:
        """Set guidance parameters."""
        pass
    
    def compute_los_geometry(
        self, 
        missile_pos: np.ndarray, 
        missile_vel: np.ndarray,
        target_pos: np.ndarray, 
        target_vel: np.ndarray
    ) -> Tuple[np.ndarray, float, float, float]:
        """
        Compute Line-of-Sight (LOS) geometry between missile and target.
        
        Returns:
            Tuple of (los_unit_vector, range, closing_velocity, los_rate)
        """
        # Relative position (from missile to target)
        rel_pos = target_pos - missile_pos
        range_val = np.linalg.norm(rel_pos)
        
        if range_val < 1e-6:
            return np.array([1.0, 0.0, 0.0]), 0.0, 0.0, 0.0
        
        # LOS unit vector (pointing from missile to target)
        los_unit = rel_pos / range_val
        
        # Relative velocity (target velocity - missile velocity)
        # Positive component along LOS means target is moving away
        rel_vel = target_vel - missile_vel
        
        # Closing velocity: rate at which range is decreasing
        # closing_vel > 0 means missile is approaching target
        # V_c = -dR/dt = -(V_t - V_m) · LOS = (V_m - V_t) · LOS
        closing_vel = -np.dot(rel_vel, los_unit)
        
        # LOS rate calculation:
        # The angular rate of the LOS vector is given by:
        # omega = (V_rel_perp) / R
        # where V_rel_perp is the component of relative velocity perpendicular to LOS
        vel_along_los = np.dot(rel_vel, los_unit) * los_unit
        vel_perpendicular = rel_vel - vel_along_los
        
        # LOS rate magnitude
        los_rate = np.linalg.norm(vel_perpendicular) / range_val
        
        return los_unit, range_val, closing_vel, los_rate
    
    def estimate_time_to_intercept(
        self,
        range_val: float,
        closing_vel: float,
        missile_speed: float
    ) -> float:
        """
        Estimate time to intercept.
        
        Uses closing velocity if positive, otherwise missile speed.
        """
        if closing_vel > 10:  # Good closing velocity
            return range_val / closing_vel
        elif missile_speed > 10:
            return range_val / missile_speed
        else:
            return range_val / 100  # Default assumption
    
    def predict_intercept_point(
        self,
        missile_pos: np.ndarray,
        missile_vel: np.ndarray,
        target_pos: np.ndarray,
        target_vel: np.ndarray,
        target_accel: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, float]:
        """
        Predict the intercept point using lead pursuit.
        
        Returns:
            Tuple of (predicted_position, time_to_intercept)
        """
        los_unit, range_val, closing_vel, _ = self.compute_los_geometry(
            missile_pos, missile_vel, target_pos, target_vel
        )
        
        missile_speed = np.linalg.norm(missile_vel)
        tgo = self.estimate_time_to_intercept(range_val, closing_vel, missile_speed)
        tgo = np.clip(tgo, 0.1, 120.0)  # Clamp to reasonable values
        
        # Linear prediction
        predicted_pos = target_pos + target_vel * tgo
        
        # Add quadratic term if acceleration known
        if target_accel is not None:
            predicted_pos += 0.5 * target_accel * tgo ** 2
        
        return predicted_pos, tgo
