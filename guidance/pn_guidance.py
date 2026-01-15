"""
Proportional Navigation (PN) Guidance Implementation

Based on theory from MISSILE_GNC.pdf and MATLAB reference (INITIAL_CONDITIONS.m).

Implements three variants:
1. Pure Proportional Navigation (PPN)
2. Augmented Proportional Navigation (APN)  
3. True Proportional Navigation (TPN)

Reference parameters from MATLAB:
    Kdc = 1.1   (DC gain)
    Ka = 4.5    (Acceleration gain)
    Ki = 14.3   (Integral gain)
    Kr = -0.37  (Rate gain)
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Tuple
import numpy as np

from .guidance_interface import GuidanceInterface, GuidanceState, GuidanceCommand


class GuidanceLaw(Enum):
    """Types of Proportional Navigation guidance laws."""
    PPN = "pure_pn"           # Pure Proportional Navigation
    APN = "augmented_pn"      # Augmented PN (accounts for target acceleration)
    TPN = "true_pn"           # True PN (acceleration perpendicular to velocity)
    ZEM = "zero_effort_miss"  # Zero Effort Miss guidance


@dataclass
class PNGuidanceParams:
    """
    Tunable parameters for Proportional Navigation guidance.
    
    Based on MATLAB reference INITIAL_CONDITIONS.m:
        Kdc = 1.1   - DC gain for steady-state tracking
        Ka = 4.5    - Acceleration feedback gain
        Ki = 14.3   - Integral gain for error elimination
        Kr = -0.37  - Rate feedback gain (negative for stability)
    
    Attributes:
        N: Navigation constant (typically 3-5, higher = more aggressive)
        Kdc: DC gain for controller
        Ka: Acceleration gain
        Ki: Integral gain
        Kr: Rate gain (typically negative)
        guidance_law: Type of PN guidance to use
        max_acceleration: Maximum commanded acceleration (m/s²)
        max_lateral_g: Maximum lateral G-load
    """
    # Navigation constant - the key tunable parameter
    N: float = 4.0
    
    # Controller gains - DISABLED (Raw PN)
    Kdc: float = 1.0
    Ka: float = 1.0
    Ki: float = 0.0
    Kr: float = 0.0
    
    # Guidance law type
    guidance_law: GuidanceLaw = GuidanceLaw.PPN
    
    # Physical limits
    max_acceleration: float = 400.0  # m/s² (~40g)
    max_lateral_g: float = 40.0      # Maximum lateral G-load
    
    # Target velocity (from MATLAB)
    V_T: float = 600.0  # m/s (reference target speed)
    
    # Smoothing
    los_rate_filter: float = 1.0  # Low-pass filter for LOS rate (0-1) - 1.0 = NO filtering
    
    def to_dict(self) -> dict:
        """Convert parameters to dictionary."""
        return {
            'N': self.N,
            'Kdc': self.Kdc,
            'Ka': self.Ka,
            'Ki': self.Ki,
            'Kr': self.Kr,
            'guidance_law': self.guidance_law.value,
            'max_acceleration': self.max_acceleration,
            'max_lateral_g': self.max_lateral_g,
            'V_T': self.V_T,
            'los_rate_filter': self.los_rate_filter
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> 'PNGuidanceParams':
        """Create parameters from dictionary."""
        if 'guidance_law' in data and isinstance(data['guidance_law'], str):
            data['guidance_law'] = GuidanceLaw(data['guidance_law'])
        return cls(**data)


class PNGuidance(GuidanceInterface):
    """
    Proportional Navigation Guidance Implementation.
    
    The fundamental principle: accelerate in proportion to the Line-of-Sight (LOS)
    rate to maintain a collision course.
    
    Basic equation: a_c = N * V_c * d(lambda)/dt
    
    Where:
        a_c = commanded acceleration
        N = navigation constant (3-5 typically)
        V_c = closing velocity
        d(lambda)/dt = LOS rotation rate
    
    Usage:
        params = PNGuidanceParams(N=4.0, guidance_law=GuidanceLaw.APN)
        guidance = PNGuidance(params)
        
        state = GuidanceState(
            missile_pos=np.array([0, 0, 100]),
            missile_vel=np.array([100, 0, 50]),
            missile_accel=np.zeros(3),
            target_pos=np.array([5000, 500, 2000]),
            target_vel=np.array([-300, 0, 0])
        )
        
        command = guidance.compute_command(state)
        print(f"Commanded acceleration: {command.acceleration}")
    """
    
    def __init__(self, params: Optional[PNGuidanceParams] = None):
        """
        Initialize PN Guidance.
        
        Args:
            params: Guidance parameters. Uses defaults if None.
        """
        self.params = params or PNGuidanceParams()
        
        # Internal state for filtering and integration
        self._prev_los_unit: Optional[np.ndarray] = None
        self._prev_los_rate: float = 0.0
        self._los_rate_filtered: float = 0.0
        self._integral_error: float = 0.0
        self._prev_time: float = 0.0
        
        # History for debugging
        self._history = []
    
    def reset(self) -> None:
        """Reset internal state for new engagement."""
        self._prev_los_unit = None
        self._prev_los_rate = 0.0
        self._los_rate_filtered = 0.0
        self._integral_error = 0.0
        self._prev_time = 0.0
        self._history = []
    
    def get_parameters(self) -> dict:
        """Get current guidance parameters."""
        return self.params.to_dict()
    
    def set_parameters(self, **kwargs) -> None:
        """
        Set guidance parameters.
        
        Example:
            guidance.set_parameters(N=5.0, guidance_law=GuidanceLaw.APN)
        """
        for key, value in kwargs.items():
            if hasattr(self.params, key):
                setattr(self.params, key, value)
    
    def _compute_los_rate_vector(
        self,
        los_unit: np.ndarray,
        range_val: float,
        rel_vel: np.ndarray,
        dt: float
    ) -> np.ndarray:
        """
        Compute LOS rate as a vector (for 3D guidance).
        
        The LOS rate vector is the angular velocity of the LOS line.
        For PN guidance, we need the direction of rotation to command
        acceleration that nullifies this rotation.
        
        omega = (R x Vrel) / |R|^2 = (los_unit x Vrel) / R
        
        But for commanding acceleration, we need the direction perpendicular
        to LOS that the acceleration should point to reduce LOS rate.
        
        Returns the perpendicular velocity divided by range (units: rad/s in each axis)
        """
        if range_val < 1.0:
            return np.zeros(3)
        
        # Velocity component along LOS
        vel_along_los = np.dot(rel_vel, los_unit) * los_unit
        
        # Velocity perpendicular to LOS - this causes LOS rotation
        vel_perp = rel_vel - vel_along_los
        
        # LOS rate vector: direction shows which way LOS is rotating
        # Magnitude is the angular rate
        los_rate_vec = vel_perp / range_val
        
        return los_rate_vec
    
    def _compute_ppn_command(
        self,
        closing_vel: float,
        los_rate_vec: np.ndarray,
        missile_vel: np.ndarray
    ) -> np.ndarray:
        """
        Pure Proportional Navigation.
        
        a_c = N * V_c * omega_los
        
        The acceleration command is in the direction that nullifies the LOS rate.
        Since los_rate_vec shows how the LOS is rotating due to target motion,
        we need to accelerate in the OPPOSITE direction to cancel it.
        
        For a collision course, we want LOS rate = 0, so we accelerate to
        counteract any LOS rotation.
        """
        N = self.params.N
        
        # Ensure positive closing velocity for the formula
        # If closing_vel is negative (diverging), we still need to maneuver
        eff_closing_vel = max(abs(closing_vel), 100.0)  # Minimum 100 m/s for responsiveness
        
        # Commanded acceleration to nullify LOS rate
        # Positive sign because we want to match the rotation direction to intercept
        a_cmd = N * eff_closing_vel * los_rate_vec
        
        return a_cmd
    
    def _compute_apn_command(
        self,
        closing_vel: float,
        los_rate_vec: np.ndarray,
        los_unit: np.ndarray,
        missile_vel: np.ndarray,
        target_accel: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Augmented Proportional Navigation.
        
        a_c = N * V_c * omega_los + (N/2) * a_T_perp
        
        Adds a term to compensate for target maneuvering.
        The target acceleration term is only the component perpendicular to LOS.
        """
        N = self.params.N
        
        # Base PPN command
        eff_closing_vel = max(abs(closing_vel), 100.0)
        a_cmd = N * eff_closing_vel * los_rate_vec
        
        # Augmentation for target acceleration
        if target_accel is not None and np.linalg.norm(target_accel) > 0.1:
            # Get component of target accel perpendicular to LOS
            at_along_los = np.dot(target_accel, los_unit) * los_unit
            at_perp = target_accel - at_along_los
            a_cmd += (N / 2.0) * at_perp
        
        return a_cmd
    
    def _compute_tpn_command(
        self,
        closing_vel: float,
        los_rate_vec: np.ndarray,
        los_unit: np.ndarray,
        missile_vel: np.ndarray
    ) -> np.ndarray:
        """
        True Proportional Navigation.
        
        Acceleration is perpendicular to missile velocity vector
        (not to LOS like in PPN).
        """
        N = self.params.N
        missile_speed = np.linalg.norm(missile_vel)
        
        if missile_speed < 1:
            return np.zeros(3)
        
        vel_unit = missile_vel / missile_speed
        
        # LOS rate magnitude
        omega = np.linalg.norm(los_rate_vec)
        
        # Direction: perpendicular to velocity, in plane of velocity and LOS
        # Use cross product to find perpendicular direction
        perp = np.cross(vel_unit, los_unit)
        perp_norm = np.linalg.norm(perp)
        
        if perp_norm < 1e-6:
            return np.zeros(3)
        
        perp_unit = perp / perp_norm
        
        # Acceleration perpendicular to velocity
        accel_dir = np.cross(perp_unit, vel_unit)
        
        # Check which direction to turn
        if np.dot(los_rate_vec, accel_dir) < 0:
            accel_dir = -accel_dir
        
        a_cmd = N * closing_vel * omega * accel_dir
        
        return a_cmd
    
    def _compute_zem_command(
        self,
        state: GuidanceState,
        tgo: float
    ) -> np.ndarray:
        """
        Zero Effort Miss (ZEM) guidance.
        
        a_c = N * ZEM / t_go^2
        
        Where ZEM is the miss distance with zero control effort.
        """
        if tgo < 0.1:
            tgo = 0.1
        
        N = self.params.N
        
        # Zero effort miss calculation
        rel_pos = state.target_pos - state.missile_pos
        rel_vel = state.target_vel - state.missile_vel
        
        # ZEM = r + v * tgo (where we'd end up with no acceleration)
        zem = rel_pos + rel_vel * tgo
        
        # Commanded acceleration to nullify ZEM
        a_cmd = N * zem / (tgo ** 2)
        
        return a_cmd
    
    def _apply_gains(
        self,
        a_cmd: np.ndarray,
        state: GuidanceState
    ) -> np.ndarray:
        """
        Apply controller gains from MATLAB reference.
        
        Uses Kdc, Ka, Ki, Kr gains for enhanced control.
        """
        params = self.params
        dt = state.dt
        
        # Current acceleration magnitude
        accel_mag = np.linalg.norm(a_cmd)
        
        # DC gain
        a_cmd = a_cmd * params.Kdc
        
        # Rate feedback (derivative action)
        a_rate = (np.linalg.norm(a_cmd) - self._prev_los_rate) / dt if dt > 0 else 0
        rate_correction = params.Kr * a_rate
        
        # Apply rate correction proportionally
        if accel_mag > 0:
            a_cmd = a_cmd * (1 + rate_correction / accel_mag)
        
        self._prev_los_rate = accel_mag
        
        return a_cmd
    
    def compute_command(self, state: GuidanceState) -> GuidanceCommand:
        """
        Compute guidance command based on current state.
        
        Args:
            state: Current missile and target state
            
        Returns:
            GuidanceCommand with acceleration and thrust commands
        """
        # Extract state
        m_pos = state.missile_pos
        m_vel = state.missile_vel
        t_pos = state.target_pos
        t_vel = state.target_vel
        t_accel = state.target_accel
        dt = state.dt
        
        # Compute LOS geometry
        los_unit, range_val, closing_vel, los_rate_scalar = self.compute_los_geometry(
            m_pos, m_vel, t_pos, t_vel
        )
        
        # Relative velocity
        rel_vel = t_vel - m_vel
        
        # Compute LOS rate vector (for 3D)
        los_rate_vec = self._compute_los_rate_vector(los_unit, range_val, rel_vel, dt)
        
        # Apply low-pass filter to LOS rate
        alpha = self.params.los_rate_filter
        if self._prev_los_unit is not None:
            self._los_rate_filtered = (
                alpha * np.linalg.norm(los_rate_vec) + 
                (1 - alpha) * self._los_rate_filtered
            )
        else:
            self._los_rate_filtered = np.linalg.norm(los_rate_vec)
        
        # Estimate time to intercept
        m_speed = np.linalg.norm(m_vel)
        tgo = self.estimate_time_to_intercept(range_val, closing_vel, m_speed)
        
        # Predict intercept point
        intercept_point, _ = self.predict_intercept_point(
            m_pos, m_vel, t_pos, t_vel, t_accel
        )
        
        # Compute guidance command based on selected law
        if self.params.guidance_law == GuidanceLaw.PPN:
            a_cmd = self._compute_ppn_command(closing_vel, los_rate_vec, m_vel)
        elif self.params.guidance_law == GuidanceLaw.APN:
            a_cmd = self._compute_apn_command(closing_vel, los_rate_vec, los_unit, m_vel, t_accel)
        elif self.params.guidance_law == GuidanceLaw.TPN:
            a_cmd = self._compute_tpn_command(closing_vel, los_rate_vec, los_unit, m_vel)
        elif self.params.guidance_law == GuidanceLaw.ZEM:
            a_cmd = self._compute_zem_command(state, tgo)
        else:
            a_cmd = self._compute_ppn_command(closing_vel, los_rate_vec, m_vel)
        
        # Apply controller gains
        a_cmd = self._apply_gains(a_cmd, state)
        
        # Apply acceleration limits
        accel_mag = np.linalg.norm(a_cmd)
        if accel_mag > self.params.max_acceleration:
            a_cmd = a_cmd * (self.params.max_acceleration / accel_mag)
            accel_mag = self.params.max_acceleration
        
        # Compute thrust direction and magnitude
        if m_speed > 1:
            # Desired velocity direction (current velocity + acceleration adjustment)
            desired_dir = m_vel / m_speed
            if accel_mag > 0:
                # Blend current direction with acceleration direction
                blend = 0.3  # How much to adjust based on guidance
                new_dir = desired_dir + blend * (a_cmd / (accel_mag + 1e-6))
                thrust_dir = new_dir / (np.linalg.norm(new_dir) + 1e-6)
            else:
                thrust_dir = desired_dir
        else:
            # Point toward target if stationary
            thrust_dir = los_unit
        
        # Thrust magnitude (normalized)
        # Higher thrust when closing, lower when diverging
        if closing_vel > 0:
            thrust_mag = min(1.0, 0.5 + 0.5 * closing_vel / 500.0)
        else:
            thrust_mag = 1.0  # Full thrust if not closing
        
        # Store previous LOS for rate calculation
        self._prev_los_unit = los_unit.copy()
        
        # Create command
        command = GuidanceCommand(
            acceleration=a_cmd,
            thrust_direction=thrust_dir,
            thrust_magnitude=thrust_mag,
            los_rate=self._los_rate_filtered,
            closing_velocity=closing_vel,
            time_to_intercept=tgo,
            predicted_intercept=intercept_point
        )
        
        # Store in history for debugging
        self._history.append({
            'time': state.time,
            'range': range_val,
            'los_rate': los_rate_scalar,
            'closing_vel': closing_vel,
            'accel_mag': accel_mag,
            'tgo': tgo
        })
        
        return command
    
    def get_history(self) -> list:
        """Get guidance computation history for analysis."""
        return self._history


def create_guidance(
    guidance_type: str = "ppn",
    N: float = 4.0,
    **kwargs
) -> PNGuidance:
    """
    Factory function to create PN guidance with specified type.
    
    Args:
        guidance_type: One of 'ppn', 'apn', 'tpn', 'zem'
        N: Navigation constant
        **kwargs: Additional parameters for PNGuidanceParams
        
    Returns:
        Configured PNGuidance instance
    """
    law_map = {
        'ppn': GuidanceLaw.PPN,
        'apn': GuidanceLaw.APN,
        'tpn': GuidanceLaw.TPN,
        'zem': GuidanceLaw.ZEM,
        'pure_pn': GuidanceLaw.PPN,
        'augmented_pn': GuidanceLaw.APN,
        'true_pn': GuidanceLaw.TPN,
        'zero_effort_miss': GuidanceLaw.ZEM
    }
    
    guidance_law = law_map.get(guidance_type.lower(), GuidanceLaw.PPN)
    
    params = PNGuidanceParams(
        N=N,
        guidance_law=guidance_law,
        **kwargs
    )
    
    return PNGuidance(params)
