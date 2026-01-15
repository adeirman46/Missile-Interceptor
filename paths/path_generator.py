"""
Path Generator

Generates UAV trajectories based on PathConfig specifications.
Returns position and velocity at any time t.
"""

from dataclasses import dataclass
from typing import Tuple, Optional, List
import numpy as np
from scipy import interpolate

from .path_types import PathType, PathConfig, InterpolationType


@dataclass
class PathPoint:
    """A single point on the path with position and velocity."""
    position: np.ndarray   # [x, y, z] in meters
    velocity: np.ndarray   # [vx, vy, vz] in m/s
    time: float           # Time in seconds
    
    # Optional derivative info
    acceleration: Optional[np.ndarray] = None


class PathGenerator:
    """
    Generates UAV trajectory points from a PathConfig.
    
    Usage:
        config = PathConfig(path_type=PathType.ZIGZAG, ...)
        generator = PathGenerator(config)
        
        # Get state at time t
        point = generator.get_point(t=5.0)
        print(point.position, point.velocity)
        
        # Get full trajectory
        trajectory = generator.get_trajectory(dt=0.1)
    """
    
    def __init__(self, config: PathConfig):
        """
        Initialize path generator.
        
        Args:
            config: Path configuration
        """
        self.config = config
        self._setup_path()
    
    def _setup_path(self):
        """Set up path-specific state and interpolators."""
        cfg = self.config
        
        # For waypoint paths, set up spline interpolation
        if cfg.path_type == PathType.CUSTOM_WAYPOINTS:
            self._setup_waypoint_interpolation()
        
        # For circular paths, calculate start position if not specified
        if cfg.path_type == PathType.CIRCULAR:
            if cfg.center is None:
                # Center the circle around start position
                cfg.center = cfg.start_position - np.array([cfg.radius, 0, 0])
        
        # Random evasive state
        if cfg.path_type == PathType.EVASIVE_RANDOM:
            self._evasive_state = {
                'last_change': 0.0,
                'current_direction': np.array([np.cos(cfg.heading), np.sin(cfg.heading), 0]),
                'turn_rate': 0.0,
                'climb_rate': 0.0
            }
            np.random.seed(42)  # Reproducible randomness
    
    def _setup_waypoint_interpolation(self):
        """Set up spline interpolation for waypoint paths."""
        cfg = self.config
        waypoints = cfg.waypoints
        
        if len(waypoints) < 2:
            raise ValueError("Waypoint path requires at least 2 waypoints")
        
        # Calculate cumulative distances
        distances = [0.0]
        for i in range(1, len(waypoints)):
            d = np.linalg.norm(waypoints[i] - waypoints[i-1])
            distances.append(distances[-1] + d)
        
        total_distance = distances[-1]
        
        # Convert distances to times based on speed
        times = [d / cfg.speed for d in distances]
        
        # Store for later use
        self._waypoint_times = times
        self._total_distance = total_distance
        
        # Create interpolators for each dimension
        wp_array = np.array([wp for wp in waypoints])
        
        if cfg.interpolation == InterpolationType.LINEAR:
            self._x_interp = interpolate.interp1d(times, wp_array[:, 0], kind='linear', fill_value='extrapolate')
            self._y_interp = interpolate.interp1d(times, wp_array[:, 1], kind='linear', fill_value='extrapolate')
            self._z_interp = interpolate.interp1d(times, wp_array[:, 2], kind='linear', fill_value='extrapolate')
        
        elif cfg.interpolation == InterpolationType.CUBIC_SPLINE:
            if len(waypoints) >= 4:
                self._x_interp = interpolate.CubicSpline(times, wp_array[:, 0])
                self._y_interp = interpolate.CubicSpline(times, wp_array[:, 1])
                self._z_interp = interpolate.CubicSpline(times, wp_array[:, 2])
            else:
                # Fall back to linear if not enough points for cubic
                self._x_interp = interpolate.interp1d(times, wp_array[:, 0], kind='linear', fill_value='extrapolate')
                self._y_interp = interpolate.interp1d(times, wp_array[:, 1], kind='linear', fill_value='extrapolate')
                self._z_interp = interpolate.interp1d(times, wp_array[:, 2], kind='linear', fill_value='extrapolate')
        
        else:  # Bezier - simplified as cubic spline
            self._x_interp = interpolate.CubicSpline(times, wp_array[:, 0]) if len(waypoints) >= 4 else \
                            interpolate.interp1d(times, wp_array[:, 0], fill_value='extrapolate')
            self._y_interp = interpolate.CubicSpline(times, wp_array[:, 1]) if len(waypoints) >= 4 else \
                            interpolate.interp1d(times, wp_array[:, 1], fill_value='extrapolate')
            self._z_interp = interpolate.CubicSpline(times, wp_array[:, 2]) if len(waypoints) >= 4 else \
                            interpolate.interp1d(times, wp_array[:, 2], fill_value='extrapolate')
    
    def get_point(self, t: float) -> PathPoint:
        """
        Get position and velocity at time t.
        
        Args:
            t: Time in seconds from start
            
        Returns:
            PathPoint with position and velocity
        """
        cfg = self.config
        
        # Clamp time
        t = max(0, min(t, cfg.duration))
        
        if cfg.path_type == PathType.STRAIGHT_LINE:
            return self._get_straight_line_point(t)
        elif cfg.path_type == PathType.CIRCULAR:
            return self._get_circular_point(t)
        elif cfg.path_type == PathType.SINUSOIDAL:
            return self._get_sinusoidal_point(t)
        elif cfg.path_type == PathType.ZIGZAG:
            return self._get_zigzag_point(t)
        elif cfg.path_type == PathType.SPIRAL:
            return self._get_spiral_point(t)
        elif cfg.path_type == PathType.FIGURE_EIGHT:
            return self._get_figure_eight_point(t)
        elif cfg.path_type == PathType.EVASIVE_RANDOM:
            return self._get_evasive_point(t)
        elif cfg.path_type == PathType.CUSTOM_WAYPOINTS:
            return self._get_waypoint_point(t)
        else:
            # Default to straight line
            return self._get_straight_line_point(t)
    
    def _get_straight_line_point(self, t: float) -> PathPoint:
        """Generate straight line trajectory."""
        cfg = self.config
        
        # Direction from heading
        direction = np.array([
            np.cos(cfg.heading),
            np.sin(cfg.heading),
            0.0  # Level flight
        ])
        
        velocity = direction * cfg.speed
        position = cfg.start_position + velocity * t
        
        return PathPoint(
            position=position,
            velocity=velocity,
            time=t,
            acceleration=np.zeros(3)
        )
    
    def _get_circular_point(self, t: float) -> PathPoint:
        """Generate circular orbit trajectory."""
        cfg = self.config
        
        # Angular velocity
        omega = cfg.speed / cfg.radius
        theta = omega * t * cfg.direction
        
        # Initial angle (start position relative to center)
        start_rel = cfg.start_position - cfg.center
        theta0 = np.arctan2(start_rel[1], start_rel[0])
        theta += theta0
        
        # Position on circle
        position = cfg.center + np.array([
            cfg.radius * np.cos(theta),
            cfg.radius * np.sin(theta),
            0.0
        ])
        position[2] = cfg.start_position[2]  # Maintain altitude
        
        # Velocity (tangent to circle)
        velocity = cfg.speed * cfg.direction * np.array([
            -np.sin(theta),
            np.cos(theta),
            0.0
        ])
        
        # Centripetal acceleration
        accel = -omega**2 * cfg.radius * np.array([
            np.cos(theta),
            np.sin(theta),
            0.0
        ])
        
        return PathPoint(
            position=position,
            velocity=velocity,
            time=t,
            acceleration=accel
        )
    
    def _get_sinusoidal_point(self, t: float) -> PathPoint:
        """Generate sinusoidal weaving trajectory."""
        cfg = self.config
        
        # Base direction
        base_dir = np.array([np.cos(cfg.heading), np.sin(cfg.heading), 0.0])
        
        # Perpendicular directions
        perp_y = np.array([-np.sin(cfg.heading), np.cos(cfg.heading), 0.0])
        perp_z = np.array([0.0, 0.0, 1.0])
        
        # Base position along heading
        base_pos = cfg.start_position + base_dir * cfg.speed * t
        
        # Sinusoidal offsets
        omega_y = 2 * np.pi * cfg.frequency_y
        omega_z = 2 * np.pi * cfg.frequency_z
        
        offset_y = cfg.amplitude_y * np.sin(omega_y * t)
        offset_z = cfg.amplitude_z * np.sin(omega_z * t + cfg.phase_offset)
        
        position = base_pos + perp_y * offset_y + perp_z * offset_z
        
        # Velocity (derivative)
        vel_offset_y = cfg.amplitude_y * omega_y * np.cos(omega_y * t)
        vel_offset_z = cfg.amplitude_z * omega_z * np.cos(omega_z * t + cfg.phase_offset)
        
        velocity = base_dir * cfg.speed + perp_y * vel_offset_y + perp_z * vel_offset_z
        
        # Acceleration (second derivative)
        accel_y = -cfg.amplitude_y * omega_y**2 * np.sin(omega_y * t)
        accel_z = -cfg.amplitude_z * omega_z**2 * np.sin(omega_z * t + cfg.phase_offset)
        
        acceleration = perp_y * accel_y + perp_z * accel_z
        
        return PathPoint(
            position=position,
            velocity=velocity,
            time=t,
            acceleration=acceleration
        )
    
    def _get_zigzag_point(self, t: float) -> PathPoint:
        """Generate zigzag evasive trajectory."""
        cfg = self.config
        
        # Base direction
        base_dir = np.array([np.cos(cfg.heading), np.sin(cfg.heading), 0.0])
        perp = np.array([-np.sin(cfg.heading), np.cos(cfg.heading), 0.0])
        
        # Triangular wave for zigzag
        period = cfg.zigzag_period
        phase = (t % period) / period  # 0 to 1 within period
        
        # Triangular wave: goes from -1 to 1 to -1
        if phase < 0.5:
            zigzag_factor = -1 + 4 * phase
        else:
            zigzag_factor = 3 - 4 * phase
        
        # Base position
        base_pos = cfg.start_position + base_dir * cfg.speed * t
        
        # Lateral offset
        offset = perp * cfg.zigzag_amplitude * zigzag_factor
        position = base_pos + offset
        
        # Velocity (approximate - sharp turns in zigzag)
        turn_speed = 4 * cfg.zigzag_amplitude / period
        if phase < 0.5:
            vel_perp = perp * turn_speed
        else:
            vel_perp = -perp * turn_speed
        
        velocity = base_dir * cfg.speed + vel_perp
        
        return PathPoint(
            position=position,
            velocity=velocity,
            time=t,
            acceleration=np.zeros(3)  # Discontinuous at turns
        )
    
    def _get_spiral_point(self, t: float) -> PathPoint:
        """Generate spiral trajectory."""
        cfg = self.config
        
        # Start from initial radius
        radius = cfg.radius + cfg.spiral_rate * t
        radius = max(100, radius)  # Minimum radius
        
        # Angular velocity changes with radius to maintain speed
        omega = cfg.speed / radius
        theta = omega * t
        
        # Get center or calculate from start
        center = cfg.center if cfg.center is not None else \
                cfg.start_position - np.array([cfg.radius, 0, 0])
        
        # Altitude changes
        altitude = cfg.start_position[2] + cfg.vertical_rate * t
        
        position = center + np.array([
            radius * np.cos(theta),
            radius * np.sin(theta),
            altitude - center[2]
        ])
        
        # Velocity (tangent + radial + vertical components)
        velocity = np.array([
            -omega * radius * np.sin(theta) + cfg.spiral_rate * np.cos(theta),
            omega * radius * np.cos(theta) + cfg.spiral_rate * np.sin(theta),
            cfg.vertical_rate
        ])
        
        return PathPoint(
            position=position,
            velocity=velocity,
            time=t
        )
    
    def _get_figure_eight_point(self, t: float) -> PathPoint:
        """Generate figure-eight trajectory."""
        cfg = self.config
        
        # Lemniscate of Bernoulli (figure eight)
        omega = cfg.speed / (2 * cfg.radius)
        theta = omega * t
        
        # Scale factor
        a = cfg.radius
        
        # Parametric equations for figure eight
        denom = 1 + np.sin(theta)**2
        x = a * np.sqrt(2) * np.cos(theta) / denom
        y = a * np.sqrt(2) * np.cos(theta) * np.sin(theta) / denom
        
        center = cfg.center if cfg.center is not None else cfg.start_position
        position = center + np.array([x, y, 0.0])
        
        # Velocity (numerical derivative approximation)
        dt = 0.001
        theta_dt = omega * (t + dt)
        denom_dt = 1 + np.sin(theta_dt)**2
        x_dt = a * np.sqrt(2) * np.cos(theta_dt) / denom_dt
        y_dt = a * np.sqrt(2) * np.cos(theta_dt) * np.sin(theta_dt) / denom_dt
        
        velocity = np.array([
            (x_dt - x) / dt,
            (y_dt - y) / dt,
            0.0
        ])
        
        return PathPoint(
            position=position,
            velocity=velocity,
            time=t
        )
    
    def _get_evasive_point(self, t: float) -> PathPoint:
        """Generate random evasive trajectory."""
        cfg = self.config
        state = self._evasive_state
        
        # Check if time to change maneuver
        if t - state['last_change'] > cfg.change_interval:
            state['last_change'] = t
            
            # Random turn rate
            max_turn = 0.5 * cfg.evasive_intensity  # rad/s
            state['turn_rate'] = np.random.uniform(-max_turn, max_turn)
            
            # Random climb/dive
            max_climb = 50 * cfg.evasive_intensity  # m/s
            state['climb_rate'] = np.random.uniform(-max_climb, max_climb)
        
        # Integrate direction
        current_heading = np.arctan2(state['current_direction'][1], state['current_direction'][0])
        new_heading = current_heading + state['turn_rate'] * (t - state.get('prev_t', 0))
        state['prev_t'] = t
        
        state['current_direction'] = np.array([
            np.cos(new_heading),
            np.sin(new_heading),
            0.0
        ])
        
        # Velocity
        velocity = state['current_direction'] * cfg.speed
        velocity[2] = state['climb_rate']
        
        # Integrate position (simple Euler for now)
        # More accurate would require storing previous position
        dt = 0.01
        steps = int(t / dt)
        position = cfg.start_position.copy()
        
        # Simplified: use straight path approximation
        avg_heading = cfg.heading + state['turn_rate'] * t / 2
        position = cfg.start_position + np.array([
            np.cos(avg_heading) * cfg.speed * t,
            np.sin(avg_heading) * cfg.speed * t,
            state['climb_rate'] * t
        ])
        
        return PathPoint(
            position=position,
            velocity=velocity,
            time=t
        )
    
    def _get_waypoint_point(self, t: float) -> PathPoint:
        """Generate waypoint-following trajectory."""
        cfg = self.config
        
        # Handle looping
        if cfg.loop and t > self._waypoint_times[-1]:
            t = t % self._waypoint_times[-1]
        
        # Interpolate position
        position = np.array([
            float(self._x_interp(t)),
            float(self._y_interp(t)),
            float(self._z_interp(t))
        ])
        
        # Compute velocity by finite difference
        dt = 0.001
        t_next = min(t + dt, self._waypoint_times[-1])
        
        pos_next = np.array([
            float(self._x_interp(t_next)),
            float(self._y_interp(t_next)),
            float(self._z_interp(t_next))
        ])
        
        velocity = (pos_next - position) / dt
        
        # Normalize to target speed
        speed = np.linalg.norm(velocity)
        if speed > 0:
            velocity = velocity * (cfg.speed / speed)
        
        return PathPoint(
            position=position,
            velocity=velocity,
            time=t
        )
    
    def get_trajectory(
        self, 
        dt: float = 0.1,
        start_time: float = 0.0,
        end_time: Optional[float] = None
    ) -> List[PathPoint]:
        """
        Generate full trajectory as list of points.
        
        Args:
            dt: Time step between points
            start_time: Start time
            end_time: End time (defaults to duration)
            
        Returns:
            List of PathPoint objects
        """
        if end_time is None:
            end_time = self.config.duration
        
        trajectory = []
        t = start_time
        
        while t <= end_time:
            trajectory.append(self.get_point(t))
            t += dt
        
        return trajectory
    
    def get_positions_array(self, dt: float = 0.1) -> np.ndarray:
        """Get trajectory as Nx3 numpy array of positions."""
        trajectory = self.get_trajectory(dt)
        return np.array([p.position for p in trajectory])
    
    def get_velocities_array(self, dt: float = 0.1) -> np.ndarray:
        """Get trajectory as Nx3 numpy array of velocities."""
        trajectory = self.get_trajectory(dt)
        return np.array([p.velocity for p in trajectory])


def generate_path(
    path_type: str = "straight",
    **kwargs
) -> PathGenerator:
    """
    Factory function to create a path generator.
    
    Args:
        path_type: Type of path ('straight', 'circular', 'zigzag', etc.)
        **kwargs: Additional PathConfig parameters
        
    Returns:
        Configured PathGenerator
    """
    type_map = {
        'straight': PathType.STRAIGHT_LINE,
        'straight_line': PathType.STRAIGHT_LINE,
        'circular': PathType.CIRCULAR,
        'circle': PathType.CIRCULAR,
        'sinusoidal': PathType.SINUSOIDAL,
        'sine': PathType.SINUSOIDAL,
        'zigzag': PathType.ZIGZAG,
        'spiral': PathType.SPIRAL,
        'figure_eight': PathType.FIGURE_EIGHT,
        'evasive': PathType.EVASIVE_RANDOM,
        'random': PathType.EVASIVE_RANDOM,
        'waypoints': PathType.CUSTOM_WAYPOINTS,
        'custom': PathType.CUSTOM_WAYPOINTS
    }
    
    ptype = type_map.get(path_type.lower(), PathType.STRAIGHT_LINE)
    config = PathConfig(path_type=ptype, **kwargs)
    
    return PathGenerator(config)
