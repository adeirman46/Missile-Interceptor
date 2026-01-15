"""
Path Type Definitions

Defines the types of UAV paths available and their configuration.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple
import numpy as np


class PathType(Enum):
    """Types of UAV flight paths."""
    STRAIGHT_LINE = "straight"
    CIRCULAR = "circular"
    SINUSOIDAL = "sinusoidal"
    ZIGZAG = "zigzag"
    SPIRAL = "spiral"
    FIGURE_EIGHT = "figure_eight"
    EVASIVE_RANDOM = "evasive_random"
    CUSTOM_WAYPOINTS = "waypoints"


class InterpolationType(Enum):
    """Interpolation methods for waypoint paths."""
    LINEAR = "linear"
    CUBIC_SPLINE = "cubic_spline"
    BEZIER = "bezier"


@dataclass
class PathConfig:
    """
    Configuration for a UAV flight path.
    
    Attributes:
        path_type: Type of path to generate
        name: Descriptive name for the path
        
        # Common parameters
        speed: UAV flight speed in m/s
        duration: Total path duration in seconds
        start_position: Starting [x, y, z] position in meters
        
        # Straight line parameters
        end_position: End [x, y, z] position for straight line
        heading: Initial heading angle in radians (0 = +X axis)
        
        # Circular parameters
        center: Center [x, y, z] for circular path
        radius: Radius in meters
        direction: 1 for CCW, -1 for CW when viewed from above
        
        # Sinusoidal parameters
        amplitude_y: Lateral amplitude in meters
        amplitude_z: Vertical amplitude in meters
        frequency_y: Lateral frequency in Hz
        frequency_z: Vertical frequency in Hz
        phase_offset: Phase offset between y and z oscillations
        
        # Zigzag parameters
        zigzag_amplitude: Lateral amplitude of zigzag
        zigzag_period: Period of zigzag turns in seconds
        
        # Spiral parameters
        spiral_rate: Rate of radius increase (m/s)
        vertical_rate: Rate of altitude change (m/s)
        
        # Waypoint parameters
        waypoints: List of [x, y, z] positions
        interpolation: Type of interpolation
        loop: Whether to loop back to start
    """
    path_type: PathType = PathType.STRAIGHT_LINE
    name: str = "default_path"
    
    # Common
    speed: float = 300.0  # m/s
    duration: float = 60.0  # seconds
    start_position: np.ndarray = field(default_factory=lambda: np.array([10000.0, 0.0, 3000.0]))
    
    # Straight line
    end_position: Optional[np.ndarray] = None
    heading: float = np.pi  # Toward -X (toward origin)
    
    # Circular
    center: Optional[np.ndarray] = None
    radius: float = 2000.0  # meters
    direction: int = 1  # CCW
    
    # Sinusoidal
    amplitude_y: float = 500.0  # meters
    amplitude_z: float = 200.0  # meters
    frequency_y: float = 0.1  # Hz
    frequency_z: float = 0.15  # Hz
    phase_offset: float = np.pi / 4  # radians
    
    # Zigzag
    zigzag_amplitude: float = 800.0  # meters
    zigzag_period: float = 5.0  # seconds
    
    # Spiral
    spiral_rate: float = 50.0  # m/s outward
    vertical_rate: float = 20.0  # m/s up/down
    
    # Waypoints
    waypoints: List[np.ndarray] = field(default_factory=list)
    interpolation: InterpolationType = InterpolationType.CUBIC_SPLINE
    loop: bool = False
    
    # Evasive
    evasive_intensity: float = 1.0  # 0-2, how aggressive
    change_interval: float = 2.0  # seconds between maneuvers
    
    def __post_init__(self):
        """Convert lists to numpy arrays if needed."""
        if isinstance(self.start_position, list):
            self.start_position = np.array(self.start_position, dtype=np.float64)
        if self.end_position is not None and isinstance(self.end_position, list):
            self.end_position = np.array(self.end_position, dtype=np.float64)
        if self.center is not None and isinstance(self.center, list):
            self.center = np.array(self.center, dtype=np.float64)
        if self.waypoints:
            self.waypoints = [
                np.array(wp, dtype=np.float64) if isinstance(wp, list) else wp 
                for wp in self.waypoints
            ]
    
    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        data = {
            'path_type': self.path_type.value,
            'name': self.name,
            'speed': self.speed,
            'duration': self.duration,
            'start_position': self.start_position.tolist(),
        }
        
        # Add type-specific parameters
        if self.path_type == PathType.STRAIGHT_LINE:
            data['heading'] = self.heading
            if self.end_position is not None:
                data['end_position'] = self.end_position.tolist()
                
        elif self.path_type == PathType.CIRCULAR:
            if self.center is not None:
                data['center'] = self.center.tolist()
            data['radius'] = self.radius
            data['direction'] = self.direction
            
        elif self.path_type == PathType.SINUSOIDAL:
            data['amplitude_y'] = self.amplitude_y
            data['amplitude_z'] = self.amplitude_z
            data['frequency_y'] = self.frequency_y
            data['frequency_z'] = self.frequency_z
            data['phase_offset'] = self.phase_offset
            data['heading'] = self.heading
            
        elif self.path_type == PathType.ZIGZAG:
            data['zigzag_amplitude'] = self.zigzag_amplitude
            data['zigzag_period'] = self.zigzag_period
            data['heading'] = self.heading
            
        elif self.path_type == PathType.SPIRAL:
            data['radius'] = self.radius
            data['spiral_rate'] = self.spiral_rate
            data['vertical_rate'] = self.vertical_rate
            if self.center is not None:
                data['center'] = self.center.tolist()
                
        elif self.path_type == PathType.CUSTOM_WAYPOINTS:
            data['waypoints'] = [wp.tolist() for wp in self.waypoints]
            data['interpolation'] = self.interpolation.value
            data['loop'] = self.loop
            
        elif self.path_type == PathType.EVASIVE_RANDOM:
            data['evasive_intensity'] = self.evasive_intensity
            data['change_interval'] = self.change_interval
            data['heading'] = self.heading
        
        return data
    
    @classmethod
    def from_dict(cls, data: dict) -> 'PathConfig':
        """Create from dictionary."""
        # Convert enums
        if 'path_type' in data:
            data['path_type'] = PathType(data['path_type'])
        if 'interpolation' in data:
            data['interpolation'] = InterpolationType(data['interpolation'])
        
        # Convert arrays
        for key in ['start_position', 'end_position', 'center']:
            if key in data and data[key] is not None:
                data[key] = np.array(data[key], dtype=np.float64)
        
        if 'waypoints' in data:
            data['waypoints'] = [
                np.array(wp, dtype=np.float64) for wp in data['waypoints']
            ]
        
        return cls(**data)


# Predefined path configurations
PRESET_PATHS = {
    'straight_approach': PathConfig(
        path_type=PathType.STRAIGHT_LINE,
        name="Straight Approach",
        start_position=np.array([15000.0, 0.0, 3000.0]),
        heading=np.pi,  # Toward -X
        speed=400.0,
        duration=45.0
    ),
    
    'zigzag_evasive': PathConfig(
        path_type=PathType.ZIGZAG,
        name="Zigzag Evasive",
        start_position=np.array([5000.0, 0.0, 1500.0]),  # Closer for visualization
        heading=np.pi + 0.1,
        zigzag_amplitude=400.0,
        zigzag_period=2.5,
        speed=200.0,  # Slower for visualization
        duration=40.0
    ),
    
    'sinusoidal_weave': PathConfig(
        path_type=PathType.SINUSOIDAL,
        name="Sinusoidal Weave",
        start_position=np.array([10000.0, 500.0, 2800.0]),
        amplitude_y=400.0,
        amplitude_z=150.0,
        frequency_y=0.2,
        frequency_z=0.3,
        speed=300.0,
        duration=40.0
    ),
    
    'circular_orbit': PathConfig(
        path_type=PathType.CIRCULAR,
        name="Circular Orbit",
        center=np.array([5000.0, 0.0, 3000.0]),
        radius=2000.0,
        direction=1,
        speed=250.0,
        duration=60.0
    ),
    
    'spiral_descent': PathConfig(
        path_type=PathType.SPIRAL,
        name="Spiral Descent",
        start_position=np.array([8000.0, 0.0, 5000.0]),
        radius=1500.0,
        spiral_rate=-30.0,  # Inward
        vertical_rate=-50.0,  # Descending
        speed=280.0,
        duration=45.0
    ),
    
    'high_speed_attack': PathConfig(
        path_type=PathType.STRAIGHT_LINE,
        name="High Speed Attack",
        start_position=np.array([25000.0, 0.0, 8000.0]),
        heading=np.pi - 0.1,
        speed=800.0,  # Mach 2.3+
        duration=35.0
    ),
    
    'random_evasive': PathConfig(
        path_type=PathType.EVASIVE_RANDOM,
        name="Random Evasive",
        start_position=np.array([10000.0, 1000.0, 2500.0]),
        evasive_intensity=1.5,
        change_interval=1.5,
        speed=400.0,
        duration=50.0
    )
}


def get_preset_path(name: str) -> PathConfig:
    """Get a preset path configuration by name."""
    if name not in PRESET_PATHS:
        available = list(PRESET_PATHS.keys())
        raise ValueError(f"Unknown preset path '{name}'. Available: {available}")
    return PRESET_PATHS[name]


def list_preset_paths() -> List[str]:
    """List available preset path names."""
    return list(PRESET_PATHS.keys())
