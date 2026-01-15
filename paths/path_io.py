"""
Path I/O - Save and load path configurations in YAML format.
"""

from pathlib import Path
from typing import Union
import yaml
import numpy as np

from .path_types import PathConfig

# Add representers for numpy types
def repr_numpy_float(dumper, data):
    return dumper.represent_float(float(data))

def repr_numpy_int(dumper, data):
    return dumper.represent_int(int(data))

def repr_numpy_array(dumper, data):
    return dumper.represent_list(data.tolist())

# Register for safe dump
yaml.add_representer(np.float64, repr_numpy_float, Dumper=yaml.SafeDumper)
yaml.add_representer(np.float32, repr_numpy_float, Dumper=yaml.SafeDumper)
yaml.add_representer(np.int64, repr_numpy_int, Dumper=yaml.SafeDumper)
yaml.add_representer(np.int32, repr_numpy_int, Dumper=yaml.SafeDumper)
yaml.add_representer(np.ndarray, repr_numpy_array, Dumper=yaml.SafeDumper)


def save_path(config: PathConfig, filepath: Union[str, Path]) -> None:
    """
    Save path configuration to YAML file.
    
    Args:
        config: PathConfig to save
        filepath: Output file path
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    data = {
        'path': config.to_dict()
    }
    
    with open(filepath, 'w') as f:
        yaml.safe_dump(data, f, default_flow_style=False, sort_keys=False)


def load_path(filepath: Union[str, Path]) -> PathConfig:
    """
    Load path configuration from YAML file.
    
    Args:
        filepath: Input file path
        
    Returns:
        PathConfig loaded from file
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"Path file not found: {filepath}")
    
    with open(filepath, 'r') as f:
        data = yaml.safe_load(f)
    
    if 'path' in data:
        return PathConfig.from_dict(data['path'])
    else:
        return PathConfig.from_dict(data)


def export_trajectory_csv(
    generator, 
    filepath: Union[str, Path],
    dt: float = 0.1
) -> None:
    """
    Export trajectory to CSV file.
    
    Args:
        generator: PathGenerator instance
        filepath: Output CSV file path
        dt: Time step
    """
    filepath = Path(filepath)
    trajectory = generator.get_trajectory(dt)
    
    with open(filepath, 'w') as f:
        f.write("time,x,y,z,vx,vy,vz\n")
        for point in trajectory:
            f.write(f"{point.time:.4f},{point.position[0]:.2f},{point.position[1]:.2f},"
                   f"{point.position[2]:.2f},{point.velocity[0]:.2f},{point.velocity[1]:.2f},"
                   f"{point.velocity[2]:.2f}\n")


def import_trajectory_csv(filepath: Union[str, Path]) -> PathConfig:
    """
    Import trajectory from CSV file as waypoint path.
    
    Args:
        filepath: Input CSV file path
        
    Returns:
        PathConfig with waypoints from CSV
    """
    import csv
    
    filepath = Path(filepath)
    waypoints = []
    
    with open(filepath, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            waypoints.append(np.array([
                float(row['x']),
                float(row['y']),
                float(row['z'])
            ]))
    
    if len(waypoints) < 2:
        raise ValueError("CSV must contain at least 2 waypoints")
    
    # Estimate speed from first two points
    dist = np.linalg.norm(waypoints[1] - waypoints[0])
    # Assume 0.1s between points if time not specified
    speed = dist / 0.1
    
    return PathConfig(
        path_type=PathType.CUSTOM_WAYPOINTS,
        waypoints=waypoints,
        speed=speed,
        start_position=waypoints[0]
    )


# For import in path_io
from .path_types import PathType
