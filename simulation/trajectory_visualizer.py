#!/usr/bin/env python3
"""
Trajectory Visualization Module

Provides 3D matplotlib visualization for missile guidance simulation.
Shows UAV and interceptor trajectories, waypoints, and intercept points.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))


@dataclass
class TrajectoryPoint:
    """Single point in a trajectory."""
    time: float
    missile_pos: np.ndarray
    target_pos: np.ndarray
    distance: float = 0.0


@dataclass 
class TrajectoryData:
    """Complete trajectory data for visualization."""
    points: List[TrajectoryPoint] = field(default_factory=list)
    waypoints: Optional[List[np.ndarray]] = None
    intercept_occurred: bool = False
    intercept_point: Optional[np.ndarray] = None
    final_distance: float = 0.0
    
    def add_point(self, time: float, missile_pos: np.ndarray, target_pos: np.ndarray):
        """Add a trajectory point."""
        distance = np.linalg.norm(target_pos - missile_pos)
        self.points.append(TrajectoryPoint(
            time=time,
            missile_pos=missile_pos.copy(),
            target_pos=target_pos.copy(),
            distance=distance
        ))
    
    @property
    def missile_trajectory(self) -> np.ndarray:
        """Get missile positions as Nx3 array."""
        if not self.points:
            return np.zeros((0, 3))
        return np.array([p.missile_pos for p in self.points])
    
    @property
    def target_trajectory(self) -> np.ndarray:
        """Get target positions as Nx3 array."""
        if not self.points:
            return np.zeros((0, 3))
        return np.array([p.target_pos for p in self.points])
    
    @property
    def times(self) -> np.ndarray:
        """Get timestamps."""
        return np.array([p.time for p in self.points])
    
    @property
    def distances(self) -> np.ndarray:
        """Get distances over time."""
        return np.array([p.distance for p in self.points])


class TrajectoryRecorder:
    """Records trajectory data during simulation."""
    
    def __init__(self):
        self.data = TrajectoryData()
        self._recording = True
    
    def record(self, time: float, missile_pos: np.ndarray, target_pos: np.ndarray):
        """Record a trajectory point."""
        if self._recording:
            self.data.add_point(time, missile_pos, target_pos)
    
    def set_waypoints(self, waypoints: List[np.ndarray]):
        """Set path waypoints for visualization."""
        self.data.waypoints = [wp.copy() for wp in waypoints]
    
    def set_intercept(self, occurred: bool, point: Optional[np.ndarray] = None, distance: float = 0.0):
        """Set intercept information."""
        self.data.intercept_occurred = occurred
        self.data.intercept_point = point.copy() if point is not None else None
        self.data.final_distance = distance
    
    def stop(self):
        """Stop recording."""
        self._recording = False
    
    def get_data(self) -> TrajectoryData:
        """Get recorded trajectory data."""
        return self.data
    
    def reset(self):
        """Reset recorder for new episode."""
        self.data = TrajectoryData()
        self._recording = True


class TrajectoryVisualizer:
    """3D visualization of missile guidance trajectories."""
    
    def __init__(self, figsize: Tuple[int, int] = (14, 10)):
        self.figsize = figsize
        self.fig = None
        self.ax = None
    
    def plot(
        self, 
        data: TrajectoryData,
        title: str = "Missile Guidance Trajectory",
        show_ground: bool = True,
        show_distance_plot: bool = True,
        save_path: Optional[str] = None,
        show: bool = True
    ):
        """
        Plot 3D trajectory visualization.
        
        Args:
            data: TrajectoryData containing positions
            title: Plot title
            show_ground: Whether to show ground plane
            show_distance_plot: Whether to show distance vs time subplot
            save_path: Optional path to save figure
            show: Whether to display the plot
        """
        if not data.points:
            print("No trajectory data to plot.")
            return
        
        # Create figure with subplots
        if show_distance_plot:
            self.fig = plt.figure(figsize=(self.figsize[0], self.figsize[1]))
            self.ax = self.fig.add_subplot(121, projection='3d')
            ax_dist = self.fig.add_subplot(122)
        else:
            self.fig = plt.figure(figsize=(self.figsize[0] * 0.7, self.figsize[1]))
            self.ax = self.fig.add_subplot(111, projection='3d')
            ax_dist = None
        
        # Get trajectories
        missile_traj = data.missile_trajectory
        target_traj = data.target_trajectory
        
        # Plot interceptor trajectory (blue)
        self.ax.plot(
            missile_traj[:, 0], missile_traj[:, 1], missile_traj[:, 2],
            'b-', linewidth=2, label='Interceptor', alpha=0.8
        )
        
        # Plot target/UAV trajectory (red)
        self.ax.plot(
            target_traj[:, 0], target_traj[:, 1], target_traj[:, 2],
            'r-', linewidth=2, label='UAV/Target', alpha=0.8
        )
        
        # Mark start positions
        self.ax.scatter(
            missile_traj[0, 0], missile_traj[0, 1], missile_traj[0, 2],
            c='blue', s=150, marker='o', edgecolors='white', linewidths=2,
            label='Interceptor Start', zorder=5
        )
        self.ax.scatter(
            target_traj[0, 0], target_traj[0, 1], target_traj[0, 2],
            c='red', s=150, marker='o', edgecolors='white', linewidths=2,
            label='UAV Start', zorder=5
        )
        
        # Mark end positions
        self.ax.scatter(
            missile_traj[-1, 0], missile_traj[-1, 1], missile_traj[-1, 2],
            c='cyan', s=200, marker='*', edgecolors='blue', linewidths=1.5,
            label='Interceptor End', zorder=5
        )
        self.ax.scatter(
            target_traj[-1, 0], target_traj[-1, 1], target_traj[-1, 2],
            c='orange', s=200, marker='*', edgecolors='red', linewidths=1.5,
            label='UAV End', zorder=5
        )
        
        # Mark intercept point if occurred
        if data.intercept_occurred and data.intercept_point is not None:
            self.ax.scatter(
                data.intercept_point[0], data.intercept_point[1], data.intercept_point[2],
                c='lime', s=400, marker='X', edgecolors='darkgreen', linewidths=2,
                label=f'INTERCEPT (d={data.final_distance:.1f}m)', zorder=10
            )
        
        # Plot waypoints if available
        if data.waypoints and len(data.waypoints) > 0:
            wp_array = np.array(data.waypoints)
            self.ax.scatter(
                wp_array[:, 0], wp_array[:, 1], wp_array[:, 2],
                c='yellow', s=100, marker='D', edgecolors='orange', linewidths=1.5,
                label='Waypoints', alpha=0.9, zorder=4
            )
            # Connect waypoints with dashed line
            self.ax.plot(
                wp_array[:, 0], wp_array[:, 1], wp_array[:, 2],
                'y--', linewidth=1, alpha=0.5
            )
        
        # Add position markers along trajectories (every N points)
        n_markers = 10
        if len(missile_traj) > n_markers:
            step = len(missile_traj) // n_markers
            self.ax.scatter(
                missile_traj[::step, 0], missile_traj[::step, 1], missile_traj[::step, 2],
                c='lightblue', s=30, marker='o', alpha=0.6
            )
            self.ax.scatter(
                target_traj[::step, 0], target_traj[::step, 1], target_traj[::step, 2],
                c='lightcoral', s=30, marker='o', alpha=0.6
            )
        
        # Draw ground plane
        if show_ground:
            self._draw_ground_plane(missile_traj, target_traj)
        
        # Labels and styling
        self.ax.set_xlabel('X (m)', fontsize=11, fontweight='bold')
        self.ax.set_ylabel('Y (m)', fontsize=11, fontweight='bold')
        self.ax.set_zlabel('Z (m)', fontsize=11, fontweight='bold')
        self.ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        
        # Set equal aspect ratio
        self._set_axes_equal()
        
        # Legend
        self.ax.legend(loc='upper left', fontsize=9, framealpha=0.9)
        
        # Grid
        self.ax.grid(True, alpha=0.3)
        
        # Distance vs time plot
        if show_distance_plot and ax_dist is not None:
            times = data.times
            distances = data.distances
            
            ax_dist.plot(times, distances, 'g-', linewidth=2, label='Distance')
            ax_dist.axhline(y=50, color='r', linestyle='--', alpha=0.7, label='Intercept threshold (50m)')
            
            # Mark minimum distance
            min_idx = np.argmin(distances)
            ax_dist.scatter(times[min_idx], distances[min_idx], c='red', s=100, 
                          marker='v', zorder=5, label=f'Min: {distances[min_idx]:.1f}m')
            
            ax_dist.set_xlabel('Time (s)', fontsize=11, fontweight='bold')
            ax_dist.set_ylabel('Distance (m)', fontsize=11, fontweight='bold')
            ax_dist.set_title('Distance Between Interceptor and Target', fontsize=12, fontweight='bold')
            ax_dist.legend(loc='upper right', fontsize=9)
            ax_dist.grid(True, alpha=0.3)
            ax_dist.set_ylim(bottom=0)
        
        plt.tight_layout()
        
        # Save if requested
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"📊 Trajectory plot saved to: {save_path}")
        
        # Show
        if show:
            plt.show()
        
        return self.fig
    
    def _draw_ground_plane(self, missile_traj: np.ndarray, target_traj: np.ndarray):
        """Draw a semi-transparent ground plane at z=0."""
        all_x = np.concatenate([missile_traj[:, 0], target_traj[:, 0]])
        all_y = np.concatenate([missile_traj[:, 1], target_traj[:, 1]])
        
        x_min, x_max = all_x.min() - 500, all_x.max() + 500
        y_min, y_max = all_y.min() - 500, all_y.max() + 500
        
        # Create ground plane vertices
        verts = [
            [(x_min, y_min, 0), (x_max, y_min, 0), (x_max, y_max, 0), (x_min, y_max, 0)]
        ]
        
        ground = Poly3DCollection(verts, alpha=0.2, facecolor='green', edgecolor='darkgreen')
        self.ax.add_collection3d(ground)
    
    def setup_realtime(self, title: str = "Live Missile Trajectory"):
        """Initialize realtime plot."""
        plt.ion()  # Turn on interactive mode
        self.fig = plt.figure(figsize=(self.figsize[0], self.figsize[1]))
        self.ax = self.fig.add_subplot(111, projection='3d')
        
        self.ax.set_xlabel('X (m)', fontsize=11, fontweight='bold')
        self.ax.set_ylabel('Y (m)', fontsize=11, fontweight='bold')
        self.ax.set_zlabel('Z (m)', fontsize=11, fontweight='bold')
        self.ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        self.ax.grid(True, alpha=0.3)
        
        # Initialize empty lines
        self.line_missile, = self.ax.plot([], [], [], 'b-', linewidth=2, label='Interceptor', alpha=0.8)
        self.line_target, = self.ax.plot([], [], [], 'r-', linewidth=2, label='UAV/Target', alpha=0.8)
        self.ax.legend(loc='upper left')
        
        # Set initial limits
        self.ax.set_xlim(-1000, 11000)
        self.ax.set_ylim(-5000, 5000)
        self.ax.set_zlim(0, 5000)
        
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        
    def update(self, data: List[Dict[str, Any]]):
        """Update realtime plot."""
        if not data:
            return
            
        m_pos = np.array([p['missile_pos'] for p in data])
        t_pos = np.array([p['target_pos'] for p in data])
        
        self.line_missile.set_data(m_pos[:, 0], m_pos[:, 1])
        self.line_missile.set_3d_properties(m_pos[:, 2])
        
        self.line_target.set_data(t_pos[:, 0], t_pos[:, 1])
        self.line_target.set_3d_properties(t_pos[:, 2])
        
        # Update limits if needed (simple auto-scale)
        # Note: Auto-scaling in 3D is tricky in matplotlib loop, easiest to keep fixed or re-compute
        # For performance, we skip full auto-scale every frame
        
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        
    def _set_axes_equal(self):
        """Set equal aspect ratio for 3D axes."""
        if self.ax is None:
            return
            
        limits = np.array([
            self.ax.get_xlim3d(),
            self.ax.get_ylim3d(),
            self.ax.get_zlim3d(),
        ])
        
        origin = np.mean(limits, axis=1)
        radius = 0.5 * np.max(np.abs(limits[:, 1] - limits[:, 0]))
        
        self.ax.set_xlim3d([origin[0] - radius, origin[0] + radius])
        self.ax.set_ylim3d([origin[1] - radius, origin[1] + radius])
        self.ax.set_zlim3d([max(0, origin[2] - radius), origin[2] + radius])


def plot_trajectory(
    trajectory_data: List[Dict[str, Any]],
    waypoints: Optional[List[np.ndarray]] = None,
    intercept_info: Optional[Dict[str, Any]] = None,
    title: str = "Missile Guidance Trajectory",
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Convenience function to plot trajectory from dictionary data.
    
    Args:
        trajectory_data: List of dicts with 'time', 'missile_pos', 'target_pos'
        waypoints: Optional list of waypoint positions
        intercept_info: Optional dict with 'occurred', 'point', 'distance'
        title: Plot title
        save_path: Optional path to save figure
        show: Whether to display the plot
    """
    # Convert to TrajectoryData
    data = TrajectoryData()
    
    for point in trajectory_data:
        data.add_point(
            time=point.get('time', 0.0),
            missile_pos=np.array(point['missile_pos']),
            target_pos=np.array(point['target_pos'])
        )
    
    if waypoints:
        data.waypoints = waypoints
    
    if intercept_info:
        data.intercept_occurred = intercept_info.get('occurred', False)
        if 'point' in intercept_info:
            data.intercept_point = np.array(intercept_info['point'])
        data.final_distance = intercept_info.get('distance', 0.0)
    
    # Create visualizer and plot
    viz = TrajectoryVisualizer()
    return viz.plot(data, title=title, save_path=save_path, show=show)


if __name__ == "__main__":
    # Demo: Create sample trajectory data
    print("Generating demo trajectory...")
    
    np.random.seed(42)
    
    # Simulate a simple intercept scenario
    t_max = 30.0
    dt = 0.1
    times = np.arange(0, t_max, dt)
    
    # Target: straight line path
    target_start = np.array([10000.0, 0.0, 3000.0])
    target_vel = np.array([-300.0, 50.0, 0.0])
    
    # Missile: pursuit course
    missile_start = np.array([0.0, 0.0, 500.0])
    
    data = TrajectoryData()
    data.waypoints = [
        target_start.copy(),
        target_start + target_vel * 10,
        target_start + target_vel * 20,
        target_start + target_vel * 30,
    ]
    
    m_pos = missile_start.copy()
    
    for t in times:
        t_pos = target_start + target_vel * t
        
        # Simple pursuit: missile heads toward target
        to_target = t_pos - m_pos
        dist = np.linalg.norm(to_target)
        
        if dist < 50:
            data.intercept_occurred = True
            data.intercept_point = (m_pos + t_pos) / 2
            data.final_distance = dist
            data.add_point(t, m_pos, t_pos)
            break
        
        direction = to_target / dist
        m_vel = direction * 500  # Faster than target
        m_pos = m_pos + m_vel * dt
        
        data.add_point(t, m_pos, t_pos)
    
    # Plot
    viz = TrajectoryVisualizer()
    viz.plot(data, title="Demo: Missile Intercept Trajectory")
